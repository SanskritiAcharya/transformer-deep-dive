# %% [setup]
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

import sacrebleu
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA_DIR = Path(__file__).resolve().parent / "data" if "__file__" in globals() else Path("data")
RESULTS_DIR = DATA_DIR.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")


def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)


# %% [tokenize]
PAD, UNK, BOS, EOS = 0, 1, 2, 3
SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>"]
word_pattern = re.compile(r"\w+|[^\w\s]")


def tokenize(line):
    # Simple lowercase word-level split. Punctuation becomes its own token.
    return word_pattern.findall(line.lower())


class Vocab:
    def __init__(self, token_lists, min_freq=2):
        counts = Counter(tok for toks in token_lists for tok in toks)
        kept = [tok for tok, c in counts.items() if c >= min_freq]
        kept.sort(key=lambda tok: (-counts[tok], tok))
        self.itos = SPECIALS + kept
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
        self.counts = counts

    def __len__(self):
        return len(self.itos)

    def encode(self, toks):
        return [BOS] + [self.stoi.get(tok, UNK) for tok in toks] + [EOS]

    def decode(self, ids):
        words = []
        for i in ids:
            if i == EOS:
                break
            if i not in (PAD, BOS):
                words.append(self.itos[i])
        return words


def read_split(name):
    de_lines = (DATA_DIR / f"{name}.de").read_text(encoding="utf-8").strip().split("\n")
    en_lines = (DATA_DIR / f"{name}.en").read_text(encoding="utf-8").strip().split("\n")
    return [(tokenize(d), tokenize(e)) for d, e in zip(de_lines, en_lines)]


def load_multi30k(min_freq=2):
    train = read_split("train")
    val = read_split("val")
    test = read_split("test_2016_flickr")
    de_vocab = Vocab([d for d, _ in train], min_freq)
    en_vocab = Vocab([e for _, e in train], min_freq)

    def to_ids(pairs):
        return [(de_vocab.encode(d), en_vocab.encode(e)) for d, e in pairs]

    return {"train": to_ids(train), "val": to_ids(val), "test": to_ids(test),
            "test_text": test, "de_vocab": de_vocab, "en_vocab": en_vocab}


def make_batches(pairs, batch_size, shuffle):
    order = list(range(len(pairs)))
    if shuffle:
        random.shuffle(order)
    # Sorting inside large chunks keeps similar lengths together so there is less padding.
    chunk = batch_size * 20
    batches = []
    for start in range(0, len(order), chunk):
        part = sorted(order[start:start + chunk], key=lambda j: len(pairs[j][0]))
        batches += [part[k:k + batch_size] for k in range(0, len(part), batch_size)]
    if shuffle:
        random.shuffle(batches)
    return batches


def pad_batch(pairs, ids):
    src = [torch.tensor(pairs[i][0]) for i in ids]
    tgt = [torch.tensor(pairs[i][1]) for i in ids]
    src = nn.utils.rnn.pad_sequence(src, batch_first=True, padding_value=PAD)
    tgt = nn.utils.rnn.pad_sequence(tgt, batch_first=True, padding_value=PAD)
    return src.to(device), tgt.to(device)


# %% [attention]
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must split evenly across heads"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.keep_weights = False
        self.last_weights = None

    def forward(self, query, key, value, mask=None):
        batch, q_len, d_model = query.shape
        k_len = key.shape[1]
        q = self.q_proj(query).view(batch, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(batch, k_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(batch, k_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)
        weights = scores.softmax(dim=-1)
        if self.keep_weights:
            self.last_weights = weights.detach().cpu()

        out = self.dropout(weights) @ v
        out = out.transpose(1, 2).reshape(batch, q_len, d_model)
        return self.out_proj(out)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))

    def forward(self, x):
        return self.net(x)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=256):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        freq = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * freq)
        pe[:, 1::2] = torch.cos(pos * freq)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.shape[1]]


# %% [layers]
class EncoderLayer(nn.Module):
    # Post-norm layout, the same as the original Transformer paper.
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        x = self.norm1(x + self.drop(self.self_attn(x, x, x, src_mask)))
        return self.norm2(x + self.drop(self.ff(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, y, memory, src_mask, tgt_mask):
        y = self.norm1(y + self.drop(self.self_attn(y, y, y, tgt_mask)))
        y = self.norm2(y + self.drop(self.cross_attn(y, memory, memory, src_mask)))
        return self.norm3(y + self.drop(self.ff(y)))


class Seq2SeqTransformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=256, n_heads=4, n_layers=3, d_ff=512, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.src_embed = nn.Embedding(src_vocab_size, d_model, padding_idx=PAD)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, d_model, padding_idx=PAD)
        self.pos = PositionalEncoding(d_model)
        self.drop = nn.Dropout(dropout)
        self.encoder = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.decoder = nn.ModuleList([DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.to_vocab = nn.Linear(d_model, tgt_vocab_size)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    @staticmethod
    def make_src_mask(src):
        return (src != PAD)[:, None, None, :]

    @staticmethod
    def make_tgt_mask(tgt):
        length = tgt.shape[1]
        no_peek = torch.tril(torch.ones(length, length, dtype=torch.bool, device=tgt.device))
        return (tgt != PAD)[:, None, None, :] & no_peek[None, None]

    def encode(self, src, src_mask):
        x = self.drop(self.pos(self.src_embed(src) * math.sqrt(self.d_model)))
        for layer in self.encoder:
            x = layer(x, src_mask)
        return x

    def decode(self, tgt, memory, src_mask):
        tgt_mask = self.make_tgt_mask(tgt)
        y = self.drop(self.pos(self.tgt_embed(tgt) * math.sqrt(self.d_model)))
        for layer in self.decoder:
            y = layer(y, memory, src_mask, tgt_mask)
        return self.to_vocab(y)

    def forward(self, src, tgt_in):
        src_mask = self.make_src_mask(src)
        return self.decode(tgt_in, self.encode(src, src_mask), src_mask)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# %% [train]
def make_scheduler(optimizer, warmup_steps):
    # Linear warmup, then inverse square root decay as in Vaswani et al. The peak equals the chosen lr.
    def factor(step):
        step = max(step, 1)
        return min(step / warmup_steps, math.sqrt(warmup_steps / step))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def run_epoch(model, data, batch_size, optimizer=None, scheduler=None, smoothing=0.1):
    training = optimizer is not None
    model.train(training)
    total_loss, total_tokens = 0.0, 0
    for ids in make_batches(data, batch_size, shuffle=training):
        src, tgt = pad_batch(data, ids)
        tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
        with torch.set_grad_enabled(training):
            logits = model(src, tgt_in)
            flat_logits = logits.reshape(-1, logits.shape[-1])
            # Training uses label smoothing. Validation uses plain cross-entropy so perplexity is honest.
            loss = F.cross_entropy(flat_logits, tgt_out.reshape(-1), ignore_index=PAD,
                                   label_smoothing=smoothing if training else 0.0)
        if training:
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        n_tokens = (tgt_out != PAD).sum().item()
        total_loss += loss.item() * n_tokens
        total_tokens += n_tokens
    return total_loss / total_tokens


@torch.no_grad()
def greedy_translate(model, src, max_len=60):
    model.eval()
    src_mask = model.make_src_mask(src)
    memory = model.encode(src, src_mask)
    out = torch.full((src.shape[0], 1), BOS, dtype=torch.long, device=src.device)
    finished = torch.zeros(src.shape[0], dtype=torch.bool, device=src.device)
    for _ in range(max_len):
        next_tok = model.decode(out, memory, src_mask)[:, -1].argmax(-1)
        next_tok = next_tok.masked_fill(finished, PAD)
        out = torch.cat([out, next_tok[:, None]], dim=1)
        finished |= next_tok == EOS
        if finished.all():
            break
    return out[:, 1:].tolist()


def test_bleu(model, bundle, batch_size=128):
    data, en_vocab = bundle["test"], bundle["en_vocab"]
    hyps = [None] * len(data)
    for ids in make_batches(data, batch_size, shuffle=False):
        src, _ = pad_batch(data, ids)
        for i, out_ids in zip(ids, greedy_translate(model, src)):
            hyps[i] = " ".join(en_vocab.decode(out_ids))
    refs = [" ".join(en) for _, en in bundle["test_text"]]
    # Text is already tokenized and lowercased, so sacrebleu should not re-tokenize it.
    return sacrebleu.corpus_bleu(hyps, [refs], tokenize="none", force=True).score, hyps


def train_model(bundle, n_layers=3, n_heads=4, lr=5e-4, epochs=10, d_model=256, d_ff=512,
                dropout=0.1, batch_size=128, warmup_steps=500, seed=42, verbose=True):
    set_seed(seed)
    model = Seq2SeqTransformer(len(bundle["de_vocab"]), len(bundle["en_vocab"]), d_model, n_heads,
                               n_layers, d_ff, dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.98), eps=1e-9)
    scheduler = make_scheduler(optimizer, warmup_steps)
    history = {"train_loss": [], "val_loss": [], "epoch_secs": []}
    for epoch in range(1, epochs + 1):
        start = time.time()
        train_loss = run_epoch(model, bundle["train"], batch_size, optimizer, scheduler)
        val_loss = run_epoch(model, bundle["val"], batch_size)
        if device.type == "mps":
            torch.mps.synchronize()
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["epoch_secs"].append(time.time() - start)
        if verbose:
            print(f"  epoch {epoch:2d} | train {train_loss:.3f} | val {val_loss:.3f} "
                  f"(ppl {math.exp(val_loss):6.2f}) | {history['epoch_secs'][-1]:.1f}s", flush=True)
    history["bleu"], history["sample_hyps"] = test_bleu(model, bundle)
    history["sample_hyps"] = history["sample_hyps"][:20]
    history["params"] = count_params(model)
    history["config"] = {"n_layers": n_layers, "n_heads": n_heads, "lr": lr, "epochs": epochs,
                         "d_model": d_model, "d_ff": d_ff, "dropout": dropout, "batch_size": batch_size}
    return model, history


# %% [experiments]
BASE = {"n_layers": 3, "n_heads": 4, "lr": 5e-4}
EXPERIMENTS = {
    "base (L3, H4, lr 5e-4)": {},
    "L1": {"n_layers": 1},
    "L2": {"n_layers": 2},
    "L6": {"n_layers": 6},
    "H1": {"n_heads": 1},
    "H2": {"n_heads": 2},
    "H8": {"n_heads": 8},
    "lr 1e-4": {"lr": 1e-4},
    "lr 1e-3": {"lr": 1e-3},
    "lr 2e-3": {"lr": 2e-3},
}


def run_all(epochs=10, out_file=RESULTS_DIR / "history.json"):
    bundle = load_multi30k()
    print(f"device {device} | train {len(bundle['train'])} | val {len(bundle['val'])} | test {len(bundle['test'])} "
          f"| de vocab {len(bundle['de_vocab'])} | en vocab {len(bundle['en_vocab'])}")
    results = json.loads(out_file.read_text()) if out_file.exists() else {}
    for name, change in EXPERIMENTS.items():
        if name in results:
            continue
        config = {**BASE, **change}
        print(f"\n== {name}: {config}")
        model, history = train_model(bundle, epochs=epochs, **config)
        print(f"  test BLEU {history['bleu']:.2f} | params {history['params']:,}")
        results[name] = history
        out_file.write_text(json.dumps(results, indent=1))
        if name.startswith("base"):
            torch.save(model.state_dict(), RESULTS_DIR / "base_model.pt")
    return results


if __name__ == "__main__":
    run_all()
