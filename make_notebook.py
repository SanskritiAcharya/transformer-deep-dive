"""Builds transformer_multi30k.ipynb from the sections of transformer.py plus analysis cells."""
import re
from pathlib import Path

import nbformat as nbf

source = Path("transformer.py").read_text()
parts = re.split(r"^# %% \[(\w+)\]\n", source, flags=re.M)
sections = {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}
# The notebook runs the experiments from its own cell, so the script entry point is dropped.
sections["experiments"] = sections["experiments"].split('if __name__ == "__main__":')[0].strip()
sections["setup"] = sections["setup"].replace(
    'DATA_DIR = Path(__file__).resolve().parent / "data" if "__file__" in globals() else Path("data")',
    'DATA_DIR = Path("data")')

cells = []
md = lambda text: cells.append(nbf.v4.new_markdown_cell(text.strip()))
code = lambda text: cells.append(nbf.v4.new_code_cell(text.strip()))

md("""
# A Transformer From Scratch for German to English Translation (Multi30k)

This notebook goes with the report *A Deep Dive Into Transformers*. It builds an encoder-decoder Transformer in plain
PyTorch, trains it to translate German image captions into English with the Multi30k dataset, and then tests how
the number of layers, the number of attention heads, and the learning rate change the result.

Every part of the model (attention, positional encoding, encoder and decoder layers) is written by hand instead of
using `nn.Transformer`, so the attention weights can be pulled out and plotted later.

**Steps**
1. Setup and device
2. Tokenization and vocabulary
3. Scaled dot-product and multi-head attention
4. Encoder and decoder layers, full model
5. Training loop, greedy decoding and BLEU
6. Experiments (10 configurations)
7. Results: table, learning curves, BLEU
8. Looking inside the base model: translations, attention maps, embeddings

The same code is in `transformer.py`. Running `python transformer.py` trains all ten configurations and writes
`results/history.json`.
""")

md("""
## 1. Setup

The code uses the Apple GPU (`mps`) when it is there, then CUDA, then the CPU. A fixed seed makes every
configuration start from the same random weights and see batches in the same order, so the comparisons are fair.
""")
code(sections["setup"])

md("""
## 2. Tokenization and vocabulary

Multi30k (Elliott et al., 2016) has 29,000 training pairs, 1,014 validation pairs and 1,000 test pairs (the 2016
Flickr test set). Each pair is a German caption and its English translation. The raw files come from the official
repository (`github.com/multi30k/dataset`, task 1) and sit in `data/`.

The tokenizer is kept simple on purpose. It lowercases the text and splits it into words, with each punctuation mark
as its own token. Any word that shows up fewer than 2 times in the training set is replaced by `<unk>`. Four special
tokens are added: `<pad>` fills short sentences in a batch, `<bos>` and `<eos>` mark the start and end, and `<unk>`
stands for unknown words.

A word-level vocabulary is easy to read, but German compounds such as *Schutzhelmen* make it large and leave many
rare words. The cell after the code measures how big that problem is.
""")
code(sections["tokenize"])
code("""
bundle = load_multi30k()
de_vocab, en_vocab = bundle["de_vocab"], bundle["en_vocab"]

def unk_share(pairs, side):
    toks = [t for pair in pairs for t in pair[side][1:-1]]
    return sum(t == UNK for t in toks) / len(toks)

de_types = len(de_vocab.counts)
de_singletons = sum(c == 1 for c in de_vocab.counts.values())
en_types = len(en_vocab.counts)
en_singletons = sum(c == 1 for c in en_vocab.counts.values())
print(f"German: {de_types:,} word types in train, {de_singletons:,} seen once ({de_singletons / de_types:.0%}), "
      f"vocab kept {len(de_vocab):,}")
print(f"English: {en_types:,} word types in train, {en_singletons:,} seen once ({en_singletons / en_types:.0%}), "
      f"vocab kept {len(en_vocab):,}")
print(f"<unk> share of test tokens: German {unk_share(bundle['test'], 0):.2%}, "
      f"English {unk_share(bundle['test'], 1):.2%}")
avg_de = sum(len(d) - 2 for d, _ in bundle["train"]) / len(bundle["train"])
avg_en = sum(len(e) - 2 for _, e in bundle["train"]) / len(bundle["train"])
print(f"Average sentence length: German {avg_de:.1f} tokens, English {avg_en:.1f} tokens")

example = (DATA_DIR / "train.de").read_text(encoding="utf-8").split("\\n")[1]
print("\\nExample:", example)
print("Tokens:", tokenize(example))
print("IDs:", de_vocab.encode(tokenize(example)))
print("Back to words:", de_vocab.decode(de_vocab.encode(tokenize(example))[1:]))
""")

md(r"""
## 3. Attention

**Scaled dot-product attention.** Each token is projected into a query $q$, a key $k$ and a value $v$. The score
between two tokens is the dot product $q \cdot k$, divided by $\sqrt{d_k}$ so the softmax does not saturate when
vectors are long. The softmax turns the scores into **attention coefficients** that are positive and add up to 1,
and the output is the weighted sum of the values:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

**Self-attention** is when $Q$, $K$ and $V$ all come from the same sentence, so every word can look at every other
word in one step. **Cross-attention** in the decoder takes $Q$ from the English side and $K, V$ from the encoded
German sentence. This is how the decoder decides which source words to use for the next English word.

**Multi-head attention** splits the model width $d_{model}$ into $h$ smaller heads of size $d_{model}/h$. Each head
runs attention on its own and can learn a different kind of link (word order, alignment, agreement). The heads are
then joined and mixed by an output layer.

**Masks.** A padding mask stops any token from attending to `<pad>`. The decoder also gets a causal mask so position
$t$ cannot see later English words during training.

**Positional encoding.** Attention has no sense of order on its own, so sine and cosine waves of different
frequencies are added to the embeddings to tell the model where each token sits.

`keep_weights` is a switch used later to save the attention coefficients for plotting.
""")
code(sections["attention"])

md("""
## 4. Encoder, decoder and the full model

Each encoder layer is self-attention followed by a two-layer feed-forward network. Each sub-layer has a residual
connection and layer normalization (post-norm, as in the original paper). Each decoder layer adds cross-attention
between its masked self-attention and its feed-forward network. The full model stacks `n_layers` of each, scales the
embeddings by $\\sqrt{d_{model}}$, adds positions, and ends with a linear layer over the English vocabulary.

Fixed settings in every run: $d_{model} = 256$, feed-forward width 512, dropout 0.1.
""")
code(sections["layers"])

md("""
## 5. Training, decoding and BLEU

* **Loss.** Cross-entropy on the next English token, ignoring padding. Training uses label smoothing of 0.1.
  Validation uses plain cross-entropy so that perplexity ($e^{loss}$) can be read normally.
* **Optimizer.** Adam with $\\beta = (0.9, 0.98)$, the settings from the original Transformer paper.
* **Schedule.** The learning rate rises linearly for 500 steps (about 2 epochs) and then decays with the inverse
  square root of the step. The `lr` value in each experiment is the peak.
* **Gradient clipping** at norm 1.0 guards against the loss spikes post-norm Transformers can have early on.
* **Batches** of 128 pairs. Sentences of similar length are grouped to cut padding.
* **Decoding.** Greedy, one token at a time, until every sentence makes `<eos>`.
* **BLEU.** Corpus BLEU from `sacrebleu` on the 1,000 test sentences, on lowercased tokenized text.
""")
code(sections["train"])

md("""
## 6. Experiments

The base model uses 3 encoder and 3 decoder layers, 4 heads and a peak learning rate of 5e-4. Each experiment changes
only one setting from that base:

* **Layers:** 1, 2, 3 (base), 6
* **Heads:** 1, 2, 4 (base), 8. The model width stays at 256, so more heads means smaller heads, and the parameter
  count does not change.
* **Peak learning rate:** 1e-4, 5e-4 (base), 1e-3, 2e-3

Each run trains for 10 epochs with the same seed. Training all ten takes just under an hour on an Apple M1
Pro GPU, so by default the cell below loads the saved results. Set `RUN_TRAINING = True` to train everything again.
""")
code(sections["experiments"])
code("""
RUN_TRAINING = False

if RUN_TRAINING:
    results = run_all()
else:
    results = json.loads((RESULTS_DIR / "history.json").read_text())
print(f"{len(results)} runs loaded")
""")

md("## 7. Results")
code("""
print(f"{'Run':<24}{'Params':>12}{'Best val loss':>15}{'Val PPL':>9}{'Test BLEU':>11}{'Fastest epoch (s)':>19}")
for name, h in results.items():
    best = min(h["val_loss"])
    print(f"{name:<24}{h['params']:>12,}{best:>15.3f}{math.exp(best):>9.2f}{h['bleu']:>11.2f}"
          f"{min(h['epoch_secs']):>19.1f}")
""")

md("""
The learning curves below show validation loss for each group of runs. The base run (in blue) is in every panel so
the change from it is easy to see.
""")
code("""
import matplotlib.pyplot as plt

Path("figures").mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "axes.labelcolor": "#191919", "xtick.color": "#444444",
                     "ytick.color": "#444444", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
series_colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]
base_name = "base (L3, H4, lr 5e-4)"
groups = {
    "(a) Number of layers": [("1 layer", "L1"), ("2 layers", "L2"), ("3 layers (base)", base_name), ("6 layers", "L6")],
    "(b) Attention heads": [("1 head", "H1"), ("2 heads", "H2"), ("4 heads (base)", base_name), ("8 heads", "H8")],
    "(c) Peak learning rate": [("0.0001", "lr 1e-4"), ("0.0005 (base)", base_name), ("0.001", "lr 1e-3"),
                               ("0.002", "lr 2e-3")],
}
# The base run keeps slot 1 (blue) in every panel so its color follows the entity, not its position.
fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.0), sharey=True)
for ax, (title, runs) in zip(axes, groups.items()):
    other_slot = iter(series_colors[1:])
    for label, key in runs:
        color = series_colors[0] if key == base_name else next(other_slot)
        losses = results[key]["val_loss"]
        epochs = range(1, len(losses) + 1)
        ax.plot(epochs, losses, color=color, linewidth=1.6, marker="o", markersize=3, label=label)
    ax.set_title(title, fontsize=9.5, loc="left")
    ax.set_xlabel("Epoch")
    ax.set_xticks([2, 4, 6, 8, 10])
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2,
              handlelength=1.6, columnspacing=1.0)
axes[0].set_ylabel("Validation loss")
axes[0].set_ylim(1.4, 3.6)
fig.tight_layout()
fig.savefig("figures/fig1_val_loss.png", dpi=300, bbox_inches="tight")
plt.show()
""")

code("""
order = [base_name, "L1", "L2", "L6", "H1", "H2", "H8", "lr 1e-4", "lr 1e-3", "lr 2e-3"]
bleus = [results[k]["bleu"] for k in order]
fig, ax = plt.subplots(figsize=(7, 2.6))
bars = ax.bar(range(len(order)), bleus, color=["#257de0"] + ["#9cc3ef"] * (len(order) - 1), width=0.7)
for i, b in enumerate(bleus):
    ax.text(i, b + 0.4, f"{b:.1f}", ha="center", fontsize=8, color="#191919")
ax.set_xticks(range(len(order)), ["base"] + order[1:], fontsize=8)
ax.set_ylabel("Test BLEU")
ax.grid(axis="x", visible=False)
ax.set_title("Test BLEU after 10 epochs (greedy decoding)", fontsize=9.5, loc="left")
fig.tight_layout()
fig.savefig("figures/fig_bleu_bars.png", dpi=300, bbox_inches="tight")
plt.show()
""")

md("## 8. Looking inside the base model")
md("**Sample translations** from the test set, made by greedy decoding with the base model.")
code("""
base = results[base_name]["config"]
model = Seq2SeqTransformer(len(de_vocab), len(en_vocab), base["d_model"], base["n_heads"], base["n_layers"],
                           base["d_ff"], base["dropout"]).to(device)
model.load_state_dict(torch.load(RESULTS_DIR / "base_model.pt", map_location=device))
model.eval()

test_de = (DATA_DIR / "test_2016_flickr.de").read_text(encoding="utf-8").split("\\n")
test_en = (DATA_DIR / "test_2016_flickr.en").read_text(encoding="utf-8").split("\\n")

def translate(sentence):
    src = torch.tensor([de_vocab.encode(tokenize(sentence))], device=device)
    return " ".join(en_vocab.decode(greedy_translate(model, src)[0]))

for i in [0, 3, 7, 12, 25]:
    print("DE :", test_de[i])
    print("REF:", test_en[i])
    print("OUT:", translate(test_de[i]))
    print()
""")

md("""
**Attention coefficients.** The heat maps show cross-attention from the last decoder layer for one test sentence.
Each row is an English word the model produced, and each column is a German source token. Brighter cells mean a
larger attention coefficient. Rows add up to 1.
""")
code("""
def cross_attention(sentence, layer=-1):
    src = torch.tensor([de_vocab.encode(tokenize(sentence))], device=device)
    out_ids = greedy_translate(model, src)[0]
    out_words = en_vocab.decode(out_ids)
    tgt = torch.tensor([[BOS] + out_ids[:len(out_words) + 1]], device=device)
    attn_layer = model.decoder[layer].cross_attn
    attn_layer.keep_weights = True
    with torch.no_grad():
        model(src, tgt)
    attn_layer.keep_weights = False
    weights = attn_layer.last_weights[0]  # heads x target x source
    src_words = ["<bos>"] + tokenize(sentence) + ["<eos>"]
    return weights[:, :len(out_words) + 1], src_words, out_words + ["<eos>"]

sentence = test_de[12]
weights, src_words, out_words = cross_attention(sentence)
print(sentence, "->", " ".join(out_words))

n_heads = weights.shape[0]
fig, axes = plt.subplots(1, n_heads, figsize=(3.2 * n_heads, 3.2))
for h, ax in enumerate(axes):
    ax.imshow(weights[h], cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(src_words)), src_words, rotation=90, fontsize=7)
    ax.set_yticks(range(len(out_words)), out_words if h == 0 else [""] * len(out_words), fontsize=7)
    ax.set_title(f"Head {h + 1}", fontsize=9)
    ax.grid(False)
fig.tight_layout()
fig.savefig("figures/fig_attention_heads.png", dpi=300, bbox_inches="tight")
plt.show()

mean_weights = weights.mean(0)
fig, ax = plt.subplots(figsize=(3.4, 3.0))
im = ax.imshow(mean_weights, cmap="Blues", vmin=0, vmax=mean_weights.max().item())
ax.set_xticks(range(len(src_words)), src_words, rotation=90, fontsize=8)
ax.set_yticks(range(len(out_words)), out_words, fontsize=8)
ax.set_xlabel("German source token")
ax.set_ylabel("English output token")
ax.grid(False)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=7)
fig.tight_layout()
fig.savefig("figures/fig2_attention_mean.png", dpi=300, bbox_inches="tight")
plt.show()
""")

md("""
**Learned word embeddings.** The German embedding table started as random numbers. After training, words used in
similar ways end up close together. The cell lists the nearest neighbors of a few words by cosine similarity.
""")
code("""
emb = F.normalize(model.src_embed.weight.detach().cpu(), dim=1)
for word in ["mann", "hund", "rot", "spielt", "straße"]:
    sims = emb @ emb[de_vocab.stoi[word]]
    best = sims.topk(6).indices.tolist()[1:]
    print(f"{word:<8} -> " + ", ".join(f"{de_vocab.itos[i]} ({sims[i]:.2f})" for i in best))
""")

md("""
## 9. Summary

* A small hand-built Transformer learns German to English caption translation in 10 epochs on a laptop GPU.
* The full numbers, the analysis and the links to the literature are in the report. The table and figures above are
  the ones used there.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "transformer_multi30k.ipynb")
print("notebook written with", len(cells), "cells")
