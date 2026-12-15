# A Deep Dive Into Transformers: German to English Translation on Multi30k

Assignment for *Basics of Neural Networks and Deep Learning*. This project builds an encoder-decoder Transformer from scratch in PyTorch and trains it to translate German captions into English using Multi30k. The experiments change the number of layers, the number of attention heads, and the peak learning rate.

## Contents

| File | What it is |
|---|---|
| `Sanskriti_Acharya_Deep_Dive_Into_Transformers.docx` | APA report, with a PDF copy |
| `transformer.py` | Model, training and experiment code. Running `python transformer.py` trains all 10 configurations |
| `transformer_multi30k.ipynb` | Step-by-step walkthrough with explanations, results, plots, attention maps and embeddings, saved with outputs |
| `make_notebook.py` | Builds the notebook from the sections of `transformer.py` |
| `results/history.json` | Per-epoch losses, BLEU, parameter counts and sample outputs for every run |
| `results/base_model.pt` | Trained base model weights |
| `results/train_log.txt` | Raw training log |
| `figures/` | Learning curves, BLEU bar chart and attention heat maps |
| `data/` | Multi30k task 1 raw files (train, val, test 2016 Flickr) from github.com/multi30k/dataset |

## Results (10 epochs, greedy decoding, 2016 test set)

| Run | Layers | Heads | Peak LR | Val. PPL | Test BLEU |
|---|---|---|---|---|---|
| Base | 3 | 4 | 5e-4 | 5.30 | 36.5 |
| L1 | 1 | 4 | 5e-4 | 5.14 | 37.6 |
| L2 | 2 | 4 | 5e-4 | 5.08 | 37.7 |
| L6 | 6 | 4 | 5e-4 | 14.37 | 13.9 |
| H1 | 3 | 1 | 5e-4 | 5.47 | 36.0 |
| H2 | 3 | 2 | 5e-4 | 5.32 | 36.9 |
| H8 | 3 | 8 | 5e-4 | 5.41 | 36.4 |
| lr 1e-4 | 3 | 4 | 1e-4 | 15.62 | 18.5 |
| lr 1e-3 | 3 | 4 | 1e-3 | 4.82 | 38.2 |
| lr 2e-3 | 3 | 4 | 2e-3 | 5.37 | 35.1 |

## Running it

```sh
pip install -r requirements.txt
jupyter notebook transformer_multi30k.ipynb
```

By default the notebook loads the saved results. Set `RUN_TRAINING = True` to train all 10 runs again, which takes just under an hour on an Apple M1 Pro GPU.
