# GIRNet

Official research code for **GIRNet: Directed-Graph Learning for Interpretable
Microphone Bleed Reduction**.

GIRNet is an end-to-end waveform separator for ordered close-microphone
recordings. It estimates a segment-level directed graph in which
`A[i, j]` represents source `j` leaking into microphone `i`, then uses those
same edge values to weight cross-microphone message passing. The graph is not
row-normalized and is supervised from known acoustic paths in simulated data.

**Authors:** Rajesh Rameshbabu, Santhosh Reddy, Ryan M. Corey, and Padmanabhan
Rajan.

- Supplementary website: <https://listeningtech.github.io/girnet/>

![GIRNet architecture](docs/figures/architecture.png)

## Main results

The principal test set contains 4,500 five-second convolutive mixtures from 50
held-out MUSDB18HQ songs. The level of each of the 12 directed paths of every
mixture is drawn independently from -40 to 0 dB (training levels are redrawn
every epoch), so the graph cannot be matched by one global contamination level
or by recognizing a fixed level pattern.

| System | SI-SDRi | SIRi | SAR | SDXDB23 SI-SDRi (zero-shot) |
|---|---:|---:|---:|---:|
| GIRNet | 6.32 | 12.35 | 17.24 | 5.01 |
| Attention (equal size) | 6.38 | 12.65 | 17.00 | 4.84 |
| HTDemucs (matched) | 7.13 | 15.03 | 17.94 | 7.95 |
| KAMIR | -1.23 | 4.04 | 13.57 | 0.15* |
| cGANIR (matched) | -2.43 | 2.68 | 12.14 | -5.67 |
| CAE (matched) | -2.50 | 6.94 | 8.85 | -2.29 |

*KAMIR has no training; its SDXDB23 result is unchanged from the first release.
Attention minus GIRNet on MUSDB: +0.06 dB [-0.02, 0.14] (not statistically resolved).

| Graph recovery (GIRNet, random-level test) | Value [95% song CI] |
|---|---:|
| Within-mixture correlation | 0.784 [0.766, 0.801] |
| Pair-order accuracy | 80.0% |
| Strongest-edge accuracy | 50.8% (8.3% chance) |
| Edge MAE | 5.45 dB |
| Within-mixture correlation on the nine-level grid stress test | 0.800 |

With separator weights fixed, replacing the predicted graph changes SI-SDRi by
+0.11 dB [0.04, 0.17] (oracle), -1.23 dB [-1.36, -1.11] (all edges equalized),
-2.89 dB [-3.08, -2.72] (oracle values on permuted edges), -3.63 dB [-3.89, -3.39]
(transposed oracle) and -5.71 dB [-6.09, -5.34] (no messages). The separator depends on
which path carries which level and in which direction, not only on how much is
exchanged.

All numbers, with confidence intervals and the first-release values side by
side, are in [`results/RESULTS_ALL.md`](results/RESULTS_ALL.md); per-experiment
summaries and provenance are under [`results/`](results).

## Repository layout

```text
girnet/                       model, losses, data, metrics, provenance
configs/                      canonical GIRNet and controlled variants
scripts/                      manifest generation, training, evaluation
tests/                        CPU-only smoke and reporting tests
docs/                         architecture and experimental protocols
results/                      aggregate results and provenance
legacy_v3/                    archived TensorFlow/GAT prototype
```

The current PyTorch V4 implementation is independent of the archived V3
prototype. External methods such as HTDemucs, cGANIR, CAE, and KAMIR are
comparison systems only; GIRNet does not use their architectures or weights.

## Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install the PyTorch build appropriate for the local CUDA version when GPU
training is required.

## Data preparation

The code reads an independently obtained copy of official MUSDB18HQ. Audio is
not redistributed by this repository.

First index the official stems, then build the uniform convolutive protocol and
disjoint room banks:

```bash
python scripts/build_manifest.py \
  --musdb-root /path/to/musdb18hq \
  --output-dir manifests

python scripts/build_convolutive_manifests.py \
  --instantaneous-dir manifests \
  --output-dir paper_spl/convolutive/full_v2
```

Then construct the heterogeneous manifests (songs, segments, rooms) and the
random per-edge level manifests used in the paper:

```bash
python scripts/build_heterogeneous_manifests.py \
  --source-dir paper_spl/convolutive/full_v2 \
  --output-dir paper_spl/convolutive/heterogeneous_v1

python scripts/build_random_level_manifests.py \
  --source-dir paper_spl/convolutive/heterogeneous_v1 \
  --output-dir paper_spl/convolutive/random_levels
```

Train, validation, and test songs and room banks are disjoint. See
[`docs/HETEROGENEOUS_PROTOCOL.md`](docs/HETEROGENEOUS_PROTOCOL.md).

## Training

```bash
python scripts/train.py --config configs/girnet_heterogeneous.yaml
```

The canonical configuration uses cross-channel edge features (`edge_features:
xcov`), 5-s, 44.1-kHz segments, AdamW, BF16 autocast, effective batch size 4, at
most 200 epochs, and validation-only early stopping. Training resumes from
`latest.pt` with `--resume`. Output checkpoints and histories are excluded from
Git. Loss ablations: `configs/girnet_heterogeneous_no_adj.yaml` and
`configs/girnet_heterogeneous_no_hsic.yaml`; equal-size attention:
`configs/attention_heterogeneous.yaml`.

Controlled exchange variants use the same encoder and decoder:

- `local`: no cross-microphone exchange;
- `tac`: transform-average-concatenate exchange;
- `attention`: four-head self-attention;
- `girnet`: supervised directed edges and graph-weighted exchange.

## Evaluation and graph interventions

```bash
python scripts/evaluate_convolutive.py \
  --manifest paper_spl/convolutive/random_levels/test_random.jsonl \
  --checkpoint runs/random_levels/girnet/best.pt \
  --output-dir evaluations/girnet

python scripts/evaluate_graph_interventions.py \
  --manifest paper_spl/convolutive/random_levels/test_random.jsonl \
  --checkpoint runs/random_levels/girnet/best.pt \
  --output-dir evaluations/interventions

python scripts/evaluate_graph_transpose_intervention.py \
  --manifest paper_spl/convolutive/random_levels/test_random.jsonl \
  --checkpoint runs/random_levels/girnet/best.pt \
  --output-dir evaluations/transpose_intervention
```

Graph-recovery metrics with song-level bootstrap intervals:

```bash
python scripts/analyze_heterogeneous_graph.py \
  --manifest paper_spl/convolutive/random_levels/test_random.jsonl \
  --predictions evaluations/girnet/predicted_adjacency.npy \
  --output-dir evaluations/girnet/graph
```

Evaluation provenance records checkpoint and manifest hashes, configuration,
metric definitions, software versions, model size, source ordering, sampling
rate, counts, and random seeds. Confidence intervals resample complete songs;
paired comparisons reuse the same sampled songs.

## Verification

The lightweight tests use synthetic tensors and require neither MUSDB18HQ nor
a GPU:

```bash
python -m unittest discover -s tests -v
```

## Interpretation limits

The learned graph is reliable for ranking directed paths, but its dB estimates
are compressed (slope about 0.64) and should be read as relative, not absolute,
levels. Ground-truth paths come from simulated room responses only.
Saraga scores are reference-free, model-derived descriptors rather than
measured contamination percentages. The current implementation is trained for four
ordered channels and segment-constant, broadband paths.

## Legacy implementation

The original TensorFlow/Spektral prototype is retained under
[`legacy_v3/`](legacy_v3/) for historical reference. It is not used to produce
the V4 results reported above.
