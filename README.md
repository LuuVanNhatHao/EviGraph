# EviGraph

Research implementation of **EviGraph: Evidence-Centric Heterogeneous Graph
Reasoning for Bilingual Multimodal Rumor Verification**.

EviGraph retrieves textual and visual evidence, constructs a heterogeneous graph
for each claim, and combines relational reasoning with multimodal verification.
The implementation supports English, Chinese, and bilingual MR2 experiments,
along with M4FC and MCFEND evaluation profiles.

## Method

- **C1 — Evidence representation:** typed claim, evidence, and provenance nodes with
  explicit directed relations.
- **C2 — Relational reasoning:** relation-conditioned attention and retrieval-weighted
  message aggregation.
- **C3 — Claim-aware aggregation:** evidence pooling conditioned on the claim,
  combined with a provenance readout and multimodal verifier.

The graph encoder uses three layers with hidden width 384 and four attention
heads. Its 1,536-dimensional representation is
`[claim; evidence; source; |claim - evidence|]`. Retrieval retains up to 24
evidence records. Final prediction combines graph and verifier probabilities
with weights 0.30 and 0.70.

See [methodology](docs/methodology.md) for the equations and graph schema, and
[experiments](docs/experiments.md) for model comparisons, training, and analysis.

## Installation

Use Python 3.10–3.12. From the repository root:

```bash
pip install -r requirements.txt
```

The same entrypoints and YAML configurations are used on Windows, Linux, and
GPU servers. Device selection and supported mixed precision are detected
automatically. Paths are relative to the repository by default.

## Benchmarks

| Dataset | Download | Extracted directories | Configurations |
|---|---|---|---|
| MR2 | [Google Drive](https://drive.google.com/file/d/1y8JUI_iuzltbnG9INwTmq8YX_QcR95rh/view?usp=drive_link) | `data/MR2-E/`, `data/MR2-C/` | `mr2_e.yaml`, `mr2_c.yaml`, `mr2_bi.yaml` |
| M4FC | [Google Drive](https://drive.google.com/file/d/1K9z-MuvKWbob4TuwukF78iDIzlhmaLbN/view?usp=drive_link) | `data/M4FC/` | `m4fc.yaml` |
| MCFEND | [Google Drive](https://drive.google.com/file/d/15I5RVfOZbTqCtSGbcd5Re95HAoOpWf-h/view?usp=drive_link) | `data/MCFEND/` | `mcfend.yaml` |

MR2-Bi combines the English and Chinese inputs. The default MR2 profile uses
caption-grouped partitions, with each language allocated separately using split
seed 42. M4FC uses the available-image verdict subset, English imbalanced
training, balanced English evaluation selection, and a shared corpus of
training-associated RIS evidence. MCFEND uses the local Chinese text-image
subset. [Benchmark protocols](docs/experiments.md#benchmarks-and-partitions)
describe the tasks, partition counts, and evidence access.

For an MR2 archive named `data.zip` in the repository root:

```bash
python data_unzip.py
```

The helper checks and reuses downloaded files and supports interrupted
extraction. Dataset attribution and original redistribution terms apply.

## Usage

```bash
python script/prepare.py configs/benchmarks/mr2_bi.yaml
python script/train.py configs/benchmarks/mr2_bi.yaml
python script/evaluate.py configs/benchmarks/mr2_bi.yaml
python script/analyze.py configs/benchmarks/mr2_bi.yaml
```

Replace the YAML filename to select a benchmark. Preparation creates manifests,
indexes, and retrieval outputs. Training runs the selected graph and verifier
stages. Evaluation validates predictions and exports metrics; analysis provides evidence
deletion, overlap, retrieval, and statistical analyses.

The experiment registry contains 27 configurations and five model seeds:
**13, 44, 123, 256, 2024**. Select experiments through the benchmark YAML:

```yaml
execution:
  experiments: full_model
  seeds: [13]
```

`experiments` also accepts registered IDs. Optional pilot, dry-run, and subset
settings use the same entrypoints. Rerunning a command reuses compatible completed
stages and resumes interrupted training from saved state.

[Execution guide](docs/server.md) covers Vast.ai, runtime settings, data
preparation, and checkpoint recovery.

## Configuration and outputs

| Location | Purpose |
|---|---|
| `configs/common.yaml` | Shared training, retrieval, and runtime settings |
| `configs/architecture.yaml` | Graph, verifier, and feature definitions |
| `configs/benchmarks/` | Benchmark inputs and task-specific settings |
| `configs/paper.yaml` | Table definitions and reporting configuration |
| `runs/<benchmark>/<profile>/catalog.json` | Paths to the manifests, index, and retrieval bundles used by a run |
| `artifacts/` | Processed data, evidence indexes, retrieval, and overlap metadata |
| `runs/` | Logs, checkpoints, predictions, and analysis outputs |

Each run records its resolved configuration, data and model identities, and
encoder revisions. Training displays tqdm progress and a classification report
after each validation epoch. Runtime settings do not alter scientific
hyperparameters automatically.

## Supplementary data

[Supplementary materials](supplementary/README.md) provide MR2 dataset
correspondence documentation, released MR2-Bi processed splits, retrieval
outputs, indexed-document metadata, and the
[document overlap report](supplementary/document_overlap_summary.json).
The accompanying manifest identifies each snapshot's protocol and checksums.

## Repository layout

```text
configs/                 Benchmark and model configuration
script/                  Python entrypoints
src/protograph_fc/        Model, retrieval, data, and experiment implementation
docs/                    Methodology, experiments, and execution guide
supplementary/           Data archive links and document overlap report
data_unzip.py            Dataset download and extraction
requirements.txt         Runtime dependencies
CITATION.cff             Citation metadata
```

The Python package name `protograph_fc` is retained for import compatibility.
Please use [CITATION.cff](CITATION.cff) when citing the software and accompanying
manuscript.
