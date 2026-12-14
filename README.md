# EviGraph

Research implementation of **EviGraph: Evidence-Centric Heterogeneous Graph
Reasoning for Bilingual Multimodal Rumor Verification**.

EviGraph retrieves evidence from a training-only corpus, constructs a directed
heterogeneous graph for each claim, and combines graph reasoning with a
multimodal verifier. This repository contains the model, benchmark adapters,
registered experiments, and tools for auditing data and reproducing analyses.

## Method

The implementation preserves three components of the scientific design:

- **C1: Evidence representation:** a typed graph of claim context, retrieved
  evidence, and provenance, with explicit directed relations.
- **C2: Relational reasoning:** relation-conditioned aggregation with observable
  retrieval importance applied to messages.
- **C3: Claim-aware evidence aggregation:** claim-conditioned evidence pooling
  and a provenance readout, followed by graph-conditioned multimodal verification.

The graph representation has 1,536 dimensions:
`[claim; evidence; source; |claim - evidence|]`. Final predictions combine graph
and verifier probabilities with fixed weights of 0.30 and 0.70.
The active evidence budget is **K=24**, shared by retrieval, graph construction,
artifact checks, annotation, and deletion analyses. This author-requested setting
replaces K=12 in the supplied manuscript revision; the manuscript must be updated
before publication. Matching K alone does not establish checkpoint compatibility.
[Methodology](docs/methodology.md) specifies the equations, edge directions,
features, objectives, and information flow. [Experimental protocol](docs/experiments.md)
defines the graph controls, ablations, and statistical procedures.

## Installation

Use Python 3.10-3.12. From the repository root:

```bash
pip install -r requirements.txt
```

The same Python entrypoints and tracked YAML files support Windows, Linux, and
GPU servers, including Vast.ai. CUDA and supported precision are detected
automatically; paths default to locations relative to the repository.
The first execution downloads missing pretrained models and records immutable
model revisions. No server-specific configuration is required.

## Benchmarks

Download the corresponding archive and place its extracted contents at the
configured input paths. MR2-Bi reads the English and Chinese directories together.

| Dataset | Download | Input directories | Benchmark YAMLs |
|---|---|---|---|
| MR2 | [Google Drive](https://drive.google.com/file/d/1y8JUI_iuzltbnG9INwTmq8YX_QcR95rh/view?usp=drive_link) | `data/MR2-E/`, `data/MR2-C/` | `mr2_e.yaml`, `mr2_c.yaml`, `mr2_bi.yaml` |
| M4FC | [Google Drive](https://drive.google.com/file/d/1K9z-MuvKWbob4TuwukF78iDIzlhmaLbN/view?usp=drive_link) | `data/M4FC/` | `m4fc.yaml` |
| MCFEND | [Google Drive](https://drive.google.com/file/d/15I5RVfOZbTqCtSGbcd5Re95HAoOpWf-h/view?usp=drive_link) | `data/MCFEND/` | `mcfend.yaml` |

These are the data snapshots used by the repository adapters. Their availability
does not establish equivalence to every original benchmark release or published
baseline. Original dataset attribution and redistribution terms still apply.

The audited snapshot yields the following **configured** partitions:

| Benchmark | Train | Validation | Test | Protocol and scope |
|---|---:|---:|---:|---|
| MR2-E | 4,899 | 613 | 609 | English caption-grouped split |
| MR2-C | 6,135 | 763 | 763 | Chinese caption-grouped split |
| MR2-Bi | 11,034 | 1,376 | 1,372 | Union of the corresponding English/Chinese splits |
| M4FC | 2,713 | 466 | 1,382 | Available-image verdict subset; temporal source partitions |
| MCFEND | 2,025 | 252 | 253 | Local Chinese text-image subset |

MR2 groups normalized captions separately by language using split seed 42 and
80/10/10 allocation. These are processed partitions, not a claim of official or
event-disjoint splits. The historical allocator is reproduced, but original run
manifests are unavailable; the manuscript's train/validation counts differ
slightly. [Split correspondence and limitations](docs/readiness.md#benchmark-comparability)
must be considered when interpreting earlier results.

M4FC uses English **imbalanced training** and the official English balanced
claim-selection rule for evaluation, restricted to 4,561 available-image verdict
examples. Preparation restores verdict metadata from the original export and
collects published RIS pages associated **only with retained training images**.
The resulting shared corpus differs from the original per-query RIS protocol.
M4FC subset results and the local MCFEND subset must be identified separately
from full-benchmark results.

## Execution

Run from the repository root:

```bash
python script/prepare.py configs/benchmarks/mr2_bi.yaml
python script/train.py configs/benchmarks/mr2_bi.yaml
python script/evaluate.py configs/benchmarks/mr2_bi.yaml
python script/analyze.py configs/benchmarks/mr2_bi.yaml
```

Replace the YAML filename to select another benchmark. `prepare.py` builds and
validates manifests, indexes, and retrieved evidence; it does not train models.
`train.py` executes the selected graph/verifier stages. `evaluate.py` validates
predictions and exports metrics. `analyze.py` runs registered evidence-deletion,
overlap, integrity, and retrieval analyses; analyses requiring independent human
annotations remain pending until those annotations are supplied.

The registry contains **27 configurations** and five official model seeds:
**13, 44, 123, 256, 2024**. Selection is configured through
`execution.experiments`, `execution.seeds`, and `execution.stage`.
`execution.experiments: full_model` selects the full EviGraph registration for
the chosen benchmark. External prior-work reproductions remain blocked until
their required recipes and artifacts are available.

For the isolated A06 end-to-end diagnostic with model seed 42, use
`configs/benchmarks/mr2_bi_e2e.yaml` with the same four entrypoints. This profile
retains the full data and training budgets; its outputs are excluded from the
official five-seed aggregates.

Rerun the same command to reuse compatible completed stages and resume training
from its durable checkpoint. Configuration, model, data, and software identities
must match. Source updates can require new artifacts; existing snapshots remain
intact. Training displays tqdm progress and a complete sklearn classification
report after each validation epoch.

## Configuration and artifacts

`configs/common.yaml` contains shared scientific and runtime settings;
`configs/benchmarks/*.yaml` selects inputs and benchmark-specific choices;
`configs/architecture.yaml` defines the model contract. Hardware detection does
not change training hyperparameters.
`configs/paper.yaml` maps manuscript tables to registrations and primary
artifacts. It contains reporting contracts and historical recipe metadata,
without prepopulated performance results.

| Output | Contents |
|---|---|
| `runs/<benchmark>/<profile>/catalog.json` | Paths to compatible data, index, and retrieval bundles |
| Manifest bundle | `train.jsonl`, `val.jsonl`, `test.jsonl`, protocol, correspondence, and class counts |
| Index bundle | `doc_store.jsonl`, `index_stats.json`, `retrieval_policy.json`, `index_contract.json` |
| Retrieval bundle | Per-sample `hits` in `<benchmark>/train.jsonl`, `val.jsonl`, and `test.jsonl` |
| Model run directory | Logs, recovery checkpoints, selected checkpoints, predictions, and validated metrics |
| Analysis directory | Per-instance analyses, annotation materials, and statistical summaries |
| `paper/<content-id>/` under the execution root | CSV/JSON/LaTeX manuscript tables, source hashes, and explicit pending statuses |

Textual and visual document counts can overlap. The index field
`independent_documents` counts external-content origin; M4FC RIS documents still
retain training-owner associations. Read these provenance fields together when
reporting corpus composition.

Generated data, model caches, weights, and results are excluded from source
control. [Reproducibility and release status](docs/readiness.md) lists the
processed splits, retrieval outputs, predictions, and statistical source data
that must accompany reported findings in a public research deposit. This source
release does not contain authenticated artifacts for the manuscript's scores.

Preparation exports the observed split and corpus tables automatically.
Training results and analyses populate their corresponding table exports only
after validation. To collect available artifacts across the five benchmark
profiles without training, set `evaluate.action: paper` in a benchmark YAML and
run the usual evaluate command. Missing runs remain pending with blank metrics.
See [manuscript reporting](docs/experiments.md#manuscript-tables) for table mapping,
confidence intervals, and the two historical graph-only controls.

Use [CITATION.cff](CITATION.cff) to cite the software and manuscript. The manuscript
is currently recorded as unpublished; no publication DOI is assigned here.

## Repository layout

```text
configs/                 Shared, architecture, and benchmark YAMLs
script/                  Unified execution entrypoints
src/protograph_fc/        Model, data, retrieval, experiment, and runtime modules
tests/                   Scientific and execution regression tests
docs/                    Methodology, experiments, execution, and release status
data_unzip.py            Resumable archive download/extraction helper
phase04_freeze.json      Source hashes and validation manifest
```

The internal Python package name `protograph_fc` is retained for import
compatibility. Public project documentation uses **EviGraph**.

See the [execution guide](docs/server.md) for dataset extraction, Vast.ai setup,
runtime overrides, checkpoint recovery, and artifact preservation.

## Validation

```bash
python -m pytest -q -p no:cacheprovider
python -m ruff check src script tests data_unzip.py --no-cache
```

The release manifest records the tested environment and source identity.
CPU fixture tests establish implementation behavior; they do not establish
benchmark performance or validate untested CUDA execution.
