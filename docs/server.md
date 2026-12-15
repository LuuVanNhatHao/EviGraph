# Execution guide

## Installation

Windows, Linux, and Vast.ai use the same benchmark YAMLs and Python entrypoints.
Use Python 3.10–3.12 and install the runtime dependencies:

```bash
git clone https://github.com/LuuVanNhatHao/EviGraph.git
cd EviGraph
pip install -r requirements.txt
```

The entrypoints initialize output directories, logging, model caches, and
checkpoint state. CUDA and supported precision are detected at runtime.

## Dataset layout

Download the archives linked in the [README](../README.md#benchmarks) and extract
them to the configured directories:

```text
data/
  MR2-E/
  MR2-C/
  M4FC/
  MCFEND/
```

Preserve annotations, query images, and retrieval assets. Relative paths resolve
from the repository root; `dataset.inputs` also accepts absolute paths.

For `data.zip` in the repository root:

```bash
python data_unzip.py
```

The helper reuses complete downloads, checks available storage and extracted
members, and continues unfinished extraction. Extract the external archives
into `data/` with their dataset directory names intact. Allocate space for both
the archives and extracted data.

## Prepare, train, evaluate, and analyze

```bash
python script/prepare.py configs/benchmarks/mr2_bi.yaml
python script/train.py configs/benchmarks/mr2_bi.yaml
python script/evaluate.py configs/benchmarks/mr2_bi.yaml
python script/analyze.py configs/benchmarks/mr2_bi.yaml
```

Select `mr2_e.yaml`, `mr2_c.yaml`, `m4fc.yaml`, or `mcfend.yaml` with the same
commands. Preparation builds the processed manifests, training-only corpus,
indexes, retrieval outputs, and applicable overlap metadata.

`runs/<benchmark>/<profile>/catalog.json` identifies the resources used by the
execution profile. Individual bundles retain their protocol, source identities,
and file hashes. Data tables are exported during preparation; performance and
analysis tables are exported from their corresponding run outputs.

## Experiment selection

Set the selection in the benchmark YAML:

```yaml
execution:
  experiments: full_model
  seeds: [13]
  stage: full
```

`experiments: all` selects that benchmark's registered comparisons; an ID list
selects a subset. `stage: pilot` runs the selected coverage using the first
configured seed. `dry_run: true` displays the execution plan, and
`limit_per_split` selects a debugging subset. Full benchmark aggregates use the
complete configured data and official seed set.

`mr2_bi_e2e.yaml` provides a separate A06 diagnostic profile with seed 42.
It uses the same entrypoints and full training budgets, with outputs isolated
from the five-seed experiment aggregates.

## MR2 protocols

`dataset.mr2_split.mode: legacy_caption_grouped` is the default caption-grouped
profile. It assigns English and Chinese separately with split seed 42 and joins
their corresponding partitions for MR2-Bi. `source_partitions` preserves input
assignments; group-disjoint experiments use `semantic_group_disjoint`.

For source-data correspondence and overlap reports, set `prepare.action: audit`
in the same YAML and run the prepare command. This mode inspects the source
partitions without training. [Experimental protocols](experiments.md) describe
the partition and overlap definitions.

## M4FC English balanced evaluation and train-only RIS

The M4FC profile restores verdict labels and temporal assignments against pinned
metadata. It uses English imbalanced training claims and balanced evaluation
selection over the available-image subset. The tracked missing-image policy is
`available_subset`; `missing_images: error` requests complete eligible coverage.
An exact local metadata copy can be specified through
`dataset.m4fc_source.metadata_path`.

Published RIS URLs are selected using retained training-image keys. Accepted
documents require observed article text and a publication date before the
owning training fact check. All splits retrieve from the shared training-only
corpus. Source exclusions, transfer failures, and missing dates are retained in
the acquisition ledger.

`dataset.m4fc_ris` controls transfer limits, page limits, timeouts, image
downloads, and retries. Valid HTTP snapshots and parsed documents are reused
from `artifacts/dataset_sources/M4FC/ris_cache/`. Rerunning preparation continues
unfinished collection; `retry_failed: true` retries failed URLs. The resulting
bundle contains `ris_report.json`, `ris_documents.jsonl`, and `ris_ledger.jsonl`.

## Hardware and memory

| YAML setting | Default | Purpose |
|---|---|---|
| `runtime.device` | `auto` | CUDA when available; explicit CPU/CUDA selection is supported |
| `runtime.precision` | `auto` | Supported training precision; validation remains fp32 |
| `runtime.num_workers` | `auto` | Bounded preparation prefetch |
| `runtime.num_threads` | `null` | Resolve CPU affinity/container capacity |
| `runtime.retrieval_batch_size` | `32` | Batched query inference and search |
| `runtime.image_batch_size` | `16` | Bound decoded images and image tensors |
| `runtime.text_batch_size` | `64` | Maximum texts per inference batch |
| `runtime.text_batch_tokens` | `16384` | Bound padded inference tokens |
| `runtime.vector_device` | `auto` | Exact vector-search accelerator |
| `runtime.offline` | `false` | Use populated model and acquisition caches |

Text inference uses bounded batches and retries a failed CUDA inference batch
in smaller parts while preserving tokenization, sequence limits, and fp32
embeddings. The exact-search backend can use PyTorch CUDA when FAISS is CPU-only.
Training budgets remain those specified in YAML.

Progress bars display completed items, rate, and ETA. Every validation epoch
prints a classification report. Set `runtime.progress: false` to disable bars.

## Interruption and recovery

Rerun the same command after interruption. Compatible completed stages are reused;
training restores the optimizer, scheduler, AMP scaler, RNG, selected checkpoint,
and progress state. The default recovery interval is 25 optimizer steps or
300 seconds. An abrupt termination can replay work after the last checkpoint.
Completed index bundles are reusable; unfinished index encoding can restart.

Continuation checks the resolved configuration, data, model, software, and
precision identities. Keep these settings consistent for a resumed run.
Copy `runs/`, `artifacts/`, `model_cache/`, and `data/` to persistent storage before
terminating a rented instance. A terminal session survives disconnection only
while its machine remains active.

On Vast.ai, `tmux new -s evigraph` can host the same commands when tmux is
available. No additional server configuration file or mandatory deployment
verification step is required.

## Analysis inputs and exports

Semantic/event judgments can be supplied through `dataset.overlap_annotations`;
development calibration pairs use `dataset.calibration_pairs`. Rerunning the
corresponding preparation/analysis stages records a new analysis version while
retaining the original model-run identity.

Set `evaluate.action: paper` and run the usual evaluate command to collect
available benchmark tables. Output bundles include CSV, JSON, LaTeX, and source
references. Dataset and retrieval downloads are listed in
[supplementary materials](../README.md#supplementary-data).
