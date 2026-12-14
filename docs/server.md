# Execution guide

## Install and place the data

The same entrypoints and benchmark YAMLs run on Windows, Linux, and Vast.ai.
Use Python 3.10-3.12 with enough disk, RAM, and GPU memory for the selected models.
From a fresh checkout:

```bash
git clone https://github.com/LuuVanNhatHao/EviGraph.git
cd EviGraph
pip install -r requirements.txt
```

No additional Python environment or server YAML is required. CUDA availability,
GPU capabilities, and mixed-precision support are resolved at execution time.
The source validation scope is documented in [readiness](readiness.md).

Download the three archives linked in the [README](../README.md#benchmarks).
The expected input layout is:

```text
data/
  MR2-E/
  MR2-C/
  M4FC/
  MCFEND/
```

MR2 directories contain their original annotations, query images, and retrieval
assets. M4FC and MCFEND adapters consume the available JSONL/image exports.
Keep the complete extracted benchmark contents; metadata alone is insufficient
for visual indexing. `dataset.inputs` accepts repository-relative or absolute
paths if data reside on a different volume.

For the MR2 archive, placing `data.zip` beside `data_unzip.py` allows:

```bash
python data_unzip.py
```

The helper reuses a complete ZIP, checks free space and member CRCs, and resumes
extraction. Without a local archive it downloads the configured MR2 Drive file.
Drive quota restrictions cannot be reset by this helper. Extract the two external
archives into `data/` with the archive tool available on the host and confirm the
layout above. Compressed and extracted copies both consume disk until the ZIPs
are removed. No code changes folder permissions or filesystem attributes.

## Prepare and execute

```bash
python script/prepare.py configs/benchmarks/mr2_bi.yaml
python script/train.py configs/benchmarks/mr2_bi.yaml
python script/evaluate.py configs/benchmarks/mr2_bi.yaml
python script/analyze.py configs/benchmarks/mr2_bi.yaml
```

Select `mr2_e.yaml`, `mr2_c.yaml`, `m4fc.yaml`, or `mcfend.yaml` with the same
entrypoints. Preparation is independent of model training. It creates and checks
manifests, the training-only corpus/indexes, and per-split retrieval bundles.
The catalogue at `runs/<benchmark>/<profile>/catalog.json` identifies the exact
compatible resources. Read these links instead of selecting a directory by age.

The shared evidence budget is K=24. `prepare.py` also writes the data tables
(1, A3 and A4) into a sealed `paper/<content-id>/` bundle under the execution
root. Full MR2 preparation exports its overlap audit and blank semantic/event
annotation candidates automatically. Independent judgments and calibration
remain separate from training and cannot be inferred from model predictions.

`tqdm` bars show actual completed items, total, rate, and ETA during preparation
and training. Each validation epoch prints the complete sklearn classification
report. Set `runtime.progress: false` to disable bars.

### Selection and diagnostics

Shared defaults live in `configs/common.yaml`; overrides belong in the chosen
benchmark YAML. For example:

```yaml
execution:
  experiments: full_model
  seeds: [13]
  stage: full
```

This runs the existing full-model registration for one official seed. An explicit
experiment-ID list selects registered comparisons. `stage: pilot` chooses coverage
from selected registrations using the first configured seed. Changing pilot to
full can reuse compatible completed work. `dry_run: true` prints the plan without
model downloads or training. `limit_per_split` enables a disclosed debug subset;
its outputs cannot enter full-benchmark aggregates. No setting invents new
experiments or changes budgets automatically.

For the full-data A06 diagnostic with model seed 42:

```bash
python script/prepare.py configs/benchmarks/mr2_bi_e2e.yaml
python script/train.py configs/benchmarks/mr2_bi_e2e.yaml
python script/evaluate.py configs/benchmarks/mr2_bi_e2e.yaml
python script/analyze.py configs/benchmarks/mr2_bi_e2e.yaml
```

It runs one graph fit and one verifier fit with the registered budgets. Outputs
are isolated under `diagnostics/seed42/` and excluded from five-seed tables.
The official seeds remain 13, 44, 123, 256, and 2024.

### MR2 caption-grouped protocol

The default `dataset.mr2_split.mode: legacy_caption_grouped` groups normalized
captions separately by language using data-split seed 42. It reuses the raw
English/Chinese asset directories and unions corresponding splits for MR2-Bi.
Model outputs are isolated below `protocols/<data-protocol>/`.
`source_partitions` is an explicit alternative; group E independently prepares
`semantic_group_disjoint` resources. [Exact counts and correspondence limits](readiness.md#benchmark-comparability)
apply when comparing these protocols or historical manuscript results.

To run the existing source-file reviewer audit, set `prepare.action: audit` in
the same MR2 YAML and run `prepare.py`. This exports the R1/R4 reports without
training. It examines source partitions independently of the experiment split.

### English balanced evaluation and train-only RIS

The M4FC profile restores verdict labels and temporal assignments against pinned
metadata, using the 4,561 available-image subset. Its imbalanced English training
claims differ from the balanced evaluation selection. `missing_images: error`
requests complete eligible image coverage; `available_subset` is the tracked
choice. A local exact metadata copy can be set through
`dataset.m4fc_source.metadata_path`.

The profile enables published RIS acquisition for retained **training** image
keys. Observed article text, dates, and usable images enter the shared corpus;
held-out queries do not supply acquisition URLs. Accepted pages must predate the
owning training fact check. Source exclusions, failed links, missing dates, and
image failures remain visible in the acquisition ledger.

`dataset.m4fc_ris` controls page limits, timeouts, response byte limits, evidence
image downloads, and failed-transfer retries. The pinned URL manifest can also
be supplied with `metadata_path`. Successful HTTP snapshots and parsed payloads
are checksum-validated and reused from
`artifacts/dataset_sources/M4FC/ris_cache/`. A stopped collection can rescan its
cached URLs before continuing unfinished work. `retry_failed: true` explicitly
retries failed URLs without refetching successful pages. Zero usable documents
produce an error and diagnostics instead of a ready empty RIS corpus.

The sealed RIS bundle contains `ris_report.json`, `ris_documents.jsonl`, and
`ris_ledger.jsonl`. Final corpus counts come from the deduplicated index.
External-content origin does not remove training ownership; inspect both
`sample_ids` and `provenance.owners`. This subset/train-only protocol requires
matched reruns for prior-work comparisons.

## Runtime and memory

`runtime.device: auto` selects CUDA when available and CPU otherwise. Explicit
`cpu`, `cuda`, and `cuda:N` overrides are supported. `precision: auto` selects a
supported training precision; validation remains fp32. CUDA fp16 uses a persisted
GradScaler. Device observations and the resolved policy are fingerprinted.

| YAML field | Default | Purpose |
|---|---|---|
| `runtime.num_workers` | `auto` | Bounded preparation prefetch; up to four workers on CUDA, zero on CPU |
| `runtime.num_threads` | `null` | Resolve CPU threads from affinity/container quotas |
| `runtime.retrieval_batch_size` | `32` | Batched query inference/search |
| `runtime.image_batch_size` | `16` | Bound decoded index images and image tensors |
| `runtime.text_batch_size` | `64` | Maximum documents per text inference batch |
| `runtime.text_batch_tokens` | `16384` | Bound batch size times padded sequence length |
| `runtime.vector_device` | `auto` | Exact vector search accelerator |
| `runtime.offline` | `false` | Require populated model/source caches when true |

Text batching preserves tokenization, sequence limits, and fp32 embeddings. A
failed CUDA inference batch is split and retried; completed batch outputs remain
in CPU memory. One document that still cannot fit raises a resource error.
The PyTorch exact-search backend can use CUDA when the installed FAISS is CPU-only.

These are runtime controls. Graph training remains 50 epochs, batch 64, patience
7, learning rate 1e-4; verifier training remains 7 epochs, batch 16, accumulation
8, patience 5, learning rate 1e-5. Both select by validation Macro-F1. Hardware
detection does not reduce these scientific settings.

Missing inputs, disk, memory, incompatible resources, or unavailable explicitly
requested devices cause actionable errors. For offline execution retain model
snapshots, recorded immutable revisions, and any required source/acquisition
caches; set `runtime.offline: true` in the same YAML.

## Resume and preservation

Rerun the same command after interruption. Completed sealed stages are validated
and reused; training restores matching optimizer, scheduler, scaler, RNG,
progress, best-checkpoint state, and epoch history. A graceful stop persists at
an optimizer-group boundary. A hard kill may replay work after the last durable
checkpoint. The defaults are 25 optimizer steps or 300 seconds between recovery
checkpoints. There is no promise that an unfinished index-encoding stage resumes
from the last individual batch; only completed index bundles are reusable.

Matching configuration, data, implementation, model revisions, software, and
precision are required for continuation. Update source code only after stopping
writers. A source update can require new artifacts, even when an edit only changes
a source hash; previous files keep their original lineage.

Retain `runs/`, `artifacts/`, `model_cache/`, and `data/`, plus the exact source
commit and chosen YAML. Runs include command/job logs, recovery events, selected
checkpoints, predictions, and unrounded metrics. The acquisition cache preserves
observed web evidence. Copy these trees to persistent storage before terminating
a rented instance. A terminal multiplexer preserves a disconnected shell session,
not a terminated machine.

On Vast.ai, a persistent terminal session can be started with `tmux new -s evigraph`
when tmux is installed. Execute the same Python/YAML commands inside it. The
optional `deploy.action: backup` copies and hash-verifies the run tree to
`deploy.backup`; it is not a substitute for preserving datasets, artifacts, and
model caches. `deploy.action: verify` checks the source freeze. Neither is a
mandatory execution gate.

Human overlap judgments and development-pair files can be attached through
`dataset.overlap_annotations` and `dataset.calibration_pairs`, using the fields
described in the [overlap protocol](readiness.md#overlap-interpretation). Rerun
preparation to seal the updated audit, then analysis to create a new filtered
report. Human review changes do not alter the original operational group split
or invalidate unchanged model-training jobs. Earlier analysis revisions remain
available. Scientific changes to K, split IDs, encoders or features still need
compatible resources and checkpoints.

To collect manuscript tables from available benchmark profiles without training,
set `evaluate.action: paper` in the chosen benchmark YAML and run its normal
evaluate command. The collector writes `runs/paper/<content-id>/` with CSV,
JSON, LaTeX, source hashes and a manifest. Keep the same custom `paths` settings
when collecting runs from a different data/output volume. Missing models or
annotations remain pending; no paper scores are imported as execution results.

For the paper deposit, use the [research material checklist](readiness.md#research-deposit-contents).
Blinded retrieval annotation sheets are generated by the analysis workflow;
independent annotations must be supplied before agreement, adjudication, or
annotation-based metrics are reported.
