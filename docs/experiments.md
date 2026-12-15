# Experimental protocol

Experiments are registered in `src/protograph_fc/experiments/registry.py`.
Benchmark YAMLs select the data, model comparisons, seeds, and execution scope.
The registered matrix contains 27 configurations and five model seeds:
13, 44, 123, 256, and 2024.

## Benchmarks and partitions

| Benchmark | Prediction task | Train | Validation | Test | Profile |
|---|---|---:|---:|---:|---|
| MR2-E | Three-class rumor verification | 4,899 | 613 | 609 | English caption-grouped |
| MR2-C | Three-class rumor verification | 6,135 | 763 | 763 | Chinese caption-grouped |
| MR2-Bi | Three-class rumor verification | 11,034 | 1,376 | 1,372 | Union of the corresponding language splits |
| M4FC | True/false verdict prediction | 2,713 | 466 | 1,382 | Available-image subset; temporal source partitions |
| MCFEND | Real/fake news detection | 2,025 | 252 | 253 | Local Chinese text-image subset |

Counts describe the configured data snapshots. Each processed manifest records
sample IDs, original-to-processed correspondence, classes, languages, and
exclusions. Task classes are represented as supported, refuted, and
not_enough_evidence for MR2; the external tasks use supported/refuted.

The MR2 `legacy_caption_grouped` profile normalizes captions using NFKC, HTML
unescaping, whitespace normalization, and lowercasing. It allocates caption
groups within class strata using split seed 42 and 80/10/10 group ratios.
English and Chinese are allocated independently; MR2-Bi joins corresponding
partitions. Original source IDs remain stable when a sample changes partition.

`source_partitions` uses the input partition assignments.
`semantic_group_disjoint` allocates connected overlap components to separate
partitions using grouping seed 13. These are distinct data protocols with
their own manifests, training indexes, and model runs. The
[released supplementary snapshots](../README.md#supplementary-data) identify their
protocols and counts separately.

M4FC uses original English imbalanced training claims and the English balanced
claim-selection rule for evaluation. The 4,561-image subset retains original
temporal assignments; 394 of the 4,955 eligible verdict examples lack images.
The shared RIS corpus is collected from retained training-image keys only.
This evidence access differs from per-query RIS, so comparisons must use the
same samples, training variant, and evidence availability. MCFEND results refer
to the listed local subset.

## Registered comparisons

| Group | IDs | Comparison |
|---|---|---|
| Graph encoders | A01–A06 | Matched pooling, GCN, GAT, R-GCN, matched HGT, EviGraph |
| Aggregation ablations | B01–B03 | Retrieval edge weighting, claim-aware pooling, and their joint removal |
| Relation/readout ablations | C01–C04 | Relation typing, claim–evidence distinctions, same-source edges, source readout |
| Input/component models | D01–D04 | Text only, claim and image, graph-free evidence verifier, evidence-free system |
| Group-disjoint models | E01–E03 | Independently trained pooling, matched HGT, and EviGraph |
| Benchmark models | F01–F04 | MR2-E, MR2-C, M4FC, MCFEND |
| Prior-work references | G01–G03 | External reproduction entries requiring their corresponding recipes |

A06 is the full bilingual model. B04 identifies A06 as the full weighting/pooling
combination rather than adding another fit. All graph comparisons share the
permitted node inputs, evidence sets, and 1,536-dimensional four-part readout.
The operator definitions are:

| Encoder | Message operator | Attention/normalization |
|---|---|---|
| A01 pooling | No message-passing layers | Claim-aware evidence readout |
| A02 GCN | Directed homogeneous graph with operator self edges | Incoming-degree normalization |
| A03 GAT | Directed homogeneous attention | Destination/head softmax over incoming edges |
| A04 R-GCN | Relation-specific transforms and self transform | Neighbor-count normalization per relation |
| A05 matched HGT | Type-specific Q/K/V, relation matrices, meta-relation priors | Destination/head attention across incoming relations/types |
| A06 EviGraph | Relation-enriched values and retrieval-weighted messages | Destination/relation/head softmax |

Matched HGT is a static task adaptation using the same observable edge weights
and claim-aware readout. GCN, GAT, and R-GCN retain their respective update
operators. All models use the common task head and mean source readout.

Operator references: [GCN](https://arxiv.org/abs/1609.02907),
[GAT](https://arxiv.org/abs/1710.10903),
[R-GCN](https://arxiv.org/abs/1703.06103), and
[HGT](https://arxiv.org/abs/2003.01332).

B01 sets retrieval-derived edge weights to one. B02 replaces claim-aware pooling
with masked mean pooling. B03 applies both interventions. For metric M, the
factorial interaction is M11−M01−M10+M00; marginal effects average the paired
weighting/pooling differences.

C01 coarsens relation labels; C02 coarsens claim–evidence distinctions; C03 removes
same-source evidence connections; C04 zeros the source readout block while
retaining representation width and graph pathways. A01 still uses the graph
readout; D03 is an independently trained verifier with no graph dependency.

Reference recipes for additional graph-only controls are recorded under
`historical_controls` in `configs/paper.yaml`. The executable registrations and
their resource requirements are defined by the registry.

## Training

Training is sequential: fit the graph model, extract detached graph features,
then fit the multimodal verifier. CLIP remains frozen; XLM-RoBERTa and the active
verifier projections/head are trainable.

| Setting | Graph | Verifier |
|---|---:|---:|
| Maximum epochs | 50 | 7 |
| Batch size | 64 | 16 |
| Gradient accumulation | — | 8 |
| Learning rate | 1e-4 | 1e-5 |
| Early-stopping patience | 7 | 5 |
| Weight decay | 1e-4 | 1e-4 |
| Gradient clipping | 1.0 | 1.0 |
| Checkpoint selection | Validation Macro-F1 | Validation Macro-F1 |

Class weights use training frequencies. The objectives and loss reductions are
specified in [methodology](methodology.md#training-objectives-and-prediction).
Model and configuration selection use validation data. Each run retains its
seed, resolved configuration, parent graph-checkpoint identity, predictions,
and metrics.

## Overlap analyses

The overlap workflow measures exact normalized captions, image SHA-256,
64-bit pHash, BGE-M3 semantic/cross-lingual candidates, and associated-document
reuse. The current configuration uses pHash distance ≤5, semantic/cross-lingual
cosine ≥0.90, and event-candidate cosine ≥0.80. Released snapshots retain the
rules recorded in their own metadata.

Operational groups are connected components under the configured signals.
Semantic proposition equivalence and event identity are distinct annotation
tasks. Fixed-checkpoint filtering removes affected test instances while keeping
the trained model and retrieval index fixed. Group-disjoint model comparisons
instead use independently trained models on the grouped partitions.

Canonical-URL and SHA-256 comparisons measure reuse of observed prepared
document text across train–validation, train–test, and validation–test. Outputs
include pair counts, affected-sample counts, and their denominators. Document
sharing and training ownership are recorded separately.

## Evidence deletion

Deletion removes selected evidence, reconstructs the graph and verifier input,
and keeps the selected model weights fixed. The reference class is the original
full-system prediction. Orders include model pooling, random order averaged over
ten fixed-seed permutations, and leave-one-out importance.

Reports include top-1/top-3 probability drop, Flip@3, normalized deletion AUC,
per-claim trajectories, and evidence coverage. Wilson intervals use the original
claim count. Applying that formula to averaged random-order flip rates is an
approximation; the export also retains a claim-bootstrap sensitivity interval.

## Statistical reporting

Accuracy, Macro-F1, and per-class F1 are reported per model seed, with mean and
sample standard deviation over the five official seeds. Paired comparisons use
aligned test IDs and preserve the pairing across models and seeds. The default
bootstrap uses 2,000 resamples, seed 13, and 95% percentile intervals. When groups
are used as resampling units, their constituent instances remain together.

Random permutations are averaged within each original claim. Seed variation and
test-instance uncertainty are reported separately. Numeric artifacts retain
full precision; table display columns provide rounding.

## Retrieval assessment

The annotation workflow samples claims by language/class strata and compares
BM25, BGE-M3, CLIP, and hybrid retrieval on the same corpus. Independent sheets
cover semantic relevance, verification utility, stance, and near duplication.
Agreement and adjudication retain the annotation provenance.

P@24 uses the retained evidence budget as its denominator. Coverage@24 measures
claims with at least one useful evidence item. Image eligibility and incomplete
evidence sets are recorded with the sampling manifest.

## Table exports

`configs/paper.yaml` maps data, model, and analysis artifacts to the manuscript
tables. Preparation exports split counts, corpus composition, and overlap
settings. Evaluation and analysis export performance, statistical comparisons,
and evidence-deletion results as CSV, JSON, and LaTeX.

Use `evaluate.action: paper` with the usual evaluate entrypoint to collect the
available benchmark profiles. Export manifests record the source artifacts and
their fingerprints; unavailable measurements remain explicitly identified.
