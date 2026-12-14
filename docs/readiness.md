# Reproducibility and release status

This document distinguishes implementation checks from evidence needed to
reproduce the manuscript. A source release alone does not establish that a
reported experiment was run with the same data, index, model, and seed.

## Reviewer-requested research materials

The implementation, processed splits, and retrieval outputs must be released
for reproduction. The data-availability question also asks
for the observations underlying reported summary statistics. A public research
repository or supporting-information deposit can hold these materials; the
review does not require every large artifact to be stored in Git.

| Review item | Material to provide | Current evidence and status |
|---|---|---|
| R1: benchmark comparability | Exact split IDs, original-to-processed correspondence, exclusions, per-class/language counts, and matched baseline predictions | **PARTIAL**: preparation and source-audit exporters exist; historical experimental manifests and complete official MR2 correspondence are unavailable. |
| R2: M4FC protocol | Training/evaluation variants, temporal assignments, labels, retained/missing IDs, and evidence-access policy | **PARTIAL**: pinned metadata recovery and train-owned RIS acquisition are implemented and documented; full-benchmark equivalence and prior reported results are not established. |
| R3: retrieval reproducibility | Corpus documents/fields, corpus and visual-pool counts, model revisions, normalization, fusion, deduplication, and actual returned hits | **PARTIAL**: index and retrieval bundles export these fields; the manuscript's exact corpus/retrieval snapshots are not included in this source release. Independent relevance/utility labels are pending. |
| R4: leakage and overlap | Cross-partition overlap pairs/groups, threshold provenance, independent annotations, retained subset IDs/class counts, and fixed-checkpoint predictions | **PARTIAL**: audit and filtered-evaluation code exist; calibrated semantic thresholds and verified event identities are not available. |
| R5: graph information flow | Directed-edge schema, neighborhood convention, self/residual behavior, image-node connections, and provenance readout | **VERIFIED** at source/documentation level: [methodology](methodology.md) specifies the implemented graph. This does not verify benchmark scores. |
| R6: model and training details | Compatibility function, edge/node inputs, branch losses, dimensions, optimizer settings, implementation, processed splits, and retrieval outputs | **PARTIAL**: equations, code, and tracked configuration are present; experiment-linked primary artifacts remain to be deposited. |
| R7: controlled comparisons | Inputs, trainable components, heads/fusion, HGT adaptation, separate edge-weight/pooling ablations, and complete paired results | **PARTIAL**: the registered controls and factorial ablations are defined; matched multi-seed empirical results remain unverified. |
| R8: positioning | Manuscript discussion distinguishing the contribution from related structured multimodal retrieval work | **UNVERIFIED**: this is a manuscript revision requirement; suggested citations do not by themselves require additional GitHub files. |
| Data availability | Per-seed values, per-instance predictions, analysis observations, and source data behind means, SDs, intervals, and figures | **UNVERIFIED** for the manuscript: original authenticated result bundles are not available in this source tree. |

The review's request for a representative retrieval relevance/coverage evaluation
is an empirical recommendation. The annotation workflow exists, but no human
labels, agreement scores, relevance estimates, or coverage results are inferred
from code availability. Neither pending annotations nor missing experiments are
replaced with synthetic results.

## Research deposit contents

Archive the following **from the run being reported**, preserving hashes and
relative references. Large data and generated outputs remain outside source Git
history and can be deposited as release assets or in a persistent data archive.
Publish the deposit identifier with the manuscript and the exact source commit.

| Bundle | Required contents |
|---|---|
| Source/configuration | Source commit, `phase04_freeze.json`, resolved YAML/fingerprint, registry, software versions, device/precision, immutable encoder revisions, and all selected seeds |
| Processed data | Exact train/validation/test IDs and labels, source correspondence, caption/overlap groups, exclusions, retained class/language counts, and bound protocol |
| Evidence corpus | `doc_store.jsonl`, `index_stats.json`, `retrieval_policy.json`, `index_contract.json`, content hashes, owners, source URLs/dates, and permitted content snapshots |
| Retrieval | Every split's per-sample hit records, including IDs, ranks, raw/normalized/fused scores, channel membership, and provenance |
| M4FC acquisition | `recovery_report.json`, `sample_correspondence.jsonl`, `ris_report.json`, `ris_documents.jsonl`, `ris_ledger.jsonl`, URL/metadata pins, and permitted response snapshots |
| Model runs | Selected graph/verifier checkpoints, parent-checkpoint lineage, complete logs, predictions/probabilities, labels, and validation-selection records |
| Quantitative analyses | Per-seed/per-instance values, unrounded statistics, pairing/resampling identities, confusion matrices, deletion trajectories, and filtered-test membership/class counts |
| Human assessments | Annotation instructions, blank instrument, independent judgments, adjudication/provenance, agreement results, and development threshold calibration where applicable |

Where third-party redistribution is restricted, document the restriction and
provide source identifiers, hashes, acquisition instructions, and the access
route permitted by the source terms. Dataset download links alone do not replace
experiment-specific manifests and outputs. Public access to each Drive archive
must be checked separately; the links are included as supplied, without a new
accessibility or checksum certification.

Peer-review correspondence is not part of the source
release. No result archive has been fabricated to fill a missing deposit.
Software licensing and final publication citation metadata require an author
choice; this release does not assign a new license or invent a DOI.

## Benchmark comparability

### MR2 original caption-grouped protocol restoration

The main MR2 protocol is `legacy_caption_grouped`: NFKC/HTML/whitespace
normalization and lowercasing, followed by label-stratified caption-group
allocation with seed 42 and 80/10/10 ratios. English and Chinese are assigned
independently; MR2-Bi unions corresponding partitions. Source IDs and original
partitions remain traceable, while the assigned split determines index ownership.
Caption identity does not establish event identity.

The allocator was compared against historical commit
`ac8f17118a1c4d141a26124ad229ccddf0b3d5d6`, splitter blob
`85149720ea321d8ea950757dba11786fe06c247f`. All 13,782 available sample assignments
matched that replay. The following distinction remains necessary:

| Benchmark | Manuscript train / val / test | Current historical-recipe replay |
|---|---|---|
| MR2-E | 4,900 / 612 / 609 | 4,899 / 613 / 609 |
| MR2-C | 6,132 / 766 / 763 | 6,135 / 763 / 763 |
| MR2-Bi | 11,032 / 1,378 / 1,372 | 11,034 / 1,376 / 1,372 |

The test sizes agree. Exact equivalence to historical experiment IDs, checkpoints,
and scores is **UNVERIFIED** because the original run manifests are unavailable.
Samples are not moved to force a manuscript count. Full official-release
correspondence and the historical 14,700-versus-13,782 discrepancy are not
resolved solely by dense IDs or local export maps.

`source_partitions` remains an explicit alternative. Group E uses separate
`semantic_group_disjoint` resources and independent fits. A source-partition A3
count cannot be reused for a caption-grouped training index: read the bound
catalogue and count the index actually used in the reported run.

### M4FC English balanced evaluation with train-only published RIS

The configured 4,561-image subset contains 2,713 training, 466 validation, and
1,382 test instances; 394 of 4,955 eligible official verdict examples lack images
in the available export. Pinned official metadata restores the verdict task and
temporal assignments without treating manipulation labels as verdicts.
Training uses original English imbalanced claims. Evaluation uses the official
English balanced claim-selection rule; the retained subset need not be 50/50.

Only retained training image keys contribute RIS URLs. Documents require usable
observed article content and a publication date before the owning training
fact-check timestamp; fact-check sources and excluded pages remain in the ledger.
All splits query this shared training-only index. This differs from the original
per-query RIS benchmark and requires matched evidence access for comparisons.

`independent_external_document` denotes external web origin. It does **not**
mean that RIS documents are ownerless: each accepted document retains training
associations in `sample_ids` and `provenance.owners`. Deduplication merges owners;
all owners must belong to the bound training manifest. Table A3 should clarify
this terminology, for example with 'external web documents (training-associated)'.
Actual corpus counts and all-record ownership must be verified from the run's
validated `doc_store.jsonl`, not inferred from URL counts or a progress log.

### MCFEND

The available local Chinese text-image subset has 2,025 / 252 / 253 instances.
Its source correspondence to the full multi-source benchmark is unverified.
Results must identify this subset and cannot be imported as a matched comparison
to the complete original benchmark.

## Overlap interpretation

The configured pHash is 64-bit with Hamming distance at most **4**. BGE-M3
candidate thresholds are **0.90** within language and **0.92** across languages.
These are declared engineering cutoffs, not independently calibrated semantic
or event ground truth. A separate event cosine threshold of 0.80 is not part of
the implementation. Event assertions require supplied, justified event identities.

The source audit exports `official_split_correspondence.json`,
`sample_discrepancies.jsonl`, `split_class_distribution.json`,
`cross_partition_overlap.json`, `overlap_groups.jsonl`,
`group_disjoint_split_manifest.json`, and `r1_r4_verification.json`.
Set `prepare.action: audit` in the selected MR2 YAML and use the same prepare
entrypoint. This mode audits source partitions independently of the main
caption-grouped experiment. Missing semantic execution stays unavailable;
missing independent annotations or provenance stay PARTIAL/UNVERIFIED.

Canonical URL overlap is implemented. Response-content hashes support snapshot
integrity and deduplication; a completed cross-partition document-content leakage
evaluation cannot be claimed solely from their existence. Semantic overlap groups
are operational components, not validated repeated-event identities.

## Source validation

The preceding release passed 238 Windows/Python 3.10 CPU regression cases with
one actual-CUDA test skipped. Its JUnit SHA-256 was
`fd841822f83854e5eb3982073177ab85de2971cde4e7963da872a1a02d9bd428`.
The current release validation is recorded in `phase04_freeze.json`.

Publication cleanup changes comments, docstrings, branding, and documentation.
Executable AST comparison checks model/data/runtime preservation; source-based
fingerprints are refreshed because comments also change file bytes. Existing
artifacts keep their original identities and are not recertified as new runs.
The configurations, objectives, training budgets, 27 experimental registrations,
and five official seeds are retained.

Native Linux/CUDA execution and full benchmark performance are not established
by Windows CPU fixture tests. Server progress logs do not establish an
independently validated run bundle. No benchmark training is executed
locally as part of source publication.
