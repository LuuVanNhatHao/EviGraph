# Experimental protocol

The implementation is in `src/protograph_fc`. Shared scientific settings are defined in `configs/common.yaml` and `configs/architecture.yaml`; `phase04_freeze.json` records the validated source identity.


## Independent graph baseline contracts

Implementations: `src/protograph_fc/models/baselines.py`; factory `build_encoder`; no family points at the historical `hgt` alias. The EviGraph class is imported unchanged only for A06/B/C/D04/E03/F. Each other graph family has its own encoder class and propagation layer. No PyG installation is needed.

Let H∈R^(N×384), source j, destination i, head width d=96 and four heads. All graphs retain observed directed multiedges. Padding and incident edges are excluded. Initial task projection is LN(1040)→384→GELU→dropout plus typed node embedding. Heterogeneous node types remain in this common input adapter even for homogeneous propagation; relation labels are erased only inside GCN/GAT operators.

| Family | Implemented propagation | Labels/attributes | Normalization |
| --- | --- | --- | --- |
| A01 matched pooling | No message operator | same permitted typed inputs and evidence/source sets | same additive claim-aware readout as A06 |
| A02 directed GCN | ReLU(D^-1/2 (A+I) D^-1/2 H W + b) | A[i,j] counts each incoming multiedge; labels and weights ignored | incoming row degree used on both diagonal factors; directed extension, not an undirected original-task reproduction |
| A03 GAT | e_ij^h=LeakyReLU(a_s^h·Wh_j+a_t^h·Wh_i, .2); concat_h Σ_j softmax_i(e)^h Wh_j; bias/ELU | directed homogeneous conversion; operator self edges; weights ignored | all incoming edges including self, per destination/head |
| A04 R-GCN | ReLU(W_0 h_i+b+Σ_r Σ_j∈N_r(i) W_r h_j / |N_r(i)|) | full independent relation matrices, no basis reduction; weights ignored | neighbor count per destination/relation |
| A05 Matched HGT | type-specific Q/K/V; q_iᵀ(k_j W_ATT,r) μ_(typej,r,typei)/sqrt(d); message v_j W_MSG,r | relation/head matrices, meta-relation/head priors, observable post-softmax edge weights | softmax across all incoming relations/types for one destination/head |
| A06 EviGraph | frozen E04–E07, shared affine QKV, relation-enriched values, weighted messages and gated FFN refinement | versioned graph schema and importance semantics | separate destination/relation softmax |

Matched HGT uses destination-type output transforms, GELU, dropout, a learned type-specific sigmoid residual blend and type-specific LayerNorm. It uses full neighborhoods on static graphs, without relative temporal encoding or HGSampling. Observable importance multiplies messages after attention. It is an **edge-augmented static HGT task adaptation**, never advertised as unmodified vanilla HGT. Its operations and source class differ from EviGraph: type-specific projections, relation matrices, meta-relation priors and cross-relation attention competition. No extra vanilla-HGT configuration is required for the selected control; adding it later costs five configuration-seed runs and ten sequential fits.

All task adapters retain mean source pooling and z_G=[claim;evidence;source;|claim−evidence|]∈R^1536. The classifier is 1536→384→192→C, GELU/dropout .25, C=3 for MR2 and C=2 for M4FC/MCFEND. Additive tanh claim pooling and consistency .01 are matched across A. GCN/R-GCN use ReLU updates; GAT uses ELU; HGT uses its own update, not EviGraph's gated FFN. Common input/head dropout .25 remains, with HGT update dropout; different operators have different active parameter budgets.

Parameter counts, including inactive frozen parameters, come from actual model definitions and are recorded in run artifacts. Trainable counts are not a claim every type/relation is observed. Real verifier/pretrained-memory/latency measurements remain server work; no injected model count substitutes for them.

The EviGraph relation-key additive term q_i·u_r is constant inside a destination/relation neighborhood, so softmax cancels it exactly. It does not alter within-relation rankings. Relation partitioning, semantic q/k attention, relation-enriched **values**, and retrieval post-softmax weighting remain distinct active operations. Independent NumPy references verify this property and the baseline kernels.

References for mathematical identities (independent local implementations, not copied official code): [GCN](https://arxiv.org/abs/1609.02907), [GAT](https://arxiv.org/abs/1710.10903), [R-GCN](https://arxiv.org/abs/1703.06103), [HGT](https://arxiv.org/abs/2003.01332), [official pyHGT reference repository](https://github.com/acbull/pyHGT). HGT code was not installed or copied. Prior-work G01–G03 are a different system-level reproduction category.


## Controlled ablations and component experiments

The 27 configurations and 135 seed intents are registered centrally; blocked prior-work entries remain blocked. Registered trainable configurations execute through `python script/train.py BENCHMARK.yaml` after resource binding. The runtime registry is the source of truth; no per-seed source configuration files are generated. Never edit a bound configuration after test evaluation.

The main MR2 split follows the historical caption-grouped protocol. MR2 A-D/F/G
registrations now refer to `legacy_caption_grouped`; E01-E03 retain their
separate semantic-group-disjoint protocol. IDs, model definitions, contributions,
budgets and five official model seeds are unchanged. Data-split seed 42 is
independent of those model seeds. The optional A06 model-seed-42 diagnostic also
uses the restored main split. External benchmarks keep their source-partition
contracts. No new experiment or automatic full training run is introduced.
Historical scores/checkpoints are not certified from reproduced split counts;
they require their original manifests and compatible model/result lineage.

F03 uses English imbalanced training,
English balanced evaluation and published RIS owned by train image queries
only. Counts, model switches, training budgets and the five official seeds are
unchanged; the protocol and corpus snapshot receive new fingerprints. The
4,561 available-image subset cannot enter full-benchmark tables. Published
per-query RIS scores are not directly matched comparisons for this train-only
corpus; a comparison must use the same retained sample IDs, claim variants,
source partitions and evidence access. Acquisition details and remaining
empirical limitations are in the [readiness report](readiness.md#m4fc-english-balanced-evaluation-with-train-only-published-ris).

| ID | Intervention | Held constant / declared difference |
| --- | --- | --- |
| B01 | W=0,P=1 | only retrieval-origin edge weights become one; static weights, topology, multiplicity, labels, semantic inputs and readout remain |
| B02 | W=1,P=0 | masked mean evidence; all evidence and other readout blocks remain; scorer frozen |
| B03 | W=0,P=0 | same two interventions, jointly |
| B04 | W=1,P=1 | alias A06 only if bound data/retrieval/features/architecture/budget/seed/policy identities match |
| C01 | relation_typing=false | coarsen labels, preserve directed endpoints and every parallel edge; normalization domains also coarsen and must be disclosed |
| C02 | claim_evidence_relations=false | coarsen only claim–evidence distinctions; preserve multiplicity/endpoints |
| C03 | same_source_relations=false | remove only the targeted evidence–evidence pathway |
| C04 | source_readout=false | zero the source readout block, preserve 1536 width, nodes, message pathways and classifier |
| D01 | graph/evidence/images disabled | independently trained text-only verifier; no graph module, features or checkpoint |
| D02 | graph/evidence disabled | independently trained claim-and-image verifier |
| D03 | graph disabled | independently trained graph-free verifier retaining evidence text and permitted claim images |
| D04 | retrieved_evidence=false | independently train graph and verifier under empty-evidence policy; retain permitted claim-image context |

C04 removes readout, not source nodes/all provenance edges. Source-pathway G is not conflated with C04 and no additional full-source removal fit was silently added. A01 retains graph-derived four-part readout inputs and has no message layers; D03 has no graph dependency at all. Existing masking experiments stay inference sensitivity diagnostics.

For each seed and each evaluation level, report Δ_W=M11−M01, Δ_P=M11−M10, I=M11−M10−M01+M00; marginal W=[(M11−M01)+(M10−M00)]/2 and marginal P=[(M11−M10)+(M01−M00)]/2. `statistics.factorial` exports per-seed values, mean, sample SD and t-based mean CI. Interaction is not declared synergistic without actual evidence.

Group E uses fresh semantic-group-disjoint manifests/index/retrieval/features and independent fits for A01/A05/A06 equivalents. The original checkpoint may be reused only for filtered **test** subsets with unchanged inputs. Event-disjoint and same-event-excluded labels require independently justified event definitions and adequate event ID coverage; caption or semantic clusters cannot provide that evidence.

Supplementary inference diagnostics include graph/text/image genuine metadata-only input, identifier permutation, exact-normalized duplicate filtering, justified same-event removal, random training-document replacement, and source publisher-metadata masking. They preserve the frozen model, document distribution changes, and are not new scientific mechanisms. Metadata-only zeros semantic graph slots, excludes raw claim/evidence text and decoded images, and exposes only structural counts to verifier text. It is not an independently trained metadata-only classifier.

Duplicate filtering does not claim semantic near-duplicate detection without calibrated groups. Random replacement draws distinct eligible train-index documents without self owners, retains original rank/importance slots and does not silently pad inadequate pools. Publisher masking keeps distinct internal source nodes but collapses exposed publisher domains; publisher names embedded in ordinary evidence prose are not guaranteed removed. No unfavorable diagnostic is suppressed.


## Full-system evidence attribution contract

Implementation: `attribution.deletion_sample`, `runtime.RebuildingSystem`, `analysis.execute_analysis`. The predictor accepts only a sample and a retained subset of original hits; no retrieval callback exists. Canonical sample evidence is cleared, and every intervention constructs a fresh graph, source nodes/edges, node features, graph embedding/logits, verifier text, graph-conditioned verifier prediction and the same .30/.70 argmax policy. Frozen model weights may be reused, but no original graph/source/feature output is reused as an intervened output.

Freeze the unique original K≤24 candidate records and their hash. Store original predicted class c=argmax p(0). Rankings are: (1) reproducible random permutations; (2) descending observed fused retrieval score, missing score zero; (3) descending actual exported beta aligned by atom ID; (4) descending initial leave-one-out influence p_c(0)−p_c(E\{e}). LOO is computed once from the original set, not dynamically reranked. Score ties resolve by lexicographic stable atom ID.

For a fixed order and n>0 candidates, p_c(r) is the full-system probability of original class c after removing the first r items, r=0..n. No replacement retrieval or candidate re-scoring occurs. Store every full probability vector, original-class curve, removal order and removed fractions r/n. Shared original records remain immutable. Orphan source nodes and verifier evidence text disappear through reconstruction; the integration test verifies both.

- Top-1 drop: p_c(0)−p_c(1).
- Top-3 drop: p_c(0)−p_c(min(3,n)).
- Flip@3: 1[argmax p(min(3,n)) != c].
- Normalized deletion AUC: Σ_(r=0)^(n−1) [p_c(r)+p_c(r+1)]/(2n), the trapezoid integral over removed fraction [0,1]. This is length-normalized, not divided by p_c(0) and not converted to an area-over-curve. Smaller AUC indicates faster confidence reduction under this operational diagnostic.

Fewer than three candidates use all available evidence at Top-3 and disclose n. Empty evidence is `UNAVAILABLE_EMPTY_EVIDENCE`, not an artificial zero-drop observation. Preserve empty/failed counts and coverage. Missing/invalid trajectories cannot be marked completed. Primary curves are revalidated and summary metrics recomputed before table export.

Default random permutations=10. Each RNG seed derives from canonical seed, original sample ID and permutation index. Average their metrics **within the original instance**. Table 8 uses the Wilson score formula with z=1.96 for Flip@3 at each checkpoint, with N equal to the number of original nonempty-evidence claims. The random-order row applies that formula to the mean of within-claim flip fractions, as in the manuscript convention. This is a score-formula approximation for averaged outcomes, not an exact binomial interval. Exports disclose fractional effective successes and retain per-permutation Wilson intervals plus conditional instance bootstrap summaries for assessment. N is never multiplied by permutations or model seeds. The [NIST Wilson formula](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm) is implemented and independently tested by inversion of the score test.

Five-seed aggregation keeps those same original instance IDs paired and separates seed variability from instance uncertainty. Optional group resampling is available for paired classification comparisons; attribution instance intervals do not claim event-aware coverage if groups are unavailable.

The original predicted class can differ between model seeds and remains fixed within each seed's trajectory. Rankings can differ by trained seed; reference evidence availability must remain matched. Full-system deletion is an inference intervention, not independent retraining and not a causal or factual-correctness guarantee for attention weights.


## Statistical evaluation protocol

`statistics.classification_metrics` calls sklearn `classification_report` directly, with explicit labels 0..C−1 and zero_division=0, plus sklearn accuracy, fixed-class Macro-F1 and confusion_matrix. Absent task classes contribute zero rather than disappearing. Persist per-class precision/recall/F1/support and confusion/class counts. Predictions require unique exact manifest IDs, finite normalized task probabilities and matching smallest-index argmax labels.

For each five-seed experiment retain all seed values, arithmetic mean and sample SD (ddof=1). Missing, failed, duplicate, unvalidated or incompatible seeds block complete aggregates. Means never silently use four seeds. Paired seed effects are paired by the declared seed, with t_0.975,df=4=2.7764451051977987 mean CIs; five seeds give limited precision and the t assumption must be disclosed. Do not infer significance from non-overlapping SDs. Factorial conditional effects, marginal effects and interactions remain separate with full precision.

## Prediction-level pairing

Estimand: the average over the five fixed trained seed pairs of Macro-F1(A)−Macro-F1(B) on the same evaluation-instance population. One bootstrap draw of instance IDs is reused across both models and all five seeds; calculate task Macro-F1 separately for each seed/model, then average the five paired differences. Never flatten seeds into five copies of an independent test set. Default 2,000 percentile resamples, reproducible seed 13, 95% percentile interval.

If justified groups are supplied, draw groups with replacement and retain all their instances together. Each selected group appears with its original size, so the estimand remains instance-weighted under group resampling. Export number of original instances, distinct resampling units, seeds and replicates. These conditional instance/group intervals do not include fresh-training seed uncertainty; report seed SD/t interval separately. Few groups and only five seeds limit inference. Repeated annotations/permutations do not become new test instances.

For attribution, average random permutations within each original instance. Then average seed-specific metrics over the five matched models for that same instance before instance bootstrap. Export separate per-seed means/sample SD and conditional instance CI. Empty-evidence rows are unavailable for deletion metrics and coverage is explicit. Failed trajectories block a complete summary. No negative probability drop is clipped away.

The CLI `compare` validates primary result artifacts and requires aligned dataset, retrieval, protocol, task and budgets before paired analysis. Cross-benchmark and differently partitioned E protocols are not paired estimates. Language slices preserve unified-model test IDs; unaligned monolingual versus bilingual gains are not claimed.

Unrounded values persist in result/metric/aggregate JSON. Only final table export rounds display means and SDs. No test score chooses a seed, threshold, overlap rule, retrieval parameter, stopping rule or configuration.


## Blinded retrieval annotation guidelines

Prepare approximately 200 MR2-Bi test claims with configurable sample size and fixed seed 13. Sampling round-robins language × true-class strata; it estimates equal-stratum sample quality, not an unweighted population prevalence. Store selected IDs, actual size, private sampling labels and per-channel image eligibility. No test performance selects claims or thresholds.

Run BM25-only, BGE-M3-only, CLIP-only and canonical hybrid over the same physical training-only indexes. Channel-only search retains candidates actually returned by that channel; canonical hybrid remains .45/.55/.25 with the positive per-query normalization, missing-zero policy and K=24. CLIP uses existing decodable/local claim-image availability as recorded; claims with no returned image hits still count in the eligible denominator. Report image availability limits, not a CLIP score over text-only claims.

Annotators A and B receive separate blank sheets, the same shuffled opaque claim/evidence pair IDs, claim text/image references and evidence text/image references. Retrieval channel, rank, model decision and gold verdict are absent from public sheets. Keep private_key.json away from annotators. No script creates human judgments or fills blanks with model outputs.

Annotate independently:

1. `semantic_relevance`: whether the evidence addresses the claim's subject/proposition.
2. `verification_utility`: whether it supplies factual information that helps assess that proposition; topical resemblance alone is insufficient.
3. `stance`: supporting, refuting or insufficient. This field does not substitute for relevance or utility.
4. `near_duplicate`: whether it merely repeats/paraphrases the claim or another seen evidence item, with no new verification information. Note the related item ID when known.

Record a human annotator ID, `human_annotation=true`, uncertainty notes and all required fields. The agreement command computes exact agreement and nominal Cohen kappa independently for each field; constant-category kappa is undefined and stays null. It exports disagreements for a human adjudicator. Adjudicated rows remain human-labeled, preserve independent inputs and identify the adjudicator in provenance/notes. Do not describe model labels as human ground truth.

P@24 is relevant returned items divided by 24, averaged over eligible claims, so unfilled slots count as failures. Evidence coverage@24 is the fraction with at least one verification-useful item, not corpus recall. Utility/irrelevant/near-duplicate rates divide by actual returned annotated items and disclose that count. Annotation-dependent metrics stay pending until every expected pair is complete. Report per-channel contribution as overlap of hybrid top-24 items with channel-only top-24, not causal attribution. The annotation package records its K; a legacy key without that field is not reinterpreted silently. Downstream classification is a different analysis.


## Configuration and execution contract

The 27 registrations are defined once in `experiments/registry.py`. Five seeds
`13, 44, 123, 256, 2024` expand them in memory to 135 run intentions. Run registries
and seed-specific configurations are runtime artifacts, never source files.
The complete matrix retains 105 graph fits, 120 verifier fits and 15 BLOCKED
external prior-work workflows. Prior-work cost is nominal until official recipes
are recovered. No external result is estimated or fabricated.

Choose the benchmark with one YAML, then reuse it across all six commands.
`execution.experiments: all` selects the scientifically registered comparisons
for that benchmark. `full_model` selects its full EviGraph registration; an ID
list selects an explicit subset. An ID belonging to a different benchmark is
rejected. There is no benchmark priority field or separate implementation.

| Benchmark YAML | Registered experiments | Full EviGraph |
|---|---|---|
| `mr2_e.yaml` | F01, G01 (blocked) | F01 |
| `mr2_c.yaml` | F02, G02 (blocked) | F02 |
| `mr2_bi.yaml` | A01–A06, B01–B03, C01–C04, D01–D04, E01–E03, G03 (blocked) | A06 |
| `m4fc.yaml` | F03 | F03 |
| `mcfend.yaml` | F04 | F04 |

MR2-E and MR2-C have independent manifests, indexes, checkpoints and outputs.
MR2-Bi explicitly combines both source languages. Selecting a YAML does not
add a new, scientifically unregistered control/benchmark comparison.

Optional `execution.stage: pilot` selects the first configured official seed
(13 by default) for coverage of each selected model family, resource protocol
and modality pattern. Full execution uses `execution.seeds` (all five by default)
and reuses completed pilot stages. Pilot selection has no score
threshold and introduces no additional fit outside the registered matrix.

Training only runs registered model stages through result validation.
`Analyze` runs registered attribution/filter/integrity/retrieval jobs separately;
it never changes training or replaces retrieved evidence during deletion.
Event analyses remain blocked without independently justified event identities.
Human retrieval labels remain blank until independent annotations are supplied.
Overlap diagnostic defaults are explicitly uncalibrated; a publication claim
requires independent development provenance, not test-score selection.

Table generation reads validated predictions/checkpoints, requires every seed
for complete aggregates, and preserves missing/failed/blocked statuses. Data
tables are exported after preparation; result tables follow evaluation and
analysis. Statistics exports use unique content-based
snapshot directories, preserving earlier reports.

Windows, Linux and GPU servers share `python script/function.py configs/benchmarks/NAME.yaml`.
Hardware detection and optional YAML overrides never rewrite scientific budgets.
Device/precision settings and resolved configuration fingerprints are recorded
with execution artifacts; compatible numerical settings are required for exact
optimizer resume. Independent runtime cohorts cannot silently enter a single
complete five-seed aggregate. `execution.limit_per_split` creates `debug_subset`
artifacts that cannot certify full benchmark tables. Local fixtures remain
explicitly synthetic. Neither partial execution nor a different machine adds
an experiment to the registration.

## Manuscript tables

`configs/paper.yaml` identifies the supplied 18-page manuscript by SHA-256 and
maps its tables to validated primary artifacts. The active execution amendment
sets K=24; the supplied PDF still says K=12. The mapping does not supply scores.

| Table | Source and reporting contract |
|---|---|
| 1 | Actual bound split IDs, counts, classes, languages and comparison to the manuscript counts |
| 2 | F01, F02 and A06 per checkpoint/seed, plus English/Chinese slices of the same A06 bilingual predictions |
| 3 | G01–G03 prior-work references; protocol equivalence remains unverified without matched reproductions |
| 4 | Registered component/relation runs, graph-only predictions, graph-masked verifier inference and training-majority control |
| 5 | A01–A06 and B01–B03; Accuracy, Macro-F1 and NR/R/U F1 mean ± sample SD over all five official seeds |
| 6 | Fixed-checkpoint overlap filtering; original/removed/retained N, class/language counts, Macro-F1 and paired change |
| 7 | F03/F04 with explicit external-benchmark subset and evidence policy |
| 8 | A06 full-system deletion, unique-claim N, recorded orders/curves and Wilson Flip@3 intervals |
| A3 | Stream-verified corpus composition and training-owner validation, not counts copied from the manuscript |
| A4 | Configured overlap rules and empirical validation status, kept distinct |

Each export is a sealed content-addressed bundle containing CSV, JSON and LaTeX
tables, `paper_tables.json`, `paper_manifest.json`, and source hashes. Numeric
values retain full precision; only display columns are rounded. A missing or
invalid run has an explicit pending/blocked status and blank metrics. No
checkpoint or seed is selected by its test score. To collect available profiles,
set `evaluate.action: paper` in any benchmark YAML and run
`python script/evaluate.py configs/benchmarks/mr2_bi.yaml`.

The two historical Table 4 controls have recovered recipes but lack authenticated
predictions/checkpoint manifests in this source release. Both are **graph-only**,
K=24, seed 42. The visual-off recipe uses 1,024 semantic plus 16 metadata features
and disables claim images, visual evidence and visual edges. The structural/hash
recipe uses hashing with a total feature width of 96. Their configuration hashes
and remaining settings are recorded in `configs/paper.yaml`. They are not relabeled
as independently trained canonical full-system results. Their table rows remain
pending until the original artifacts can be authenticated; no extra fits are
added to the 27-configuration registry. Metadata-only inference is a separate
diagnostic and cannot fill the structural/hash trained-baseline row.

The graph-masked verifier control uses the selected A06 verifier checkpoint,
zeros the projected graph representation, suppresses graph summaries, and reports
pV alone. The majority baseline chooses its label from training frequencies,
breaking ties by the lowest task-class index. Both preserve every bound test ID.
