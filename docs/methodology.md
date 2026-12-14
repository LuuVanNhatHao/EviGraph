# Scientific methodology

The implementation is in `src/protograph_fc`. Shared scientific settings are defined in `configs/common.yaml` and `configs/architecture.yaml`; `phase04_freeze.json` records the validated source identity.


## Benchmark and split contracts

`python script/prepare.py BENCHMARK.yaml` owns source preparation. Every immutable bundle
contains train/val/test JSONL, a bound protocol and `manifest_report.json` with
retained/excluded counts, source correspondence, languages and image coverage.
Smoke fixtures cannot enter full benchmark training.

| Regime | Task | Classes and fixed mapping |
|---|---|---|
| MR2-E | English rumor verification | 0 supported, 1 refuted, 2 not enough evidence |
| MR2-C | Chinese rumor verification | 0 supported, 1 refuted, 2 not enough evidence |
| MR2-Bi | Explicit English + Chinese source union | Same three classes |
| M4FC | Verdict prediction; English imbalanced training | 0 supported/true, 1 refuted/false |
| MCFEND | Binary misinformation verification | 0 fact/supported, 1 rumor/refuted |

MR2 uses the legacy caption-grouped
recipe: NFKC/HTML/whitespace caption normalization followed by lowercasing,
label-stratified group allocation, split seed 42 and 80/10/10 ratios. English
and Chinese allocation runs independently with the original RNG/order/rounding;
MR2-Bi unions their corresponding partitions. The main resource is explicitly
`legacy_caption_grouped`, distinct from raw source partitions and from group E's
semantic-group-disjoint analysis. Caption identity is not verified event identity.
The exact algorithm matches the pinned old implementation; absent historical
manifests prevent certification of original run-ID equivalence or old scores.

Internal identifiers are `<source_dataset>::<source_split>::<original_id>`.
Contracts retain original IDs, processed keys, source/export partitions and
correspondence basis. `dev` aliases `val`. Original MR2 `source_index_map.json`
is consumed when supplied. `dataset.correspondence` accepts independently
established release correspondence with `source_dataset`, `processed_split`,
`processed_id`, `source_split`, `original_sample_id` and `upstream_release`.
Duplicate/incomplete maps fail; supplying a file does not certify its authority.
For restored MR2 splits, these identifiers retain input origin even when the
assigned split changes. Training-index membership uses the assigned sample and
atom split, checked against the bound training IDs; it does not infer membership
from an original split string embedded in an identifier. The source-file reviewer
audit continues to inspect original partitions without regrouping them.

M4FC temporal validation uses fact-check publication time `fc_pub_date`; dates
must parse and partition ranges must be nondecreasing. Its input must be actual
verdict examples with task flags, not a manipulated-image export. Balanced or
multilingual evaluation settings remain distinct from English imbalanced training.
Image catalogues join explicit original source indices and are fingerprinted.
The common profile leaves RIS disabled; the M4FC benchmark YAML
enables a separately fingerprinted train-only published RIS
corpus. It retains English imbalanced training and uses the official English
balanced claim-selection rule for evaluation. Only authenticated train image
keys select published RIS URLs. Observed scraped article text, dates and
verified evidence images carry original training-query owners and immutable
source snapshots; gold annotations or URLs alone are not text. Validation/test
queries never supply documents to this corpus. See the [acquisition contract](server.md#english-balanced-evaluation-and-train-only-ris).
The 394 missing eligible images still restrict this release to the 4,561-image
subset. It does not reproduce the original per-query RIS evidence-access regime;
prior-work comparisons require rerunning on this same protocol.

MR2 imports observable direct/inverse retrieval documents, then removes annotation
metadata and URL suffixes from predictive text. MCFEND imports observable
content/title/context lines from `all_text`. M4FC verdict/true-caption/gold context
is not evidence. Original IDs, labels, splits, full URL slugs and file paths are
tracing fields, never predictive semantic features. Official-source correspondence,
context availability and temporal coverage require real source verification.
Group-disjoint components are independently rebuilt, not inferred from caption
folders or claimed as authenticated events.

## Retrieval contract

`science/retrieval.py` implements the physical corpus, indexes and a single `CanonicalRetriever.search_sample`. Batch retrieval and the online inference adapter call this same method and receive the same evidence schema.

Before deduplication, BM25 statistics, text/image encoding, vector indexing or candidate generation, corpus construction selects **train records from exactly one benchmark/regime**. Claim atoms, mismatched atom partitions, annotation contexts and gold-evidence flags are excluded. Only allowlisted fields enter the document store. Origin labels describe content acquisition independently of ownership. M4FC external RIS documents retain training owners. Every owner must belong to the bound training manifest. Post-retrieval membership and self-owner checks remain additional safeguards.

Production input must match the training-manifest fingerprint. Adding arbitrary held-out records cannot change the physical corpus, index identity, encoder inputs or retrieval result. No validation/test distribution contributes to corpus statistics or score normalization. The regression exercises both membership and returned results, not merely a late filter.

| Setting | Canonical value |
| --- | --- |
| Sparse encoder | BM25, k1=1.5, b=0.75; lexical tokens are ASCII words and individual CJK characters |
| Dense encoder | BAAI/bge-m3, 1024 dimensions, immutable revision required |
| Visual encoder | openai/clip-vit-large-patch14, immutable revision required |
| Candidate budgets | Sparse 500; dense 500; visual 100 |
| Hybrid weights | Sparse 0.45; dense 0.55; visual 0.25 |
| Channel normalization | Finite positive scores only; per-query/channel min–max; equal positive scores become 1 |
| Missing/nonpositive channel | Zero contribution; no weight renormalization |
| Final evidence count | K=24, or fewer eligible documents |
| Tie resolution | Fused score descending, then content-derived corpus ID ascending |
| Vector backend | FAISS or exact PyTorch/NumPy search; synthetic encoders are restricted to scoped tests |

K=24 is the active author-requested protocol amendment. The supplied manuscript
PDF still specifies K=12 in the method, figure and implementation appendix.
Those references require the same amendment. All entrypoints read the tracked
YAML budget; no GPU-dependent evidence count is selected. Changing K preserves
model tensor dimensions but changes graph inputs and retrieval lineage. Reuse
of historical K=24 checkpoints still requires matching split IDs, features,
model definitions, and saved training/evaluation recipes.

Weights need not sum to one; the fused score can reach 1.25 and is not a probability. Candidate expansion fills an eligible per-channel pool and resolves ties at its boundary before deterministic truncation. It does not normalize against a held-out collection. Duplicate documents merge all owners and original atom IDs in sorted provenance; their public corpus/atom ID derives from content. Input order cannot decide duplicate ownership or ranking.

Temporal policy excludes a document after the query cutoff when both dates are available; timezone-aware dates are normalized to UTC. Unknown dates are retained and flagged `unknown_date_retained` for the existing MR2/MCFEND protocols. M4FC RIS acquisition is stricter: an observed publication date must be strictly before the training owner's fact-check date, and undated pages are excluded. Subsequent retrieval retains the existing query cutoff filter. This is a declared availability policy, not a claim that all evidence existed before the real-world claim or that current HTML matches historical page bytes. Full missing-date and temporal-violation reports are required on the server. M4FC's available cutoff is fact-check publication time.

Hits contain corpus/atom ID, owner IDs, benchmark, train partition, text, image references, source domain/URL, publication time, origin, rank, raw channel scores, normalized scores, fused score, channel membership and temporal status. IDs, URLs and paths are management fields; feature construction uses semantic text, actual image pixels where applicable, and publisher domain. Missing local images skip the visual channel. Empty indexes and empty evidence lists produce valid finite graph inputs.

The canonical offline/online parity regression compares complete returned records, including retained IDs, order, scores, source fields and channels. It exercises the real inference retrieval adapter with injected lightweight encoders. Parity with real pretrained BGE/CLIP models and complete GPU predictions remains empirically unverified.

Canonical indexes reject historical directories, incomplete payloads, mutated contracts, wrong feature/graph versions, encoder revisions and changed implementation. Loading without an explicit encoder configuration uses the saved index configuration and vector width.


## Architecture definition

This specification describes `evigraph-architecture-v2`. Local numerical checks establish implementation properties, not benchmark performance, robustness guarantees or causal explanations. The versioned definition is `configs/architecture.yaml`; source hashes and the architecture fingerprint are recorded in `phase04_freeze.json`.

## Notation and directed evidence representation

**E01.** For claim instance x, define G_x=(V_x,A_x,τ,ρ,ω). V_x indexes nodes; A_x indexes directed edges, with distinct edge identities for parallel edges; τ maps nodes to node types; ρ maps edges to relation names. ω contains observable edge attributes, including a nonnegative scalar importance w and its retrieval/static origin. An edge a:j→i sends a message from j to i. A_x is a directed multigraph edge-index set, not a deduplicated set of endpoint pairs.

Partition nodes into claim/context C_x, individually retained evidence E_x, source/provenance S_x, and optional auxiliary sinks. Canonical C_x contains the claim and available claim-image context nodes. The builder does not create claim-sentence nodes; the mask recognizes them for compatible explicitly supplied graphs. E_x contains one node per retained evidence atom. S_x groups evidence by the available provenance key, usually a document URL; this is not necessarily a unique-publisher set. No source-to-evidence or source-to-claim reverse edges are added. Exact activation conditions and preserved parallel edges are in the definitions below.

The canonical builder uses the following directed connections. Each listed
relation is a separate edge, including parallel edges with identical endpoints.

| Direction | Relation(s) | Activation and importance |
|---|---|---|
| Claim -> claim-image context | `claim_to_evidence`, `has_claim_image` | Available enabled claim image; static weights 0.5 and 1.0 |
| Claim -> retrieved evidence | `claim_to_evidence`, semantic relation, `retrieved_candidate` | Retained candidate; fused retrieval importance for each edge |
| Claim-image context -> evidence | `visual_similarity` | Hit mode contains `visual`; fused retrieval importance |
| Evidence -> source | `evidence_to_source`, `source_from` | Observable source key and enabled source pathway; static weight 1.0 |
| Evidence <-> evidence | `same_source` in both directions | Distinct evidence nodes share a source key; static weight 1.0 |
| Evidence -> time | `evidence_to_time` | Available publication time; static weight 1.0 |
| Claim -> evidence | `temporal_before` or `temporal_after` | Both timestamps parse; weights 1.0 or 0.5, respectively |

Canonical returned hits normally use `semantic_neutral`: the relation-name
helper can inspect explicit source/relation tags, but canonical retrieval does
not provide gold support/refutation annotations. Entity/region branches require
their corresponding supplied metadata; reserved relation IDs alone do not make
these branches active.

The EviGraph builder adds no implicit self-loops or reverse edges. Bidirectional
`same_source` connections are explicitly constructed. Self-state information
passes through the residual updates in E07. Evidence does not update the claim
node through an absent reverse edge: evidence and provenance reach prediction
through their separate pooled readout blocks in E09-E11. Claim-image context
nodes receive claim messages and can send visual-similarity messages to evidence.
They belong to the claim-context pool, rather than a separate final image-node
readout. The verifier receives actual image embeddings separately.

**E02.** Each valid node has x_i=[e_i;m_i]∈R^1040, with BGE-M3 semantic vector e_i∈R^1024 and structural/retrieval metadata m_i∈R^16. The semantic feature boundary permits only observable inputs: semantic text and publisher hostname are eligible; internal IDs, URL slugs, paths, filenames, split indicators and annotation targets are not semantic inputs. Image-context graph nodes do not directly encode CLIP pixels. Their roles include image availability and visual-retrieval connections; CLIP pixels enter retrieval and the verifier. The metadata diagnostic sets all 1024 semantic slots to zero and is separately identified.

Let v_i be the valid-node mask. Padding is removed before projection by replacing its features with zero and its type index with a safe index. Incident edges and all pooling masks intersect v. Padded hidden states are zeroed after refinement.

## C2: retrieval-conditioned relational processing

**E03.** Initialization is

    h_i^0 = Dropδ(GELU(W_in LN_1040(x_i) + b_in)) + t_(τ(i)),

followed by valid-node masking. H=384, δ=0.25, and there are L=3 layers with A=4 heads of width d=96. Layer normalization uses PyTorch's default ε=10^-5 and affine scale/bias. The node-type embedding is added after the input projection stack. Q/K/V projections are shared across node types and relations within a layer, but differ across layers. Relation embeddings are shared across layers.

**E04.** With affine projections q_i=W_Qh_i+b_Q, k_j=W_Kh_j+b_K, v_j=W_Vh_j+b_V, split each into A heads and define

    ψ_r(i,j,a) = (q_i^a)^T (k_j^a + u_r^a) / sqrt(d).

Here i is the destination and j the source. V2 gives distinct relation names distinct embedding rows. Historical aliases that shared rows are not silently treated as independent mechanisms.

**E05.** For the valid incoming edge-index neighborhood N_r(i),

    α_ij^(r,a) = exp(ψ_r(i,j,a)) / Σ_(j'→i in N_r(i)) exp(ψ_r(i,j',a)).

Normalization is independently over each destination, relation bucket and head. Parallel edges remain separate terms. Empty neighborhoods contribute no messages. Stable softmax is used; half-precision compatibility scores are accumulated in float32. There is no attention-coefficient dropout. Consequently valid α sum to one in every nonempty normalization neighborhood.

Within a fixed normalization neighborhood, q_i^T u_r is constant inside N_r(i), so it cancels from softmax. The key-projection bias similarly contributes a common shift. Thus u_r does **not** change relative attention within that fixed neighborhood through the key term. It still changes transmitted values, and relation partitioning changes normalization domains. This is the EviGraph operator; the independent matched HGT control uses different projections and normalization domains.

**E06.** Aggregate each head with observable importance after softmax:

    m_i^a = Σ_r Σ_(j→i in N_r(i)) w_ij^r α_ij^(r,a) (v_j^a + u_r^a).

There is no normalization across relations and no division by total edge weight. In the full protocol, retrieval-derived w is the retained fused retrieval score. Each channel's positive scores are query-normalized to [0,1]; equal positive scores become one. With weights 0.45/0.55/0.25, fused w∈[0,1.25]. Missing/nonpositive channels contribute zero, without weight renormalization. Missing retrieval scores become zero. The layer accepts finite nonnegative weights and rejects negative/nonfinite values. Static relation weights retain their declared constants.

For a single incoming edge in one relation, α=1 and m= w(v+u). With fixed topology and semantic attention, changing w changes that message linearly whenever v+u≠0. This is a verified mechanism property, not evidence of improved classification. A zero-weight edge remains in its normalization neighborhood, and an evidence node still has its residual features and readout contribution. Zero weighting is not evidence deletion.

## Gated refinement, in actual operation order

**E07.** Concatenate heads, project, gate, then apply two residual-normalization blocks:

    t_i = W_O [m_i^1; ...; m_i^A] + b_O
    g_i = sigmoid(W_g [h_i; t_i] + b_g)
    a_i = LN_1(h_i + Dropδ(g_i ⊙ t_i))
    F(a_i) = W_2 Dropδ(GELU(W_1 a_i + b_1)) + b_2
    h_i^next = LN_2(a_i + Dropδ(F(a_i))).

W_1:H→2H, W_2:2H→H. All shown affine biases are present. Internal FFN dropout and outer residual dropout are separate calls. In evaluation all dropout is disabled. After each layer, padded nodes are zeroed. For an isolated valid node, the preprojection aggregate is zero but t_i may equal b_O, so the layer is not an identity map. Its residual path remains present; neither normalization nor residuals imply information preservation in the invertibility sense. These ordinary refinement operations are not separate research novelties.

## C3: actual claim-aware pooling and provenance readout

**E08.** Let mean_M(h)=Σ_i M_i h_i / max(Σ_i M_i,1). Then z_C=mean_(C_x∩valid)(h). Claim and claim-image context nodes contribute; claim sentences contribute only if explicitly present. An empty mask returns the zero H-vector.

**E09.** For valid evidence nodes in their tensor order,

    s_e = w_p^T tanh(W_p [h_e; z_C] + b_p) + b
    β_e = softmax_(e in E_x∩valid)(s_e)
    z_E = Σ_e β_e h_e.

The concatenation order is **evidence, then claim**. W_p:2H→H; b_p∈R^H; w_p∈R^H; scalar b is implemented. This is additive nonlinear attention, not bilinear attention. The final common scalar bias cancels from softmax. Nondegenerate parameters can make β depend on z_C; such dependence is not guaranteed for every learned parameter setting. Empty evidence bypasses softmax and returns β∈R^0 and z_E=0. With claim-aware pooling disabled, β is uniform over valid evidence and z_E is its masked mean.

The encoder exports these actual normalized β values with evidence identifiers from the same evidence-node mask. IDs are tracing fields, never predictive features. `node_importance_scores` places β only at evidence nodes. The separate historical evidence scorer is frozen and inactive under the retrieved-only canonical objective; its scores are not used for ranking or attribution. Pooling weights express this aggregation, not causal faithfulness or guaranteed deletion sensitivity.

**E10.** z_S=mean_(S_x∩valid)(h), with zero when no source exists. There is no learned source-credibility weight or reliability target. Provenance is preserved through evidence→source messages, source pooling, graph readout and the graph classifier. It also reaches the verifier through the frozen graph features. It does not propagate backward into evidence or claim states through nonexistent reverse edges.

**E11.** Preserve

    z_G = [z_C; z_E; z_S; |z_C-z_E|] ∈ R^(4H) = R^1536.

The source-readout switch replaces only z_S with zero; it preserves this width and the classifier. Removing source nodes/edges is a separate intervention. Same-source relations and publisher text may still carry provenance when source readout is disabled.

**E12.** The graph classifier is an affine/GELU/dropout MLP:

    f_G(z_G) = L_3 Dropδ(GELU(L_2 Dropδ(GELU(L_1 z_G)))),

with widths 1536→384→192→C and a bias at every linear layer. C=3 for MR2 and C=2 for the external binary verdict tasks. p_G=softmax_C(f_G(z_G)). A single-linear-layer description would be inaccurate.

## Graph-conditioned multimodal verification

**E13.** u_G=stopgrad([z_G; f_G(z_G)]) has width 1536+C: 1539 for MR2 and 1538 for the binary tasks. These are graph **logits**, not probabilities. Sequential training freezes/evaluates the graph encoder; feature extraction uses no gradients and stores detached values. The verifier also detaches u_G at its projection boundary. Its lineage binds the exact graph checkpoint SHA-256, protocol, architecture, feature schema and class count. Padding/truncation of canonical graph vectors is prohibited.

**E14.** XLM-RoBERTa processes the existing claim/evidence/publisher/graph-summary text format. The text representation is its first token's final hidden state, not `pooler_output`. CLIP produces image embeddings; successfully decoded images are averaged per example within the configured cap. Let m∈{0,1} indicate at least one usable image. Define T=P_T(text), G=P_G(u_G), I=m P_I(image_mean), where each P is LN→affine→GELU→Drop0.2, projecting to F=512. Image masking occurs **after** projection, so projection biases cannot create a visual embedding when m=0. CLIP is frozen and kept in evaluation mode; XLM-R and the active projections/head train.

**E15.** z_M=[T;G;I;|T-G|;m]∈R^(4F+1)=R^2049. With graph conditioning disabled, G and the discrepancy block both become zero, the graph projection is absent, and no graph checkpoint/features are required. This is independently trained graph-free verification, not masking a graph-trained verifier. With claim images disabled, the vision encoder/projection are absent and image mask/representation are zero.

**E16.** f_V is an affine/GELU/dropout MLP 2049→512→256→C, with biases at all three linear layers. p_V=softmax_C(f_V(z_M)). The historical ITM head remains inactive/frozen in canonical training. No new encoder family, contrastive objective or auxiliary research branch is introduced.

## Objectives and the canonical decision

**E17–E18.** Canonical graph training uses example-mean class-weighted CE plus 0.01 times dimension-mean claim/evidence consistency, with the evidence target detached and the consistency term zero for empty evidence. Canonical verifier training uses the same example-mean weighted CE convention. Evidence BCE, supervised contrastive, ITC and ITM coefficients are zero. Exact class weights, effective gradients, reductions, activation conditions and sequential exposure are in the definitions below.

**E19.** Full-system prediction is p=0.30 p_G+0.70 p_V and y_hat=argmax_C p, breaking ties at the smallest class index. Probability inputs must have the correct class dimension and be finite, nonnegative and normalized. There is no canonical confidence-margin override or binary threshold. The policy is explicitly versioned `evigraph-probability-argmax-v2`; historical margin-override behavior is removed from the active execution tree. Graph-free variants use λ_G=0, λ_V=1. No coefficient was selected using test performance.

Local CPU float64 reference calculations and float32 graph/verifier checks verify the implemented operations, gradients, directed information flow, permutation consistency and boundaries. Real pretrained encoders, CUDA/AMP, complete benchmarks and mechanism efficacy remain **SERVER_REQUIRED**.


## Effective training objectives

Canonical objective version: `evigraph-objectives-v2`. This describes the actual reductions, not merely configured coefficient names. Local verification uses isolated tiny synthetic fixtures; no benchmark experiment runs locally.

## Training-only class weights and verdict losses

Let n_c count class c in the training partition, N=Σ_c n_c, K the number of classes present in that partition. Define

    a_c = N / (K n_c) if n_c>0, otherwise 0.

Counts are computed from training graphs/examples only. Task output width remains C=2 or C=3 from the benchmark contract; absent classes do not shrink the classifier. Canonical class multipliers are one. An absent training class has weight zero and must be disclosed; full-source distribution validation remains required. Validation/test labels never determine these weights. Both graph and verifier now use the same frequency convention.

**E17, verdict part.** For B examples and logits l_b,

    L_CE = (1/B) Σ_b a_(y_b) [-l_(b,y_b) + log Σ_c exp(l_(b,c))].

This is `cross_entropy(..., reduction="none").mean()`, not division by the minibatch sum of class weights. Its logit gradient is a_(y_b)/B · (softmax(l_b)−onehot(y_b)). In particular, a singleton keeps its class multiplier. The old graph implementation computed a weighted mean independently for each singleton, dividing by that same sample's weight, so the weight canceled. That verified defect is corrected. The verifier's former sum-of-weights denominator is explicitly versioned to the same example-mean convention; minibatch gradient scaling therefore changes and needs fresh training, not reuse of an old checkpoint.

For the declared inverse-frequency weights, the training-population average weight is one. This gives a defined scale for the 0.01 regularizer without assuming every minibatch has the same class mixture. Graph microbatches process variable-size graphs independently and average their example losses; they do not construct cross-graph attention neighborhoods.

## Graph objective and activation conditions

The canonical graph objective is

    L_G = (1/B) Σ_b [a_(y_b) CE_b + 0.01 I_(|E_b|>0) (1/H) Σ_k (z_(C,b,k)−stopgrad(z_(E,b,k)))²].

H=384. The consistency term is mean squared error over hidden coordinates, not the unreduced squared Euclidean distance. Its direct claim-vector derivative is 2/H · (z_C−z_E). The detached evidence vector, its pooling computation and its claim-context dependence receive no gradient through this term. They still receive graph-verdict gradients. A valid claim node is always constructed by the canonical builder. Empty evidence makes this term exactly zero instead of treating the zero evidence vector as a semantic target.

| Component | Configured canonical coefficient | Effective activation and supervision |
| --- | --- | --- |
| Graph verdict CE | 1 | Benchmark verdict label; class-weighted example mean |
| Claim/evidence consistency | 0.01 | Valid evidence exists; no gold evidence annotation; dimension mean with detached evidence target |
| Evidence BCE | 0 | Inactive; no permitted positive evidence supervision in the retrieved-only contract |
| Graph supervised contrastive | 0 | Inactive; no new contrastive objective |

The historical evidence scorer remains in the state schema but is frozen in EviGraph v2. It is separate from the additive pooling scorer. Canonical output ranking uses β, never its independent scores. Evidence target annotations are not activated to manufacture a nonzero loss. Historical relation-aware/gold-supervision code is not a canonical objective specification. Inactive evidence diagnostics use a literal zero scalar, so masked NaN padding cannot contaminate diagnostics through `x.sum()*0`.

The consistency term is an existing objective, not a new scientific contribution. It couples claim readout to a detached evidence representation and does not estimate entailment or source credibility. Its usefulness requires later controlled experiments.

## Verifier objective and frozen boundaries

**E18.** L_V is the same class-weighted example-mean CE applied to verifier logits. Supervised contrastive, ITC and ITM coefficients are all zero in canonical run configurations. The historical ITM module is frozen and its outputs are not used by the verdict objective. Canonical validation rejects attempts to activate these auxiliary objectives or substitute focal loss without a separately versioned objective contract.

Trainable canonical verifier components are XLM-R and the active text/graph/vision projections and verdict MLP. CLIP is frozen and remains in evaluation mode, including after `model.train()`. The graph encoder is trained first and then frozen/evaluated. Graph feature extraction runs under `no_grad` and produces detached values; the verifier additionally detaches its graph input before projection. A verifier CE backward pass therefore updates the graph projection but not the graph features/checkpoint or frozen CLIP parameters. The claim-image-off variant contains no vision encoder/projection. The graph-free variant contains no graph projection and no graph checkpoint dependency.

## Sequential exposure and checkpoint identity

The retained protocol is ordinary sequential graph→verifier training. Graph features for graph-training examples are in-sample with respect to graph supervision. Validation/test examples are unseen by graph training. Feature records label these exposure categories. This can produce a stacking distribution shift, especially in graph logits; it is not, by itself, evidence of held-out data leakage.

No cross-fitting folds or additional fits were introduced. Phase 03 should investigate a gap using validation-only evidence. If a cross-fitted alternative is justified, register it separately and budget F extra graph fits per seed/regime for F folds, with its own source/checkpoint alignment. Do not quietly substitute it for the current sequential contract.

Verifier features must match the exact graph checkpoint SHA-256, architecture, protocol, feature configuration and task class count. A same-shaped graph checkpoint with different weights is incompatible. Canonical features are not silently padded/truncated. Frozen CLIP weights may be omitted from a verifier checkpoint only because they are restored from the pinned encoder revision; missing active projection/head weights are rejected.

## Validation selection and prediction semantics

Graph-stage validation evaluates p_G because the verifier does not yet exist. This is a component-selection stage, not a full-system prediction. Canonical verifier validation and generated system rows use the declared 0.30 p_G+0.70 p_V argmax rule, through the same fusion function used online. Component logits are retained separately, and system rows are marked `prediction_kind=canonical_system`; they must not later be mistaken for raw verifier predictions and fused a second time.

Model/threshold selection uses validation only. Canonical seeds remain 13, 44, 123, 256 and 2024. Verifier initialization now receives its declared seed, and plans pair each verifier with its own graph checkpoint. The registered workflows execute each seed, train independent ablations, and validate primary predictions before aggregation and finalization.

Legacy confidence-margin and binary-threshold implementations are removed from the active tree. Canonical inference has no override: confidence is the chosen class probability under the versioned convex mixture, with smallest-index argmax ties. Full performance, calibration and any alternative fusion setting require real validation/server evidence, never test tuning.
