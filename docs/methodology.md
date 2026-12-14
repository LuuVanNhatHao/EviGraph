# Methodology

EviGraph combines a claim-specific evidence graph with a multimodal verifier.
Model settings are defined in `configs/architecture.yaml`; retrieval and training
settings are defined in `configs/common.yaml`.

## Evidence retrieval

The evidence corpus contains documents associated with the training partition
of the selected benchmark. Corpus construction excludes claim atoms, annotation
contexts, and gold-evidence metadata before deduplication and indexing. Every
document retains its source and training-owner associations. Internal IDs,
labels, split indicators, URL slugs, and file paths serve as provenance rather
than semantic input features.

| Component | Setting |
|---|---|
| Sparse retrieval | BM25; k1=1.5, b=0.75 |
| Text encoder | BAAI/bge-m3; 1,024 dimensions |
| Image encoder | openai/clip-vit-large-patch14 |
| Candidate pools | 500 sparse, 500 dense, 100 visual |
| Channel normalization | Positive-score min–max, independently per query/channel |
| Fusion weights | 0.45 sparse + 0.55 dense + 0.25 visual |
| Evidence budget | Up to 24 eligible records per claim |
| Ordering | Descending fused score, then content-derived corpus ID |

Equal positive channel scores normalize to one; missing and nonpositive channels
contribute zero. Channel weights are not renormalized, so fused scores can range
from 0 to 1.25. Self-owned documents are excluded from a query's results.
Encoder revisions and the corpus membership are recorded in the index contract.

Deduplication uses normalized text, document URL, image SHA-256, publication time,
and evidence origin. Duplicate records merge their training-owner associations.
External web origin and training ownership are separate provenance fields; M4FC
RIS records retain their associated training queries.

## Graph representation

For claim x, the graph contains claim/context nodes C_x, evidence nodes E_x, and
source/provenance nodes S_x. The source key typically identifies a document URL.
Time, entity, and region nodes depend on the available metadata.

| Direction | Relations | Weight |
|---|---|---|
| Claim → claim-image context | `claim_to_evidence`, `has_claim_image` | 0.5, 1.0 |
| Claim → retrieved evidence | `claim_to_evidence`, semantic relation, `retrieved_candidate` | Fused retrieval score |
| Claim-image context → evidence | `visual_similarity`, for visual hits | Fused retrieval score |
| Evidence → source | `evidence_to_source`, `source_from` | 1.0 |
| Evidence ↔ evidence | `same_source` | 1.0 |
| Evidence → time | `evidence_to_time` | 1.0 |
| Claim → evidence | `temporal_before`, `temporal_after`, when both dates are available | 1.0, 0.5 |

Parallel edges remain separate. The EviGraph builder uses the listed directions
without implicit reverse edges or self-loops. Residual updates retain the node's
self-state. Evidence and provenance reach prediction through separate pooled
readouts; evidence-to-claim reverse propagation is not required by this schema.
Claim-image context belongs to the claim pool and can send visual-similarity
messages to evidence. Image pixels are encoded separately in retrieval and the
verifier.

Each node has x_i = [e_i; m_i], where e_i is a 1,024-dimensional semantic vector
and m_i contains 16 structural/retrieval features. Thus x_i has width 1,040.
Publisher features use the hostname. Padding is excluded from message and
pooling masks and zeroed after each refinement layer.

## Relational reasoning

The encoder uses three layers, hidden width H=384, four attention heads of width
d=96, and dropout 0.25. Initial states are

```text
h_i^0 = Dropout(GELU(W_in LayerNorm(x_i) + b_in)) + t_type(i).
```

Within each layer, affine Q/K/V projections are shared across types and
relations. Relation embeddings u_r are shared across layers. For destination i,
source j, relation r, and head a, the compatibility function is

```text
q_i = W_Q h_i + b_Q; k_j = W_K h_j + b_K; v_j = W_V h_j + b_V
psi_r(i,j,a) = (q_i^a)^T (k_j^a + u_r^a) / sqrt(d)
alpha_ij^(r,a) = softmax over the incoming edge indices in N_r(i).
```

Softmax is computed independently for each destination, relation, and head;
parallel edges contribute separate terms. Within a fixed relation neighborhood,
the additive q_i^T u_r term is constant and cancels from the softmax. Relation
partitioning and the relation-enriched transmitted values remain active.

Retrieval importance multiplies messages after attention:

```text
m_i^a = sum_r sum_(j->i in N_r(i)) w_ij^r alpha_ij^(r,a) (v_j^a + u_r^a).
```

There is no additional normalization across relations or by total edge weight.
Static graph relations retain their declared weights. A zero-weight edge remains
in the normalization neighborhood; node deletion is a separate operation.

The gated residual update is

```text
t_i = W_O [m_i^1; ...; m_i^4] + b_O
g_i = sigmoid(W_g [h_i; t_i] + b_g)
a_i = LayerNorm(h_i + Dropout(g_i * t_i))
F(a_i) = W_2 Dropout(GELU(W_1 a_i + b_1)) + b_2
h_i^next = LayerNorm(a_i + Dropout(F(a_i))).
```

The feed-forward widths are H→2H→H. LayerNorm uses affine parameters and epsilon
1e-5. Dropout is disabled during evaluation.

## Claim-aware evidence and provenance readout

The claim representation z_C is the masked mean of the claim/context states.
For an evidence node e, additive attention is

```text
s_e = w_p^T tanh(W_p [h_e; z_C] + b_p) + b
beta_e = softmax_e(s_e)
z_E = sum_e beta_e h_e.
```

Source states use masked mean pooling to produce z_S. Empty pools return zero
vectors. The graph representation and classifier are

```text
z_G = [z_C; z_E; z_S; |z_C - z_E|]       # width 1,536
f_G: 1536 -> 384 -> 192 -> C
p_G = softmax(f_G(z_G)).
```

The classifier uses GELU, dropout 0.25, and affine layers with bias. C is three
for MR2 and two for M4FC/MCFEND. Exported evidence importance is beta from the
same evidence-node mask. Provenance reaches prediction through the source pool
and classifier, as well as the graph features supplied to the verifier.

## Multimodal verifier

Graph features concatenate the graph representation and graph logits:

```text
u_G = stopgrad([z_G; f_G(z_G)]).
```

The feature width is 1,539 for three classes and 1,538 for two classes.
XLM-RoBERTa encodes claim, evidence, publisher, and graph-summary text using the
first token's final hidden state. CLIP encodes available claim images, averaging
the decoded image embeddings within the configured cap.

Text, graph, and image branches project to F=512 with
LayerNorm→affine→GELU→Dropout(0.2). If m indicates an available image,

```text
T = P_T(text)
G = P_G(u_G)
I = m P_I(image_mean)
z_M = [T; G; I; |T - G|; m]              # width 2,049
f_V: 2049 -> 512 -> 256 -> C
p_V = softmax(f_V(z_M)).
```

Image masking follows projection. CLIP and the trained graph encoder remain
frozen in evaluation mode during verifier fitting; XLM-RoBERTa, active
projections, and the verifier classifier are trainable. Graph-free variants
remove the graph projection and set G and the discrepancy block to zero.

## Training objectives and prediction

Class weights are computed from training frequencies only:
a_c = N / (K_present n_c), with zero for an absent class. For B examples,

```text
L_CE = (1/B) sum_b a_(y_b) CE(logits_b, y_b)
L_G = L_CE + 0.01 (1/B) sum_b I_(|E_b|>0)
      mean_k[(z_C,b,k - stopgrad(z_E,b,k))^2]
L_V = L_CE.
```

The reduction is the example mean. The consistency term averages over hidden
coordinates and is zero for empty evidence. Evidence BCE, contrastive, ITC,
and ITM coefficients are zero in the registered training protocol.

Training is sequential: graph fitting, detached graph-feature extraction, then
verifier fitting. Graph features for training instances are in-sample with
respect to graph supervision; validation and test instances remain unseen by
graph fitting. Features record their exact parent checkpoint identity.

The full-system decision is

```text
p = 0.30 p_G + 0.70 p_V
y_hat = argmax(p).
```

Ties use the smallest class index. Graph-free models use p_V. Checkpoint
selection uses validation Macro-F1 with the same applicable prediction rule.
