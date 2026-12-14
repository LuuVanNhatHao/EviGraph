# Supplementary data

| Artifact | Download | Contents |
|---|---|---|
| MR2-Bi data and retrieval outputs | [Google Drive ZIP](https://drive.google.com/file/d/1vGKsXD9igt6u1UadUfFUSjncD5Yic6Dt/view?usp=drive_link) | Processed split manifests, indexed-document stores, retrieval outputs, available overlap groups and rules, original artifact records, and per-file checksums in `export_manifest.json` |
| Document overlap report | [document_overlap_summary.json](document_overlap_summary.json) | Cross-partition canonical-URL and prepared-text SHA-256 overlap counts, claim-pair ratios, affected-sample counts, and exposure ratios |

## Protocol scope

The deposit contains the following MR2-Bi snapshots, both with retrieval K=24:

| Protocol | Train | Validation | Test |
|---|---:|---:|---:|
| `source_partitions` | 11,168 | 1,307 | 1,307 |
| `semantic_group_disjoint` | 11,176 | 1,324 | 1,282 |

These snapshots retain their original protocol identities. The repository's
currently configured `legacy_caption_grouped` main protocol is not included in
this deposit. The two exported protocols contain the same 13,782 sample IDs,
with different partition assignments; report them separately.

The deposited overlap rules use a 64-bit pHash Hamming-distance cutoff of 4,
semantic cosine threshold of 0.90, and cross-lingual cosine threshold of 0.92.
They do not include the event-candidate scan configured in the current YAML.
Operational overlap groups are not independently verified event identities.

The document report measures reuse of evidence associated with samples in the
prepared manifests. Content hashes cover the observed prepared text, which can
be a title, caption, or snippet. Its `PARTIAL` status and
`verified_fact_check_identity: false` are preserved. Document sharing is reported
separately from training-partition ownership and does not by itself establish
label leakage or its absence.

## Integrity

The JSON report is published byte-for-byte from the audited export. Its SHA-256 is:

```text
6f8ad73f6cc7286a4e737a9606c52fd43ab25cbfaf6d7ef76940538a730ec171
```

The archive's `export_manifest.json` records checksums and original fingerprints
for its source payloads. Index metadata includes the original index seal and
selected corpus/configuration files; omitted BM25/vector binaries are listed in
that manifest.

This deposit supplies data and retrieval artifacts. It does not contain the
trained checkpoints, model predictions, or seed-level statistical observations
needed to authenticate the manuscript's performance results.
