# Supplementary data

| Artifact | Download | Contents |
|---|---|---|
| MR2-Bi data and retrieval outputs | [Google Drive ZIP](https://drive.google.com/file/d/1vGKsXD9igt6u1UadUfFUSjncD5Yic6Dt/view?usp=drive_link) | Processed manifests, indexed-document stores, retrieval outputs, overlap groups/rules, and per-file checksums |
| MR2 dataset correspondence | [Google Drive ZIP](https://drive.google.com/file/d/1r34yZ8mrDeyU3172lgr3ngvOl3LEJ2SS/view?usp=drive_link) | Official-release correspondence and preprocessing audit documentation |
| Document overlap report | [document_overlap_summary.json](document_overlap_summary.json) | Canonical-URL and prepared-text SHA-256 overlap counts, claim-pair counts, and exposure ratios |

## Released snapshots

| Protocol | Train | Validation | Test | Retrieval K |
|---|---:|---:|---:|---:|
| `source_partitions` | 11,168 | 1,307 | 1,307 | 24 |
| `semantic_group_disjoint` | 11,176 | 1,324 | 1,282 | 24 |

The snapshots contain the same 13,782 sample IDs with different partition
assignments. They retain the protocols identified in `export_manifest.json`;
the caption-grouped execution profile is a separate protocol.

Overlap metadata in this deposit uses 64-bit pHash with Hamming distance ≤4,
BGE-M3 semantic cosine ≥0.90, and cross-lingual cosine ≥0.92. Operational groups
are connected components under those recorded signals.

The document report measures reuse of evidence associated with samples in the
prepared manifests. Content hashes cover observed text, including titles,
captions, and snippets. Training ownership is recorded separately from document
reuse. The report retains its original provenance and verification-status fields.

## Integrity

`export_manifest.json` contains the checksums and original fingerprints of the
archived payloads. Index metadata includes the corpus, retrieval configuration,
and original index record; omitted BM25/vector binaries are listed in the
manifest.

SHA-256 of `document_overlap_summary.json`:

```text
6f8ad73f6cc7286a4e737a9606c52fd43ab25cbfaf6d7ef76940538a730ec171
```

The files preserve the contents of the exported data snapshot. Dataset
attribution and original redistribution terms apply.
