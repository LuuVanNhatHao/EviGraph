from __future__ import annotations

import html
import re
import unicodedata
from urllib.parse import urlsplit

FEATURE_SCHEMA = "evigraph-predictive-v1"


def normalized_text(text: str | None) -> str:
    return " ".join(html.unescape(unicodedata.normalize("NFKC", text or "")).casefold().split())


def source_domain(value: str | None) -> str:
    """Publisher identity is legitimate provenance; URL slugs/IDs/local paths are not."""
    text = str(value or "").strip()
    if re.match(r"^https?://", text, re.I):
        return (urlsplit(text).hostname or "").lower().removeprefix("www.")
    if re.fullmatch(r"[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+", text):
        return text.lower().removeprefix("www.")
    return ""


def graph_node_text(node) -> str:
    if node.node_type in {"claim_image", "evidence_image", "image_region"}:
        # Retrieval and verifier image inputs use decoded pixels; filenames are provenance.
        return str(node.text or "").strip() or "visual content unavailable as text"
    if node.node_type == "source":
        return source_domain(node.metadata.get("source_domain") or node.text) or "unknown publisher"
    return str(node.text or "").strip()


def evidence_semantics(hit: dict) -> str:
    # Only allowlisted evidence text enters semantic encoding.
    return str(hit.get("text") or "").strip()
