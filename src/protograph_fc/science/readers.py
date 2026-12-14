"""Observable MR2 document readers; shared atom construction preserves source semantics."""

from __future__ import annotations
import html
import re
import unicodedata
from pathlib import Path
from typing import Any
from functools import lru_cache
from protograph_fc.core import read_json, stable_hash
from protograph_fc.schemas import EvidenceAtom

_SPACE_RE = re.compile(r"\s+")


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        value = " ".join(normalize_text(v) for v in value if v is not None)
    text = str(value)
    text = unicodedata.normalize("NFKC", text)
    text = html.unescape(text)
    text = text.replace("\u00a0", " ")
    text = _SPACE_RE.sub(" ", text)
    return text.strip()


def join_non_empty(parts: list[Any], sep: str = " ") -> str:
    return normalize_text(sep.join(p for p in (normalize_text(x) for x in parts) if p))


def resolve_annotation_file(base_dir: Path, annotation_path: str | None) -> str | None:
    if not annotation_path:
        return None
    path = annotation_path.strip()
    if path.startswith("./"):
        path = path[2:]
    candidate = base_dir / Path(path).name
    if candidate.exists():
        return str(candidate)
    candidate = base_dir / path
    return str(candidate) if candidate.exists() else None


class EvidenceReader:
    def __init__(self, dataset_id: str, root: Path):
        self.dataset_id = dataset_id
        self.root = root.resolve()
        self.project_root = root.resolve()

    def relative_path(self, path: Path | str | None) -> str | None:
        if path is None:
            return None
        p = Path(path)
        if not p.is_absolute():
            p = self.root / p
        try:
            return p.resolve().relative_to(self.project_root.resolve()).as_posix()
        except ValueError:
            return str(p.resolve())

    def make_atom(
        self,
        *,
        sample_id: str | None,
        split: str | None,
        modality: str,
        source_type: str,
        text: Any = None,
        image_path: str | Path | None = None,
        url: str | None = None,
        source_name: str | None = None,
        source_id: str | None = None,
        rank: int | None = None,
        relation_label: str | None = None,
        entities: list[str] | None = None,
        bbox: list[float] | None = None,
        atom_type: str | None = None,
        image_url: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> EvidenceAtom:
        norm_text = normalize_text(text)
        rel_image = self.relative_path(image_path) if image_path else None
        atom_hash = stable_hash(
            {
                "dataset": self.dataset_id,
                "sample_id": sample_id,
                "split": split,
                "source_type": source_type,
                "text": norm_text,
                "image_path": rel_image,
                "url": url,
                "image_url": image_url,
                "rank": rank,
            }
        )
        return EvidenceAtom(
            atom_id=f"{self.dataset_id.lower()}_{atom_hash}",
            sample_id=sample_id,
            dataset=self.dataset_id,
            dataset_name=self.dataset_id,
            split=split,
            atom_type=atom_type,  # type: ignore[arg-type]
            modality=modality,  # type: ignore[arg-type]
            source_type=source_type,  # type: ignore[arg-type]
            source_id=source_id,
            text=norm_text or None,
            image_path=rel_image,
            image_url=image_url,
            has_local_image=bool(rel_image),
            url=url,
            source_name=source_name,
            rank=rank,
            relation_label=relation_label,
            entities=entities or [],
            bbox=bbox,
            metadata={**(metadata or {}), "source_id": source_id}
            if source_id
            else (metadata or {}),
        )


class MR2EvidenceReader(EvidenceReader):
    def _direct_atoms(self, sample_id: str, split: str, direct_dir: Path) -> list:
        annotation = direct_dir / "direct_annotation.json"
        if not annotation.is_file():
            return []
        data = read_json(annotation)
        atoms = []
        rank = 0
        groups = [
            ("images_with_captions", "direct_with_caption"),
            ("images_with_no_captions", "direct_without_caption"),
            ("images_with_caption_matched_tags", "direct_matched_caption_tag"),
        ]
        for key, subtype in groups:
            for item in data.get(key, []) or []:
                rank += 1
                caption = item.get("caption") if isinstance(item.get("caption"), dict) else {}
                caption_text = join_non_empty(list(caption.values())) if caption else ""
                text = join_non_empty(
                    [
                        item.get("page_title"),
                        item.get("snippet"),
                        caption_text,
                        item.get("domain"),
                    ],
                    sep=" | ",
                )
                local_image = resolve_annotation_file(direct_dir, item.get("image_path"))
                atoms.append(
                    self.make_atom(
                        sample_id=sample_id,
                        split=split,
                        modality="image" if local_image else "text",
                        source_type="direct",
                        text=text,
                        image_path=local_image,
                        image_url=item.get("img_link"),
                        url=item.get("page_link") or item.get("img_link"),
                        source_name=item.get("domain"),
                        source_id=item.get("page_link") or item.get("img_link"),
                        rank=rank,
                        metadata={
                            "subtype": subtype,
                            "image_url": item.get("img_link"),
                            "html_path": resolve_annotation_file(direct_dir, item.get("html_path")),
                            "raw_caption": item.get("caption"),
                        },
                    )
                )
        return atoms

    def _inverse_atoms(self, sample_id: str, split: str, inv_dir: Path) -> list:
        annotation = inv_dir / "inverse_annotation.json"
        if not annotation.is_file():
            return []
        data = read_json(annotation)
        atoms = []
        entity_text = join_non_empty(data.get("entities", []), sep=", ")
        if entity_text:
            atoms.append(
                self.make_atom(
                    sample_id=sample_id,
                    split=split,
                    modality="metadata",
                    source_type="inverse",
                    text=entity_text,
                    entities=[normalize_text(e) for e in data.get("entities", [])],
                    metadata={
                        "entity_scores": data.get("entities_scores", []),
                        "best_guess_lbl": data.get("best_guess_lbl", []),
                    },
                )
            )
        rank = 0
        for key in (
            "all_fully_matched_captions",
            "all_partially_matched_captions",
            "partially_matched_no_text",
            "fully_matched_no_text",
        ):
            for item in data.get(key, []) or []:
                rank += 1
                text = join_non_empty(
                    [
                        item.get("caption"),
                        item.get("title"),
                        item.get("snippet"),
                        item.get("page_link"),
                    ],
                    sep=" | ",
                )
                atoms.append(
                    self.make_atom(
                        sample_id=sample_id,
                        split=split,
                        modality="text",
                        source_type="inverse",
                        text=text or item.get("page_link") or item.get("image_link"),
                        url=item.get("page_link") or item.get("image_link"),
                        image_url=item.get("image_link"),
                        source_id=item.get("page_link") or item.get("image_link"),
                        rank=rank,
                        metadata={
                            "match_group": key,
                            "image_url": item.get("image_link"),
                            "html_path": resolve_annotation_file(inv_dir, item.get("html_path")),
                        },
                    )
                )
        return atoms


# Published M4FC source exclusions, supplemented with common fact-check outlets.
# URLs are policy/trace fields; none of these strings is a predictive feature.
_M4FC_FC_PATTERNS = (
    "fastcheck.cl",
    "pesacheck.org",
    "africacheck.org",
    "snopes.com",
    "newsmobile.in",
    "211check.org",
    "factcrescendo.com",
    "leadstories.com",
    "sochfactcheck.com",
    "newschecker.in",
    "altnews.in",
    "dubawa.org",
    "factcheck.afp.com",
    "factly.in",
    "misbar.com/factcheck",
    "larepublica.pe/verificador",
    "fatabyyano.net",
    "vishvasnews.com",
    "newsmeter.in",
    "boomlive.in",
    "politifact.com",
    "youturn.in",
    "lemonde.fr/les-decodeurs",
    "factuel.afp.com",
    "thequint.com",
    "logicalindian.com/fact-check",
    "timesofindia.com/times-fact-check",
    "indiatoday.in/fact-check",
    "smhoaxslayer.com",
    "facthunt.in",
    "aajtak.in/fact-check",
    "bhaskar.com/no-fake-news",
    "theprint.in/hoaxposed",
    "firstdraftnews.org",
    "correctiv.org",
    "chequeado.com",
    "maldita.es",
    "colombiacheck.com",
    "mythdetector.com",
    "bplive.com/fact-check",
    "logicallyfacts.com",
    "poligrafo.sapo.pt",
    "dfrac.org",
    "congocheck.net",
    "knack.be/factcheck",
    "mythdetector.ge",
    "dogrula.org",
    "verify-sy.com",
    "tjekdet.dk",
    "factcheckcenter.jp",
    "factchecker.gr",
    "factchecklab.org",
    "pigafirimbi.africauncensored.online",
    "estadao.com.br/estadao-verifica",
    "newscheck.it",
    "factindia.in",
    "indiatimes.com/times-fact-check",
    "aap.com.au/factcheck",
    "ptinews.com/factcheck",
    "fullfact.org",
    "truemedia.org",
    "factrakers.org",
    "stopfake.org",
    "digiteye.in",
    "indiacheck.in",
    "misbar.com/en/factcheck",
    "onlyfact.in",
    "aosfatos.org",
    "haqcheck.org",
    "observador.pt/factchecks",
    "facta.news",
    "check4spam.com",
    "boliviaverifica.bo",
    "factcheck.org",
    "fact-check",
    "fact_check",
    "factcheck/",
)


def _ris_blocked(url, organizations=()):
    from urllib.parse import urlsplit

    value = str(url or "").lower()
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username:
        return True
    return any(
        pattern and str(pattern).lower().removeprefix("www.") in value
        for pattern in (*_M4FC_FC_PATTERNS, *organizations)
    )


@lru_cache(maxsize=32768)
def _ris_cache_lock(cache, url):
    from threading import Lock

    return Lock()


def _ris_fetch(url, cache, options, *, image=False, offline=False):
    # Distinct pages can point at the same evidence image. Share one durable
    # transfer across prefetch workers, then validate/reuse its cached bytes.
    with _ris_cache_lock(str(Path(cache).resolve()), url):
        return _ris_fetch_snapshot(url, cache, options, image=image, offline=offline)


def _ris_fetch_snapshot(url, cache, options, *, image=False, offline=False):
    """Verified durable HTTP snapshots; completed URLs are never downloaded twice."""
    import json
    import hashlib
    import uuid
    import urllib.request
    from datetime import datetime, timezone
    from .artifacts import atomic_json, fingerprint, file_fingerprint
    from .protocol import ProtocolError

    limit = options["max_image_bytes" if image else "max_page_bytes"]
    target = Path(cache) / fingerprint({"url": url, "byte_limit": limit, "image": image})[:32]
    marker = target / "response.json"
    if marker.is_file():
        record = json.loads(marker.read_text(encoding="utf-8"))
        if record.get("url") != url:
            raise ProtocolError("RIS cache URL identity mismatch")
        if record.get("status") == "ok":
            body = target / (str(record.get("body_sha256", ""))[:32] + ".bin")
            if not body.is_file() or file_fingerprint(body) != record.get("body_sha256"):
                raise ProtocolError("RIS cached response checksum mismatch: " + url)
            return {**record, "body_path": str(body)}
        if record.get("status") == "rejected" or not options["retry_failed"]:
            return record
    if offline:
        return {"url": url, "status": "missing_offline_cache"}
    target.mkdir(parents=True, exist_ok=True)
    temporary = target / ("body.partial-" + uuid.uuid4().hex)
    record = {"url": url, "retrieved_at": datetime.now(timezone.utc).isoformat()}
    try:
        request = urllib.request.Request(
            url, headers={"User-Agent": "ProtoGraph-FC/0.5 research evidence collector"}
        )
        with urllib.request.urlopen(request, timeout=options["timeout_seconds"]) as response:
            final_url = response.geturl()
            if _ris_blocked(final_url):
                record.update(status="rejected", final_url=final_url, reason="blocked_redirect")
            else:
                size, digest = 0, hashlib.sha256()
                with temporary.open("xb") as handle:
                    while block := response.read(65536):
                        size += len(block)
                        if size > limit:
                            raise ValueError("Response exceeds configured byte limit")
                        handle.write(block)
                        digest.update(block)
                body = target / (digest.hexdigest()[:32] + ".bin")
                temporary.replace(body)
                record.update(
                    status="ok",
                    final_url=final_url,
                    body_sha256=digest.hexdigest(),
                    bytes=size,
                    content_type=response.headers.get("Content-Type", ""),
                )
    except Exception as exc:
        record.update(status="failed", error=type(exc).__name__ + ": " + str(exc))
    atomic_json(marker, record, replace=True)
    return {**record, **({"body_path": str(body)} if record["status"] == "ok" else {})}


def _ris_page(url, images, cache, options, *, offline):
    """Extract observed article text/date using the pinned published extractor."""
    import json
    import hashlib
    import importlib.metadata
    from trafilatura import bare_extraction
    from .artifacts import atomic_json, fingerprint
    from .protocol import ProtocolError

    response = _ris_fetch(url, Path(cache) / "pages", options, offline=offline)
    if response["status"] != "ok":
        return response
    version = importlib.metadata.version("trafilatura")
    if version != "2.0.0":
        raise ProtocolError(
            "RIS extraction requires trafilatura==2.0.0; run pip install -r requirements.txt"
        )
    stack = {
        name: importlib.metadata.version(name)
        for name in ("trafilatura", "htmldate", "courlan", "jusText", "lxml")
    }
    # Keep atomic-write staging paths below Windows' ordinary path limit.
    # Full extractor and HTML identities remain inside the sealed payload.
    parsed_key = fingerprint({"extractor_stack": stack, "html_sha256": response["body_sha256"]})
    parsed_path = Path(response["body_path"]).parent / ("p-" + parsed_key[:24] + ".json")
    seal = parsed_path.with_suffix(".seal.json")
    if parsed_path.is_file() and seal.is_file():
        expected = json.loads(seal.read_text(encoding="utf-8"))
        if hashlib.sha256(parsed_path.read_bytes()).hexdigest() != expected.get("sha256"):
            raise ProtocolError("RIS extracted content checksum mismatch")
        parsed = json.loads(parsed_path.read_text(encoding="utf-8"))
        if parsed.get("html_sha256") != response["body_sha256"]:
            raise ProtocolError("RIS extraction/cache source mismatch")
    else:
        try:
            result = (
                bare_extraction(
                    Path(response["body_path"]).read_bytes(),
                    url=response["final_url"],
                    include_images=True,
                    include_tables=False,
                    include_comments=False,
                    with_metadata=True,
                    date_extraction_params={
                        "original_date": True,
                        "extensive_search": True,
                        "max_date": response["retrieved_at"].split("T")[0],
                    },
                )
                or {}
            )
            if not isinstance(result, dict):
                result = result.as_dict()
        except Exception as exc:
            return {
                **response,
                "status": "extraction_failed",
                "reason": "article_extraction_failed",
                "error": type(exc).__name__ + ": " + str(exc),
            }
        parsed = {
            "html_sha256": response["body_sha256"],
            "title": str(result.get("title") or ""),
            "text": str(result.get("text") or ""),
            "published_at": result.get("date"),
            "extractor": "trafilatura==" + version,
            "extractor_stack": stack,
        }
        atomic_json(parsed_path, parsed, replace=True)
        atomic_json(
            seal, {"sha256": hashlib.sha256(parsed_path.read_bytes()).hexdigest()}, replace=True
        )
    # Parsed payloads also have a content checksum, checked on every resume.
    text_digest = hashlib.sha256(parsed["text"].encode("utf-8")).hexdigest()
    output = {
        **response,
        **parsed,
        "text_sha256": text_digest,
        "image_path": None,
        "image_url": None,
        "image_failures": [],
    }
    if not parsed["text"].strip() or not parsed["published_at"]:
        return {**output, "status": "rejected", "reason": "missing_text_or_publication_date"}
    if options["download_images"]:
        from PIL import Image

        for image_url in images:
            if _ris_blocked(image_url):
                output["image_failures"].append({"url": image_url, "status": "blocked_source"})
                continue
            image_response = _ris_fetch(
                image_url, Path(cache) / "images", options, image=True, offline=offline
            )
            if image_response["status"] == "ok":
                try:
                    with Image.open(image_response["body_path"]) as image_data:
                        image_data.verify()
                    output.update(
                        image_path=image_response["body_path"],
                        image_url=image_url,
                        image_sha256=image_response["body_sha256"],
                    )
                    break
                except (OSError, ValueError, SyntaxError) as exc:
                    image_response = {
                        **image_response,
                        "status": "invalid_image",
                        "error": str(exc),
                    }
            output["image_failures"].append(
                {key: image_response.get(key) for key in ("url", "status", "error")}
            )
    return output


def prepare_m4fc_ris(train, options, *, artifact_root, offline=False, progress=False, workers=0):
    """Publish a train-owner-only RIS corpus; held-out queries never enter this API."""
    import collections
    from concurrent.futures import ThreadPoolExecutor
    from urllib.parse import urlsplit
    from .datasets import _m4fc_metadata, sample_contract
    from .artifacts import (
        artifact_writer,
        atomic_json,
        fingerprint,
        file_fingerprint,
        validate_artifact,
        write_jsonl,
    )
    from .protocol import ProtocolError
    from .retrieval import _date
    from protograph_fc.core import progress_iter
    from protograph_fc.config import portable_path

    if any(sample.dataset != "M4FC" or sample.split != "train" for sample in train):
        raise ProtocolError("RIS corpus acquisition accepts training samples only")
    metadata_path, links = _m4fc_metadata(
        options, artifact_root=artifact_root, offline=offline, progress=progress
    )
    by_image = collections.defaultdict(list)
    for row in links:
        if (
            not isinstance(row, dict)
            or not all(key in row for key in ("image_path", "raw_url", "image_urls"))
            or not isinstance(row["image_urls"], list)
        ):
            raise ProtocolError(
                "Published RIS manifest requires image_path, raw_url and image_urls"
            )
        by_image[str(row["image_path"]).replace("\\", "/")].append(row)
    tasks, association, preliminary = {}, {}, []
    for sample in train:
        contract = sample_contract(sample)
        key = contract.get("ris_image_key")
        if not key:
            raise ProtocolError("Training sample has no authenticated original RIS image key")
        association[sample.sample_id] = {
            "cutoff": sample.claim_date,
            "organization": contract.get("fact_check_organization"),
            "article": contract.get("fact_check_document"),
        }
        for row in by_image.get(key, [])[: options["max_pages_per_image"]]:
            url = row["raw_url"]
            if _ris_blocked(url) or any(_ris_blocked(value) for value in row["image_urls"]):
                preliminary.append(
                    {"sample_id": sample.sample_id, "url": url, "status": "blocked_source"}
                )
                continue
            task = tasks.setdefault(url, {"owners": [], "images": []})
            if sample.sample_id not in task["owners"]:
                task["owners"].append(sample.sample_id)
            task["images"] = sorted(set(task["images"]) | set(row["image_urls"]))
    cache = Path(artifact_root) / "dataset_sources/M4FC/ris_cache"

    def fetch(url):
        return _ris_page(url, tasks[url]["images"], cache, options, offline=offline)

    def responses():
        if not workers:
            for url in tasks:
                yield url, fetch(url)
            return
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = collections.deque()
            for url in tasks:
                pending.append((url, pool.submit(fetch, url)))
                if len(pending) >= workers:
                    name, future = pending.popleft()
                    yield name, future.result()
            while pending:
                name, future = pending.popleft()
                yield name, future.result()

    documents, ledger = [], list(preliminary)
    covered, failures = set(), collections.Counter()
    for url, page in progress_iter(
        responses(),
        enabled=progress,
        total=len(tasks),
        desc="Collecting train-only M4FC RIS",
        unit="page",
    ):
        owners, rejected = [], {}
        for owner in tasks[url]["owners"]:
            context = association[owner]
            domain = urlsplit(context["article"] or "").hostname or ""
            forbidden = (context["organization"], domain)
            date, cutoff = _date(page.get("published_at")), _date(context["cutoff"])
            reason = (
                page.get("reason") or page["status"]
                if page["status"] != "ok"
                else "fact_check_source"
                if _ris_blocked(page["final_url"], forbidden)
                or any(_ris_blocked(image, forbidden) for image in tasks[url]["images"])
                else "missing_publication_date_or_cutoff"
                if date is None or cutoff is None
                else "not_before_fact_check_date"
                if date >= cutoff
                else None
            )
            if reason:
                rejected[owner] = reason
                failures[reason] += 1
            else:
                owners.append(owner)
        ledger.append(
            {
                "url": url,
                "status": page["status"],
                "accepted_owners": owners,
                "excluded_owners": rejected,
                "error": page.get("error"),
                "image_failures": page.get("image_failures", []),
            }
        )
        if not owners:
            continue
        snapshot = {
            key: page.get(key)
            for key in (
                "url",
                "final_url",
                "body_sha256",
                "retrieved_at",
                "extractor",
                "text_sha256",
                "image_sha256",
                "extractor_stack",
            )
        }
        snapshot["source_manifest_git_blob"] = options["metadata_git_blob"]
        documents.append(
            {
                "owners": sorted(owners),
                "url": page["final_url"],
                "text": join_non_empty([page.get("title"), page["text"]], sep="\n"),
                "image_path": portable_path(page["image_path"]) if page["image_path"] else None,
                "image_url": page["image_url"],
                "published_at": _date(page["published_at"]).isoformat(),
                "source_snapshot": snapshot,
            }
        )
        covered.update(owners)
    report = {
        "schema": "m4fc-train-only-RIS-v1",
        "evidence_scope": "training_queries_only",
        "status": "PARTIAL" if failures or len(covered) < len(train) else "ACQUIRED",
        "upstream_link_rows": len(links),
        "training_samples": len(train),
        "training_samples_with_published_links": sum(
            bool(by_image.get(sample_contract(s)["ris_image_key"])) for s in train
        ),
        "attempted_unique_pages": len(tasks),
        "retained_documents": len(documents),
        "retained_visual_documents": sum(bool(d["image_path"]) for d in documents),
        "training_samples_with_usable_RIS": len(covered),
        "excluded_owner_links": dict(failures),
        "blocked_owner_links": len(preliminary),
        "heldout_query_pages_fetched": 0,
        "unknown_publication_dates": "excluded",
        "extractor": "trafilatura==2.0.0",
        "baseline_query_specific_RIS_comparable": False,
        "source_manifest_git_blob": options["metadata_git_blob"],
        "source_manifest_sha256": file_fingerprint(metadata_path),
    }
    identity = fingerprint(
        {
            "options": {key: value for key, value in options.items() if key != "metadata_path"},
            "report": report,
            "documents": documents,
            "ledger": ledger,
        }
    )
    target = Path(artifact_root) / "dataset_sources/M4FC/ris_corpora" / identity[:24]
    if target.exists():
        validate_artifact(target, kind="m4fc_RIS_corpus", identity=identity, progress=progress)
    else:
        with artifact_writer(
            target, kind="m4fc_RIS_corpus", identity=identity, progress=progress
        ) as stage:
            atomic_json(stage / "ris_report.json", report)
            write_jsonl(stage / "ris_documents.jsonl", documents)
            write_jsonl(stage / "ris_ledger.jsonl", ledger)
    if not documents:
        raise ProtocolError(
            "RIS enabled but no usable training-owned evidence was acquired. Inspect "
            + portable_path(target / "ris_report.json")
        )
    for sample in train:
        sample.evidence = [
            a for a in sample.evidence if a.provenance.get("retrieval_method") != "published_RIS"
        ]
        for document in documents:
            if sample.sample_id not in document["owners"]:
                continue
            sample.evidence.append(
                EvidenceAtom(
                    atom_id="M4FC::RIS::" + fingerprint(document)[:32],
                    sample_id=sample.sample_id,
                    dataset="M4FC",
                    split="train",
                    modality="image" if document["image_path"] else "text",
                    source_type="retrieved",
                    text=document["text"],
                    image_path=document["image_path"],
                    image_url=document["image_url"],
                    url=document["url"],
                    source_id=document["url"],
                    published_at=document["published_at"],
                    metadata={"evidence_origin": "independent_external_document"},
                    provenance={
                        "origin": "independent_external_document",
                        "retrieval_method": "published_RIS",
                        "source_snapshot": document["source_snapshot"],
                    },
                )
            )
    return {
        **report,
        "identity": identity,
        "report_path": portable_path(target / "ris_report.json"),
    }, {
        str(metadata_path): file_fingerprint(metadata_path),
        str(target / "ris_documents.jsonl"): file_fingerprint(target / "ris_documents.jsonl"),
        str(target / "ris_report.json"): file_fingerprint(target / "ris_report.json"),
    }
