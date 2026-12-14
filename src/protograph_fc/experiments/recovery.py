"""Checkpoint recovery, process locking, and atomic run publication."""

from __future__ import annotations

import contextlib
import errno
import json
import os
import signal
import threading
import time
import uuid
from pathlib import Path

from protograph_fc.science.artifacts import atomic_json, file_fingerprint, validate_artifact


class TrainingInterrupted(RuntimeError):
    pass


@contextlib.contextmanager
def process_lock(path):
    """OS-owned lock survives an on-disk stale file and releases after SIGKILL."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    if path.stat().st_size == 0:
        handle.write(b"0")
        handle.flush()
    handle.seek(0)
    try:
        if os.name == "nt":
            import msvcrt

            # Windows may release a terminated process's byte-range lock a
            # few milliseconds after its process handle is signalled. Bound
            # retries cover that handoff while rejecting a live owner quickly.
            for attempt in range(11):
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno != errno.EACCES or attempt == 10:
                        raise
                    time.sleep(0.02)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise RuntimeError("Another executor owns this experiment root") from exc
    try:
        yield
    finally:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()  # Keep the lock inode stable while another process may hold an advisory lock.


def atomic_checkpoint(path, payload):
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial-" + uuid.uuid4().hex)
    with temporary.open("wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    if os.name != "nt":
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def append_event(path, event):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"time_unix": time.time(), **event}, allow_nan=False) + "\n")
        handle.flush()


@contextlib.contextmanager
def stop_signals():
    request = {"requested": False, "signal": None}
    previous = {}

    def handler(number, frame):
        request.update(requested=True, signal=number)

    if threading.current_thread() is threading.main_thread():
        for name in ("SIGINT", "SIGTERM", "SIGHUP"):
            number = getattr(signal, name, None)
            if number is not None:
                previous[number] = signal.signal(number, handler)
    try:
        yield request
    finally:
        for number, old in previous.items():
            signal.signal(number, old)


@contextlib.contextmanager
def resumable_artifact(target, *, kind, identity, dependencies=None):
    """Open the deterministic staging directory under the executor process lock.

    Resume requires matching ownership and experiment identity. Published
    targets remain immutable.
    """
    target = Path(target)
    if target.exists():
        raise ValueError("Completed target must be validated and reused before entering writer")
    work = target.with_name(target.name + ".resume-work")
    work.mkdir(parents=True, exist_ok=True)
    contract = {"kind": kind, "identity": identity, "dependencies": dependencies or {}}
    marker = work / "_resume_contract.json"
    if marker.exists():
        if json.loads(marker.read_text(encoding="utf-8")) != contract:
            raise ValueError("Unpublished work belongs to incompatible inputs/configuration")
    else:
        atomic_json(marker, contract)
    yield work
    files = {
        p.relative_to(work).as_posix(): file_fingerprint(p)
        for p in sorted(work.rglob("*"))
        if p.is_file() and p.name != "_artifact.json"
    }
    atomic_json(
        work / "_artifact.json",
        {
            "schema": "evigraph-artifact-v1",
            "category": "canonical",
            "kind": kind,
            "identity": identity,
            "complete": True,
            "dependencies": dependencies or {},
            "files": files,
        },
        replace=True,
    )
    work.rename(target)
    validate_artifact(target, kind=kind, identity=identity)


def publish_json_once(path, value):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError(
                "Refusing to replace a different completed JSON artifact: " + str(path)
            )
        return
    atomic_json(path, value)


def publish_jsonl_once(path, rows):
    path = Path(path)
    content = "".join(
        json.dumps(r, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n" for r in rows
    )
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError("Existing prediction artifact differs; refusing overwrite")
        return
    temporary = path.with_name(path.name + ".partial-" + uuid.uuid4().hex)
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    os.link(temporary, path)
    temporary.unlink()


def fit_resumable(
    model,
    train,
    val,
    *,
    loss_fn,
    predict_fn,
    epochs,
    batch_size,
    accumulation,
    patience,
    lr,
    weight_decay,
    gradient_clip,
    seed,
    checkpoint_fn,
    amp=False,
    recovery_dir=None,
    recovery_identity=None,
    checkpoint_steps=25,
    checkpoint_seconds=300,
    stop_requested=None,
    progress=False,
):
    """Train with durable checkpoints at optimizer-group boundaries.

    A graceful signal completes its current optimizer group, persists and stops.
    A hard kill replays only work newer than the last durable checkpoint.
    """
    import random
    import numpy as np
    import torch
    from protograph_fc.science.artifacts import fingerprint
    from protograph_fc.runtime import current_runtime
    from tqdm.auto import tqdm

    runtime = current_runtime()
    show_progress = progress
    precision = runtime.precision if amp is True else ("fp32" if not amp else str(amp))
    if precision not in {"fp32", "bf16", "fp16"}:
        raise ValueError("Unknown mixed-precision policy")
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    cuda_execution = runtime.device_type == "cuda"

    if not train or not val or checkpoint_steps < 1 or checkpoint_seconds <= 0:
        raise ValueError("Nonempty train/validation and positive checkpoint cadence required")
    if recovery_dir is not None and not recovery_identity:
        raise ValueError("Recovery requires exact configuration/data/checkpoint identity")
    directory = Path(recovery_dir) if recovery_dir is not None else None
    contract = fingerprint(
        {
            "identity": recovery_identity,
            "epochs": epochs,
            "batch_size": batch_size,
            "accumulation": accumulation,
            "patience": patience,
            "lr": lr,
            "weight_decay": weight_decay,
            "gradient_clip": gradient_clip,
            "seed": seed,
            "precision": precision,
            "device_type": runtime.device_type,
            "deterministic": runtime.deterministic,
            "allow_tf32": runtime.allow_tf32,
            "n_train": len(train),
            "n_val": len(val),
            "torch": torch.__version__.split("+")[0],
            "cuda": torch.version.cuda if cuda_execution else None,
            "numpy": np.__version__,
            "software": runtime.identity()["software"],
        }
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay
    )
    if cuda_execution:
        torch.cuda.reset_peak_memory_stats(runtime.device)
    progress = {
        "epoch": 0,
        "cursor": 0,
        "step": 0,
        "best": -float("inf"),
        "stale": 0,
        "history": [],
        "loss_sum": 0.0,
        "loss_count": 0,
        "elapsed": 0.0,
        "finished": False,
        "skipped_optimizer_steps": 0,
        "cuda_peak_allocated_bytes": None,
        "cuda_peak_reserved_bytes": None,
    }
    started, last_saved = time.monotonic(), time.monotonic()

    def event(name, **values):
        if directory:
            append_event(
                directory / "events.jsonl", {"event": name, "contract": contract, **values}
            )

    if directory and (directory / "last.pt").exists():
        saved = torch.load(directory / "last.pt", map_location="cpu", weights_only=False)
        if saved.get("contract") != contract or saved.get("schema_version") != "evigraph-resume-v1":
            raise ValueError(
                "Resume checkpoint conflicts with configuration/data/optimizer/software identity"
            )
        model.load_state_dict(saved["model_state"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state"])
        scaler.load_state_dict(saved.get("scaler_state", {}))
        progress = saved["progress"]
        random.setstate(saved["rng"]["python"])
        np.random.set_state(saved["rng"]["numpy"])
        torch.set_rng_state(saved["rng"]["torch"])
        if cuda_execution and saved["rng"]["cuda"]:
            torch.cuda.set_rng_state_all(saved["rng"]["cuda"])
        event("resumed", epoch=progress["epoch"], cursor=progress["cursor"], step=progress["step"])
    elapsed_before = progress["elapsed"]

    def persist():
        nonlocal last_saved
        progress["elapsed"] = elapsed_before + time.monotonic() - started
        if cuda_execution:
            progress["cuda_peak_allocated_bytes"] = max(
                progress.get("cuda_peak_allocated_bytes") or 0,
                torch.cuda.max_memory_allocated(runtime.device),
            )
            progress["cuda_peak_reserved_bytes"] = max(
                progress.get("cuda_peak_reserved_bytes") or 0,
                torch.cuda.max_memory_reserved(runtime.device),
            )
        if directory:
            atomic_checkpoint(
                directory / "last.pt",
                {
                    "schema_version": "evigraph-resume-v1",
                    "contract": contract,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scaler_state": scaler.state_dict(),
                    "progress": progress,
                    "rng": {
                        "python": random.getstate(),
                        "numpy": np.random.get_state(),
                        "torch": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state_all() if cuda_execution else [],
                    },
                },
            )
        last_saved = time.monotonic()

    if directory and not (directory / "last.pt").exists():
        persist()
    with stop_signals() as signal_state:
        while progress["epoch"] < epochs and not progress["finished"]:
            model.train()
            order = list(range(len(train)))
            random.Random(seed + progress["epoch"]).shuffle(order)
            effective = batch_size * accumulation
            for start in tqdm(
                range(progress["cursor"], len(order), effective),
                desc=f"Epoch {progress['epoch'] + 1}/{epochs}",
                unit="step",
                disable=not show_progress,
            ):
                group = order[start : start + effective]
                optimizer.zero_grad(set_to_none=True)
                for offset in range(0, len(group), batch_size):
                    indices = group[offset : offset + batch_size]
                    with runtime.autocast(precision):
                        loss = loss_fn([train[i] for i in indices])
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite objective")
                    scaler.scale(loss * len(indices) / len(group)).backward()
                    progress["loss_sum"] += float(loss.detach())
                    progress["loss_count"] += 1
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                if not torch.isfinite(norm) and precision != "fp16":
                    raise FloatingPointError("Nonfinite gradient")
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < previous_scale:
                    progress["skipped_optimizer_steps"] += 1
                progress["cursor"], progress["step"] = start + len(group), progress["step"] + 1
                event(
                    "optimizer_step",
                    epoch=progress["epoch"],
                    cursor=progress["cursor"],
                    step=progress["step"],
                )
                stop = signal_state["requested"] or (
                    stop_requested is not None and stop_requested(progress["step"])
                )
                if (
                    stop
                    or progress["step"] % checkpoint_steps == 0
                    or time.monotonic() - last_saved >= checkpoint_seconds
                    or progress["cursor"] == len(order)
                ):
                    persist()
                if stop:
                    event("interrupted", step=progress["step"], signal=signal_state["signal"])
                    raise TrainingInterrupted(
                        "Durable optimizer checkpoint saved; rerun the same YAML with execution.resume: true"
                    )
            model.eval()
            with torch.no_grad():
                metrics = predict_fn(val)
            score = metrics["macro_f1"]
            if metrics.get("classification_report_text"):
                tqdm.write(metrics["classification_report_text"])
            if not np.isfinite(score):
                raise ValueError("Nonfinite validation score")
            progress["history"].append(
                {
                    "epoch": progress["epoch"] + 1,
                    "train_loss": progress["loss_sum"] / progress["loss_count"],
                    "validation": metrics,
                }
            )
            if score > progress["best"]:
                progress["best"], progress["stale"] = score, 0
                checkpoint_fn(progress["epoch"] + 1, score)
            else:
                progress["stale"] += 1
            progress.update(epoch=progress["epoch"] + 1, cursor=0, loss_sum=0.0, loss_count=0)
            progress["finished"] = progress["stale"] >= patience or progress["epoch"] >= epochs
            persist()
            event("validation", epoch=progress["epoch"], macro_f1=score)
            if signal_state["requested"]:
                raise TrainingInterrupted(
                    "Validation boundary checkpoint saved; rerun the same YAML with execution.resume: true"
                )
    return {
        "epochs": progress["history"],
        "selection": "validation_macro_f1",
        "train_seconds": progress["elapsed"],
        "optimizer_steps": progress["step"] - progress["skipped_optimizer_steps"],
        "optimizer_groups": progress["step"],
        "skipped_optimizer_steps": progress["skipped_optimizer_steps"],
        "precision": precision,
        "runtime": runtime.record(),
        "resume_contract": contract,
        "finished": progress["finished"],
        "cuda_peak_allocated_bytes": progress.get("cuda_peak_allocated_bytes"),
        "cuda_peak_reserved_bytes": progress.get("cuda_peak_reserved_bytes"),
    }
