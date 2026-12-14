from __future__ import annotations

import copy
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from protograph_fc.experiments.recovery import (
    TrainingInterrupted,
    atomic_checkpoint,
    fit_resumable,
    process_lock,
    publish_json_once,
    publish_jsonl_once,
    resumable_artifact,
)
from protograph_fc.experiments.registry import build_registry
from protograph_fc.experiments.orchestration import (
    job_identity,
    state_path,
    validate_job_state,
    validate_registry,
)
from protograph_fc.science.artifacts import atomic_json, file_fingerprint, validate_artifact

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def registry():
    return build_registry()


def test_actual_a06_seed42_fixture_runs_through_checkpoints_resume_predictions_and_evaluation(
    tmp_path, monkeypatch, capsys
):
    import json
    import numpy as np
    from types import SimpleNamespace
    from PIL import Image
    import protograph_fc.workflows as workflow_module
    import protograph_fc.models.encoders as encoders
    import protograph_fc.science.retrieval as retrieval
    import protograph_fc.experiments.runtime as runtime
    from protograph_fc.config import load_config
    from protograph_fc.runtime import MODELS, use_runtime
    from protograph_fc.models.verifier import FusionEncoderVerifier, EncoderFusionCollator
    from protograph_fc.experiments.artifacts import validate_result

    config = load_config(ROOT / "configs/benchmarks/mr2_bi_e2e.yaml")
    config["paths"] = {key: str(tmp_path / key) for key in config["paths"]}
    config["runtime"].update(
        device="cpu", precision="fp32", progress=True, offline=True, num_threads=1
    )
    config["execution"]["limit_per_split"] = 6
    config["train"]["budget"].update(
        graph_epochs=2,
        verifier_epochs=2,
        graph_batch_size=2,
        verifier_batch_size=2,
        verifier_accumulation=2,
    )
    inputs = {}
    for language in ("MR2-E", "MR2-C"):
        source = tmp_path / language
        source.mkdir()
        Image.new("RGB", (2, 2), color="blue").save(source / "claim.png")
        evidence = source / "direct"
        evidence.mkdir()
        Image.new("RGB", (2, 2), color="red").save(evidence / "evidence.png")
        (evidence / "direct_annotation.json").write_text(
            json.dumps(
                {
                    "images_with_captions": [
                        {
                            "image_path": "evidence.png",
                            "page_title": "Evidence " + language,
                            "page_link": "https://publisher.example/" + language,
                        }
                    ]
                }
            )
        )
        for split in ("train", "val", "test"):
            (source / ("dataset_items_" + split + ".json")).write_text(
                json.dumps(
                    {
                        str(i): {
                            "caption": language + " " + split + str(i),
                            "label": i % 3,
                            "image_path": "claim.png",
                            "direct_path": "direct",
                        }
                        for i in range(30)
                    }
                )
            )
        inputs[language] = str(source)
    config["dataset"]["inputs"] = inputs
    original_atom = encoders.AtomEncoder

    class Atom:
        def __init__(self, **kwargs):
            self.encoder = original_atom(backend="hashing", dimension=1024)
            self.dimension = 1024
            self.text_encoder = self.encoder.text_encoder

        def encode_graph_nodes(self, nodes, **kwargs):
            return self.encoder.encode_graph_nodes(nodes, **kwargs)

    class Images:
        def __init__(self, **kwargs):
            pass

        def extract_batch(self, paths, **kwargs):
            return [{"vector": np.ones(768, dtype=np.float32).tolist()} for path in paths]

    class Text(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=8)
            self.embedding = nn.Embedding(12, 8)

        def forward(self, input_ids, attention_mask):
            return SimpleNamespace(last_hidden_state=self.embedding(input_ids))

    class Vision(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=6, projection_dim=6)
            self.projection = nn.Linear(12, 6)

        def forward(self, pixel_values):
            return SimpleNamespace(image_embeds=self.projection(pixel_values.flatten(1)))

    def tokenizer(texts, **kwargs):
        ids = torch.tensor([[ord(char) % 12 for char in (text + "xxxx")[:4]] for text in texts])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def processor(images, **kwargs):
        return {
            "pixel_values": torch.stack(
                [
                    torch.from_numpy(np.asarray(image.resize((2, 2))).copy())
                    .permute(2, 0, 1)
                    .float()
                    / 255
                    for image in images
                ]
            )
        }

    def components(run, protocol, device=None):
        return FusionEncoderVerifier(
            graph_feature_dim=1539,
            fusion_hidden_dim=512,
            num_labels=3,
            mechanisms=run["mechanisms"],
            text_encoder=Text(),
            vision_encoder=Vision(),
        ), EncoderFusionCollator(
            tokenizer, processor, max_length=512, graph_feature_dim=1539, strict_graph_features=True
        )

    monkeypatch.setattr(encoders, "AtomEncoder", Atom)
    monkeypatch.setattr(encoders, "ImageFeatureExtractor", Images)
    monkeypatch.setattr(
        retrieval, "build_text_encoder", lambda values: encoders.HashingTextEncoder(1024)
    )
    monkeypatch.setattr(
        workflow_module,
        "initialize_models",
        lambda config, **kwargs: {name: "a" * 40 for name in MODELS},
    )
    monkeypatch.setattr(runtime, "verifier_components", components)
    original_fit = runtime.fit
    calls = []
    interrupted = {"pending": True}

    def fit(*args, **kwargs):
        assert kwargs["seed"] == 42
        calls.append(kwargs["recovery_dir"].name)
        if interrupted["pending"]:
            interrupted["pending"] = False
            kwargs["stop_requested"] = lambda step: True
        return original_fit(*args, **kwargs)

    monkeypatch.setattr(runtime, "fit", fit)
    prepare = workflow_module.Prepare(config)
    with use_runtime(prepare.runtime):
        assert prepare.run()["status"] == "PREPARED_VALIDATED"
        train = workflow_module.Train(config)
        with pytest.raises(TrainingInterrupted):
            train.run()
        assert (train.root / "recovery/A06_seed42/graph/last.pt").is_file()
        assert all(job["status"] == "COMPLETED" for job in train.run()["jobs"])
        directory = train.root / "runs/A06_seed42"
        result = validate_result(directory, allow_subset=True, allow_diagnostic=True)
        assert result["category"] == "diagnostic_e2e" and result["publication_eligible"] is False
        assert result["seed"] == 42 and result["configuration"]["data_scope"] == "subset"
        with pytest.raises(ValueError, match="canonical tables"):
            validate_result(directory, allow_subset=True)
        assert all(
            (directory / name).is_file()
            for name in (
                "graph/best.pt",
                "verifier/best.pt",
                "features/train.pt",
                "features/val.pt",
                "features/test.pt",
                "metrics.json",
                "system_predictions.jsonl",
                "graph_predictions.jsonl",
                "verifier_predictions.jsonl",
            )
        )
        completed_calls = list(calls)
        assert all(job["status"] == "COMPLETED" for job in train.run()["jobs"])
        assert calls == completed_calls
        summary = workflow_module.Evaluate(config).run()
        assert summary["publication_eligible"] is False and summary["seed"] == 42
        assert len(summary["runs"]) == 1
        analysis_config = copy.deepcopy(config)
        analysis_config["analyze"]["kinds"] = ["retrieval_evaluation"]
        assert all(
            job["status"] == "COMPLETED"
            for job in workflow_module.Analyze(analysis_config).run()["jobs"]
        )
        annotation_root = train.root / "analyses/retrieval_annotation"
        annotation = json.loads(
            (annotation_root / "pending_quality/analysis.json").read_text(encoding="utf-8")
        )
        assert (
            annotation["category"] == "diagnostic_e2e"
            and annotation["publication_eligible"] is False
        )
        primary = json.loads(
            (annotation_root / "pending_quality/primary.json").read_text(encoding="utf-8")
        )
        assert primary["annotations"] == []
    display = capsys.readouterr()
    assert "precision" in display.out and "macro avg" in display.out
    assert "epoch" in display.err.lower()


def model():
    return nn.Sequential(nn.Linear(3, 4), nn.Dropout(0.3), nn.Linear(4, 1))


def test_hardware_autodetection_selects_supported_precision_without_capacity_or_os_gates(
    monkeypatch,
):
    import contextlib
    from types import SimpleNamespace
    from protograph_fc.runtime import resolve_runtime

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "device", lambda index: contextlib.nullcontext())
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(
            name="simulated capability only", total_memory=6 * 1024**3, major=8, minor=6
        ),
    )
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert resolve_runtime().device == "cuda:0"
    selected = resolve_runtime({"device": "cuda:1"})
    assert selected.precision == "bf16" and selected.observations["visible_cuda_devices"] == 2
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert resolve_runtime({"device": "cuda:1"}).precision == "fp16"
    assert resolve_runtime({"device": "cuda:1", "precision": "fp32"}).precision == "fp32"
    with pytest.raises(ValueError, match="does not support bf16"):
        resolve_runtime({"device": "cuda:1", "precision": "bf16"})
    with pytest.raises(ValueError, match="unavailable"):
        resolve_runtime({"device": "cuda:2"})


def training(
    model,
    directory,
    *,
    stop=None,
    identity="synthetic-fixture",
    checkpoint_steps=1,
    validation_scores=None,
    amp=False,
):
    data = [(torch.full((1, 3), i / 10), torch.tensor([[i / 20]])) for i in range(6)]
    calls = []

    def loss_fn(rows):
        calls.extend(int(float(row[0][0, 0]) * 10 + 0.1) for row in rows)
        x, y = torch.cat([r[0] for r in rows]), torch.cat([r[1] for r in rows])
        return (model(x) - y).square().mean()

    def evaluate(rows):
        assert rows == ["validation"]
        return {"macro_f1": validation_scores.pop(0) if validation_scores else 0.5}

    history = fit_resumable(
        model,
        data,
        ["validation"],
        loss_fn=loss_fn,
        predict_fn=evaluate,
        epochs=2,
        batch_size=2,
        accumulation=1,
        patience=5,
        lr=0.001,
        weight_decay=0.0001,
        gradient_clip=1,
        seed=13,
        checkpoint_fn=lambda epoch, score: atomic_checkpoint(
            directory / "best.pt", {"epoch": epoch, "score": score, "weights": model.state_dict()}
        ),
        recovery_dir=directory,
        recovery_identity=identity,
        checkpoint_steps=checkpoint_steps,
        stop_requested=stop,
        amp=amp,
    )
    return history, calls


def test_dependency_change_invalidates_runtime_fingerprint_and_optimizer_resume(
    tmp_path, monkeypatch
):
    from protograph_fc import runtime

    policy = runtime.Runtime("cpu", "fp32", progress=False)
    with runtime.use_runtime(policy):
        _, _ = training(model(), tmp_path / "completed")
        before = policy.record()
        monkeypatch.setattr(
            runtime, "library_versions", lambda: {"transformers": "different-version"}
        )
        after = policy.record()
        assert before["runtime_fingerprint"] != after["runtime_fingerprint"]
        with pytest.raises(ValueError, match="conflicts"):
            training(model(), tmp_path / "completed")


def test_cpu_bf16_autocast_resumes_and_rejects_precision_change(tmp_path):
    from protograph_fc.runtime import Runtime, use_runtime

    torch.manual_seed(44)
    initial = copy.deepcopy(model().state_dict())
    baseline = model()
    baseline.load_state_dict(initial)
    partial = model()
    partial.load_state_dict(initial)
    with use_runtime(Runtime("cpu", "bf16", progress=False)):
        torch.manual_seed(13)
        training(baseline, tmp_path / "baseline", amp=True)
        torch.manual_seed(13)
        with pytest.raises(TrainingInterrupted):
            training(partial, tmp_path / "partial", stop=lambda step: step == 2, amp=True)
    with use_runtime(Runtime("cpu", "fp32", progress=False)):
        with pytest.raises(ValueError, match="conflicts"):
            training(model(), tmp_path / "partial", amp=True)
    with use_runtime(Runtime("cpu", "bf16", progress=False)):
        restored = model()
        _, calls = training(restored, tmp_path / "partial", amp=True)
    assert len(calls) == 8
    assert all(
        torch.equal(value, restored.state_dict()[key])
        for key, value in baseline.state_dict().items()
    )


def test_mid_epoch_optimizer_rng_and_early_stopping_state_resume_exactly_without_repeating_durable_steps(
    tmp_path,
):
    torch.manual_seed(44)
    initial = copy.deepcopy(model().state_dict())
    baseline = model()
    baseline.load_state_dict(initial)
    torch.manual_seed(13)
    expected, _ = training(baseline, tmp_path / "uninterrupted")
    partial = model()
    partial.load_state_dict(initial)
    torch.manual_seed(13)
    with pytest.raises(TrainingInterrupted):
        training(partial, tmp_path / "resume", stop=lambda step: step == 2)
    saved = torch.load(tmp_path / "resume/last.pt", weights_only=False)
    assert (
        saved["progress"]["step"] == 2
        and saved["progress"]["cursor"] == 4
        and saved["optimizer_state"]["state"]
    )
    restored = model()  # Deliberately consumes RNG; resume must restore it.
    result, calls = training(restored, tmp_path / "resume")
    assert len(calls) == 8 and result["optimizer_steps"] == expected["optimizer_steps"] == 6
    assert result["epochs"] == expected["epochs"]
    assert all(torch.equal(v, restored.state_dict()[k]) for k, v in baseline.state_dict().items())
    first = torch.load(tmp_path / "uninterrupted/last.pt", weights_only=False)
    last = torch.load(tmp_path / "resume/last.pt", weights_only=False)
    assert torch.equal(first["rng"]["torch"], last["rng"]["torch"])
    for key, values in first["optimizer_state"]["state"].items():
        assert all(
            torch.equal(v, last["optimizer_state"]["state"][key][name])
            for name, v in values.items()
        )
    assert (
        first["progress"]["best"] == last["progress"]["best"]
        and first["progress"]["stale"] == last["progress"]["stale"]
    )


def test_completed_fit_returns_without_any_more_optimizer_steps_and_rejects_changed_identity(
    tmp_path,
):
    instance = model()
    training(instance, tmp_path / "fit")
    _, calls = training(model(), tmp_path / "fit")
    assert calls == []
    with pytest.raises(ValueError, match="identity"):
        training(model(), tmp_path / "fit", identity="different-data")


def test_sigterm_handler_checkpoints_at_optimizer_boundary(tmp_path):
    instance = model()
    counter = {"n": 0}

    def stop(step):
        counter["n"] += 1
        if step == 1:
            signal.raise_signal(signal.SIGTERM)
        return step == 1

    with pytest.raises(TrainingInterrupted):
        training(instance, tmp_path / "signal", stop=stop)
    snapshot = torch.load(tmp_path / "signal/last.pt", weights_only=False)
    assert snapshot["progress"]["step"] == 1 and snapshot["progress"]["cursor"] == 2


def test_os_lock_releases_after_killed_owner_and_stale_disk_file_is_harmless(tmp_path):
    lock = tmp_path / "execution.lock"
    code = "import sys,time; from protograph_fc.experiments.recovery import process_lock;\nwith process_lock(sys.argv[1]):\n print('ready',flush=True);time.sleep(30)"
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONDONTWRITEBYTECODE="1")
    process = subprocess.Popen(
        [sys.executable, "-B", "-c", code, str(lock)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert process.stdout.readline().strip() == "ready"
        with pytest.raises(RuntimeError, match="executor"):
            with process_lock(lock):
                pass
        process.kill()
        process.wait(timeout=10)
        with process_lock(lock):
            assert lock.exists()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)


def test_unpublished_artifact_can_continue_but_published_artifact_and_other_identity_cannot_change(
    tmp_path,
):
    target = tmp_path / "graph"
    with pytest.raises(RuntimeError):
        with resumable_artifact(
            target, kind="graph_fit", identity="fixture", dependencies={"data": "a"}
        ) as work:
            (work / "complete.txt").write_text("preserved")
            raise RuntimeError("interrupted publication")
    with pytest.raises(ValueError, match="incompatible"):
        with resumable_artifact(target, kind="graph_fit", identity="different"):
            pass
    with resumable_artifact(
        target, kind="graph_fit", identity="fixture", dependencies={"data": "a"}
    ) as work:
        assert (work / "complete.txt").read_text() == "preserved"
    assert validate_artifact(target, kind="graph_fit")["identity"] == "fixture"
    with pytest.raises(ValueError, match="Completed"):
        with resumable_artifact(target, kind="graph_fit", identity="fixture"):
            pass


def test_prediction_and_metrics_publication_is_idempotent_without_overwriting_different_results(
    tmp_path,
):
    path = tmp_path / "predictions.jsonl"
    publish_jsonl_once(path, [{"sample_id": "fixture", "probability": 0.5}])
    digest = file_fingerprint(path)
    publish_jsonl_once(path, [{"sample_id": "fixture", "probability": 0.5}])
    assert file_fingerprint(path) == digest
    with pytest.raises(ValueError, match="differs"):
        publish_jsonl_once(path, [{"sample_id": "changed"}])
    publish_json_once(tmp_path / "metrics.json", {"fixture": True})
    publish_json_once(tmp_path / "metrics.json", {"fixture": True})
    with pytest.raises(ValueError, match="different"):
        publish_json_once(tmp_path / "metrics.json", {"fixture": False})


def test_all_27_configs_and_five_seeds_are_validated_and_substituted_seed_is_rejected(registry):
    validate_registry(registry)
    bad = copy.deepcopy(registry)
    bad["runs"][0]["seed"] = 42
    with pytest.raises(ValueError, match="seed"):
        validate_registry(bad)


def test_job_resume_identity_ignores_unrelated_catalog_expansion_but_rejects_changed_own_config(
    registry, tmp_path
):
    job = next(j for j in registry["jobs"] if j["id"] == "A06_seed13:graph")
    output = tmp_path / "payload"
    output.write_text("fixture")
    record = {
        "status": "COMPLETED",
        "job_id": job["id"],
        "job_fingerprint": job_identity(registry, job),
        "outputs": {str(output): file_fingerprint(output)},
        "artifacts": [],
    }
    atomic_json(state_path(tmp_path, job["id"]), record)
    extended = copy.deepcopy(registry)
    extended["resource_bindings"] = {"unrelated": {"dataset": "added"}}
    validate_job_state(tmp_path, job, extended)
    target = next(r for r in extended["runs"] if r["run_id"] == "A06_seed13")
    target["configuration_fingerprint"] = "changed"
    with pytest.raises(ValueError, match="exact"):
        validate_job_state(tmp_path, job, extended)


def test_git_excludes_datasets_weights_credentials_predictions_and_generated_artifacts(tmp_path):
    # Test tracking exclusions in an isolated Git checkout.
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True, capture_output=True)
    (tmp_path / ".gitignore").write_bytes((ROOT / ".gitignore").read_bytes())
    paths = [
        "data/mr2/train.json",
        "data_external/M4FC/x.jpg",
        "output/old_result.json",
        "artifacts/model.pt",
        "nested/model.safetensors",
        ".env.production",
        ".aws/credentials",
        "private.key",
        ".idea/workspace.xml",
        ".pytest_cache/state.json",
        "runs/result.json",
        "any/predictions.jsonl",
    ]
    process = subprocess.run(
        [
            "git",
            "-c",
            "safe.directory=" + tmp_path.as_posix(),
            "check-ignore",
            "--no-index",
            "-z",
            "--stdin",
        ],
        input=("\0".join(paths) + "\0").encode(),
        capture_output=True,
        cwd=tmp_path,
        check=True,
    )
    assert set(process.stdout.decode().strip("\0").split("\0")) == set(paths)
    process = subprocess.run(
        [
            "git",
            "-c",
            "safe.directory=" + tmp_path.as_posix(),
            "check-ignore",
            "--no-index",
            "src/protograph_fc/science/readers.py",
        ],
        cwd=tmp_path,
    )
    assert process.returncode == 1


def test_interrupted_job_retains_logs_and_resumes_in_same_root_without_reexecuting_completed_job(
    registry, tmp_path, monkeypatch
):
    from protograph_fc.experiments import orchestration as module

    job = registry["jobs"][0]
    attempts = []

    def dispatch(*args):
        attempts.append(len(attempts) + 1)
        print("fixture stage output")
        if len(attempts) == 1:
            raise TrainingInterrupted("fixture durable boundary")
        (tmp_path / "payload").write_text("complete fixture")
        return None

    monkeypatch.setattr(module, "_dispatch_job", dispatch)
    monkeypatch.setattr(
        module,
        "_job_outputs",
        lambda *args: ({str(tmp_path / "payload"): file_fingerprint(tmp_path / "payload")}, []),
    )
    with pytest.raises(TrainingInterrupted):
        module.execute_job(registry, {}, tmp_path, job["id"])
    original = state_path(tmp_path, job["id"]).read_text()
    with pytest.raises(ValueError, match="execution.resume"):
        module.execute_job(registry, {}, tmp_path, job["id"], resume=False)
    assert state_path(tmp_path, job["id"]).read_text() == original
    success = module.execute_job(registry, {}, tmp_path, job["id"], resume=True)
    assert success["status"] == "COMPLETED" and success["attempt"] == 2
    module.execute_job(registry, {}, tmp_path, job["id"], resume=True)
    assert attempts == [1, 2]
    assert len(list((tmp_path / "logs").rglob("*.log"))) == 2
    assert list((tmp_path / "job_state/history").rglob("attempt_1.json"))
    assert (
        "fixture durable boundary" in next((tmp_path / "logs").rglob("attempt_1.log")).read_text()
    )


def test_cpu_execution_needs_no_server_gate_or_authorization():
    from protograph_fc.runtime import resolve_runtime

    runtime = resolve_runtime({"device": "cpu"})
    assert runtime.device == "cpu" and runtime.precision == "fp32"
    assert runtime.record()["runtime_fingerprint"]


def test_unavailable_explicit_gpu_reports_actual_hardware_requirement(monkeypatch):
    from protograph_fc.runtime import resolve_runtime

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="unavailable"):
        resolve_runtime({"device": "cuda:0"})
