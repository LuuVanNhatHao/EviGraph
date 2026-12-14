from __future__ import annotations

import math


from typing import Any

from protograph_fc.core import probs_dict

from protograph_fc.schemas.labels import canonical_verdict, label_id_to_verdict

from protograph_fc.science.architecture import PREDICTION_POLICY


def _decision_payload(
    *,
    label_id: int,
    fused_probs: list[float],
    source_probs: dict[str, list[float]],
    source_weights: dict[str, float],
    enabled: bool,
    verifier_label_id: int,
    override: bool,
    override_blocked: bool,
    margin: float,
) -> dict[str, Any]:
    label_id = max(0, min(int(label_id), len(fused_probs) - 1))
    verdict = label_id_to_verdict(label_id)
    predicted_label = canonical_verdict(verdict)
    scores = probs_dict(fused_probs, num_labels=len(fused_probs))
    return {
        "enabled": enabled,
        "verdict": predicted_label,
        "predicted_label": predicted_label,
        "label_id": int(label_id),
        "confidence": float(fused_probs[label_id]),
        "scores": scores,
        "source_probs": {
            name: probs_dict(probs, num_labels=len(fused_probs))
            for name, probs in source_probs.items()
        },
        "source_weights": {name: float(weight) for name, weight in source_weights.items()},
        "verifier_label_id": int(verifier_label_id),
        "override": bool(override),
        "override_blocked": bool(override_blocked),
        "margin": float(margin),
    }


def _argmax(values: list[float]) -> int:
    return max(range(len(values)), key=lambda idx: values[idx]) if values else 0


def _margin(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    ordered = sorted(values, reverse=True)
    return float(ordered[0] - ordered[1])


def canonical_fuse_decision(
    *, verifier_probs, graph_probs, config, prototype_probs=None, verifier_parse_error=False
):
    classes = int(config["num_labels"])
    weights = config.get("weights", {})
    graph_weight, verifier_weight = (
        float(weights.get("graph", 0.0)),
        float(weights.get("verifier", 0.0)),
    )
    if (
        classes not in (2, 3)
        or not all(math.isfinite(v) and v >= 0.0 for v in (graph_weight, verifier_weight))
        or abs(graph_weight + verifier_weight - 1.0) > 1e-12
        or weights.get("prototype", 0.0) != 0.0
        or prototype_probs is not None
        or verifier_parse_error
        or config.get("positive_threshold") is not None
        or float(config.get("min_override_margin", 0.0)) != 0.0
        or not config.get("enabled", True)
    ):
        raise ValueError(
            "Canonical prediction requires a declared convex graph/verifier argmax policy without overrides"
        )

    def distribution(values):
        if values is None or len(values) != classes:
            raise ValueError("Prediction class dimension/source availability mismatch")
        row = [float(v) for v in values]
        if not all(math.isfinite(v) and v >= 0.0 for v in row) or abs(sum(row) - 1.0) > 1e-5:
            raise ValueError(
                "Canonical source probabilities must be finite normalized distributions"
            )
        return row

    verifier = distribution(verifier_probs)
    graph = distribution(graph_probs) if graph_weight > 0.0 else None
    fused = [
        verifier_weight * verifier[k] + (graph_weight * graph[k] if graph is not None else 0.0)
        for k in range(classes)
    ]
    label = _argmax(fused)
    source_probs = {"verifier": verifier, **({"graph": graph} if graph is not None else {})}
    result = _decision_payload(
        label_id=label,
        fused_probs=fused,
        source_probs=source_probs,
        source_weights={
            "verifier": verifier_weight,
            **({"graph": graph_weight} if graph is not None else {}),
        },
        enabled=True,
        verifier_label_id=_argmax(verifier),
        override=False,
        override_blocked=False,
        margin=_margin(fused),
    )
    result.update(
        policy_version=PREDICTION_POLICY,
        decision_rule="argmax_smallest_index_tie",
        disagrees_with_verifier=label != _argmax(verifier),
    )
    return result
