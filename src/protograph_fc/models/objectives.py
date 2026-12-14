"""Effective objective math, independent of training entry points."""

from __future__ import annotations


def weighted_cross_entropy(logits, labels, *, class_weights=None):
    import torch.nn.functional as F

    # Apply class weights before reducing the loss across the batch.
    return F.cross_entropy(logits, labels, weight=class_weights, reduction="none").mean()


def training_class_weights(labels, num_labels: int, *, device=None):
    import torch

    labels = torch.as_tensor(labels, dtype=torch.long)
    if labels.numel() == 0 or (labels < 0).any() or (labels >= num_labels).any():
        raise ValueError("Training labels must be nonempty and within the task class space")
    counts = torch.bincount(labels.cpu(), minlength=num_labels).float()
    present = counts > 0
    weights = torch.where(
        present, counts.sum() / (present.sum() * counts.clamp_min(1)), torch.zeros_like(counts)
    )
    return weights.to(device)


def claim_evidence_consistency(claim, evidence, *, has_evidence: bool):
    if not has_evidence:
        return claim.sum() * 0.0
    return (claim - evidence.detach()).square().mean()


def validate_canonical_objectives(training: dict, *, verifier: bool = False) -> None:
    prohibited = (
        ("supervised_contrastive_weight", "itc_loss_weight", "itm_loss_weight")
        if verifier
        else ("contrastive_loss_weight", "evidence_loss_weight")
    )
    if any(float(training.get(key, 0.0) or 0.0) != 0.0 for key in prohibited):
        raise ValueError(
            "Canonical retrieved-only objectives prohibit inactive/gold/contrastive auxiliary losses"
        )
    if training.get("verdict_loss", "cross_entropy") != "cross_entropy":
        raise ValueError("Canonical objective is weighted cross entropy")
    if training.get("class_weighting", "balanced") != "balanced" or any(
        float(v) != 1.0 for v in (training.get("class_weight_multipliers") or {}).values()
    ):
        raise ValueError(
            "Canonical class weighting is determined exclusively by training class frequencies"
        )
    if not verifier and float(training.get("relation_consistency_weight", 0.01)) != 0.01:
        raise ValueError(
            "Canonical consistency coefficient is 0.01; alternatives require a separate objective contract"
        )
