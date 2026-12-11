from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import torch


def _group_cross_entropies(
    logits: torch.Tensor,
    targets: torch.Tensor,
    group_sizes: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    if logits.ndim != 1 or targets.shape != logits.shape:
        raise ValueError("Logits and targets must be matching one-dimensional tensors")
    if any(not isinstance(size, int) or isinstance(size, bool) or size <= 0 for size in group_sizes):
        raise ValueError("Group sizes must be positive integers")
    if sum(group_sizes) != logits.numel():
        raise ValueError("Group sizes do not cover all logits")
    if not torch.isfinite(logits).all() or not torch.isfinite(targets).all() or (targets < 0).any():
        raise ValueError("Logits and nonnegative targets must be finite")
    # Compute probabilities/reductions in float32 under mixed precision.
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    targets = targets.to(device=logits.device, dtype=logits.dtype)
    if not group_sizes:
        return logits.new_empty((0,)), logits.new_empty((0,))
    losses: list[torch.Tensor] = []
    valid: list[torch.Tensor] = []
    start = 0
    for size in group_sizes:
        group_logits = logits[start : start + size]
        group_targets = targets[start : start + size]
        target_mass = group_targets.sum()
        if float(target_mass.detach().cpu()) > 0:
            target_dist = group_targets / target_mass
            losses.append(-(target_dist * torch.log_softmax(group_logits, dim=0)).sum())
            valid.append(torch.ones((), device=logits.device, dtype=logits.dtype))
        else:
            losses.append(logits.new_zeros(()))
            valid.append(torch.zeros((), device=logits.device, dtype=logits.dtype))
        start += size
    if start != len(logits):
        raise ValueError("Group sizes do not cover all logits")
    return torch.stack(losses), torch.stack(valid)


def weighted_group_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    group_sizes: list[int],
    group_weights: torch.Tensor,
    *,
    normalize_by: Literal["weight_sum", "valid_group_count"] = "weight_sum",
) -> torch.Tensor:
    if group_weights.ndim != 1 or len(group_weights) != len(group_sizes):
        raise ValueError("There must be exactly one weight per group")
    if not torch.isfinite(group_weights).all() or (group_weights < 0).any():
        raise ValueError("Group weights must be finite and nonnegative")
    losses, valid = _group_cross_entropies(logits, targets, group_sizes)
    weights = group_weights.to(device=logits.device, dtype=losses.dtype) * valid
    if normalize_by == "weight_sum":
        denominator = weights.sum()
    elif normalize_by == "valid_group_count":
        denominator = (valid * (weights > 0)).sum()
    else:
        raise ValueError(f"Unknown group-loss normalization: {normalize_by}")
    if float(denominator.detach().cpu()) <= 0:
        return logits.sum() * 0.0
    return (losses * weights).sum() / denominator


@dataclass(frozen=True, slots=True)
class StudentLosses:
    frontier: torch.Tensor
    candidate_posterior: torch.Tensor
    answer: torch.Tensor
    total: torch.Tensor


def complete_student_loss(
    *,
    frontier_logits: torch.Tensor | None,
    frontier_targets: torch.Tensor | None,
    frontier_group_sizes: list[int] | None,
    frontier_state_masses: torch.Tensor | None,
    candidate_logits: torch.Tensor | None,
    candidate_posterior_targets: torch.Tensor | None,
    candidate_answer_targets: torch.Tensor | None,
    candidate_group_sizes: list[int] | None,
    candidate_posterior_coverages: torch.Tensor | None,
    lambda_f: float,
    lambda_p: float,
    lambda_a: float,
) -> StudentLosses:
    """Eq. 6/7 losses.

    Frontier batches must contain complete questions with state masses summing
    to one *per question*. Then weight_sum is the number of supervised questions,
    not the number of states. Candidate groups each represent one question.
    """
    if any(not math.isfinite(weight) or weight < 0 for weight in (lambda_f, lambda_p, lambda_a)):
        raise ValueError("Loss coefficients must be finite and nonnegative")
    reference = frontier_logits if frontier_logits is not None else candidate_logits
    if reference is None:
        raise ValueError("At least one logit tensor is required")
    zero = reference.sum() * 0.0

    frontier = zero
    if frontier_logits is not None:
        if frontier_targets is None or frontier_group_sizes is None or frontier_state_masses is None:
            raise ValueError("Incomplete frontier loss inputs")
        frontier = weighted_group_cross_entropy(
            frontier_logits,
            frontier_targets,
            frontier_group_sizes,
            frontier_state_masses,
        )

    candidate_posterior = zero
    answer = zero
    if candidate_logits is not None:
        if (
            candidate_posterior_targets is None
            or candidate_answer_targets is None
            or candidate_group_sizes is None
            or candidate_posterior_coverages is None
        ):
            raise ValueError("Incomplete candidate loss inputs")
        if (candidate_posterior_coverages > 1.0 + 1e-6).any():
            raise ValueError("Candidate posterior coverage must lie in [0, 1]")
        candidate_posterior = weighted_group_cross_entropy(
            candidate_logits,
            candidate_posterior_targets,
            candidate_group_sizes,
            candidate_posterior_coverages,
            normalize_by="valid_group_count",
        )
        answer = weighted_group_cross_entropy(
            candidate_logits,
            candidate_answer_targets,
            candidate_group_sizes,
            torch.ones_like(candidate_posterior_coverages),
        )

    total = lambda_f * frontier + lambda_p * candidate_posterior + lambda_a * answer
    return StudentLosses(
        frontier=frontier,
        candidate_posterior=candidate_posterior,
        answer=answer,
        total=total,
    )
