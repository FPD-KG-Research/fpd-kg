from __future__ import annotations

import math
from collections import defaultdict
from enum import Enum

from .schema import Trajectory


class PosteriorVariant(str, Enum):
    HARD_TOP1_LLM = "hard_top1_llm"
    UNIFORM_SUCCESSFUL = "uniform_successful_trajectories"
    HEURISTIC = "heuristic_posterior"
    LLM_SOFT = "llm_soft_posterior"


def _softmax(values: list[float], temperature: float) -> list[float]:
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("Posterior scores must be nonempty and finite")
    peak = max(values)
    weights = [math.exp((value - peak) / temperature) for value in values]
    total = sum(weights)
    if total <= 0 or not math.isfinite(total):
        raise ValueError("Invalid Gibbs posterior normalization")
    return [weight / total for weight in weights]


def _require_scores(rows: list[Trajectory], field: str) -> list[float]:
    scores: list[float] = []
    for row in rows:
        value = getattr(row, field)
        if value is None:
            raise ValueError(
                f"Missing required {field} for trajectory {row.trajectory_id}; "
                "score-field fallback is forbidden"
            )
        scores.append(float(value))
    return scores


def build_trajectory_posteriors(
    trajectories: list[Trajectory],
    variant: PosteriorVariant | str,
    temperature: float = 0.7,
) -> dict[str, dict[str, float]]:
    variant = PosteriorVariant(variant)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Posterior temperature must be finite and positive")

    grouped: dict[str, list[Trajectory]] = defaultdict(list)
    for trajectory in trajectories:
        if trajectory.successful:
            grouped[trajectory.qid].append(trajectory)

    result: dict[str, dict[str, float]] = {}
    for qid, rows in sorted(grouped.items()):
        rows = sorted(rows, key=lambda row: row.trajectory_id)
        if len({row.trajectory_id for row in rows}) != len(rows):
            raise ValueError(f"Duplicate trajectory identifiers for {qid}")
        if len({row.execution_key for row in rows}) != len(rows):
            raise ValueError(f"Exact duplicate executions for {qid}; deduplicate before scoring")
        validated_unit_scores: dict[str, float] = {}
        if variant in {PosteriorVariant.LLM_SOFT, PosteriorVariant.HARD_TOP1_LLM}:
            # The teacher validates a canonical unit, not each realization.
            # One cached representative score therefore supervises every exact
            # realization of that unit; only completely unscored units vanish.
            for row in rows:
                if row.llm_score is None:
                    continue
                unit_id = row.scoring_unit_id
                score = float(row.llm_score)
                if unit_id in validated_unit_scores and validated_unit_scores[unit_id] != score:
                    raise ValueError(f"Inconsistent scores for canonical unit {unit_id}")
                validated_unit_scores[unit_id] = score
            rows = [row for row in rows if row.scoring_unit_id in validated_unit_scores]
            if not rows:
                continue
        if variant == PosteriorVariant.UNIFORM_SUCCESSFUL:
            probabilities = [1.0 / len(rows)] * len(rows)
        elif variant == PosteriorVariant.HARD_TOP1_LLM:
            scores = [validated_unit_scores[row.scoring_unit_id] for row in rows]
            best = max(
                range(len(rows)),
                key=lambda index: (scores[index], rows[index].trajectory_id),
            )
            probabilities = [1.0 if index == best else 0.0 for index in range(len(rows))]
        elif variant == PosteriorVariant.HEURISTIC:
            probabilities = _softmax(
                _require_scores(rows, "heuristic_score"), temperature
            )
        elif variant == PosteriorVariant.LLM_SOFT:
            units: dict[str, list[Trajectory]] = defaultdict(list)
            for row in rows:
                units[row.scoring_unit_id].append(row)
            unit_ids = sorted(units)
            unit_scores = [validated_unit_scores[unit_id] for unit_id in unit_ids]
            unit_mass = dict(zip(unit_ids, _softmax(unit_scores, temperature)))
            probabilities = [
                unit_mass[row.scoring_unit_id] / len(units[row.scoring_unit_id])
                for row in rows
            ]
        else:
            raise AssertionError(variant)

        mass = {row.trajectory_id: prob for row, prob in zip(rows, probabilities)}
        if abs(sum(mass.values()) - 1.0) > 1e-9:
            raise AssertionError(f"Trajectory posterior mass violation for {qid}")
        result[qid] = mass
    return result
