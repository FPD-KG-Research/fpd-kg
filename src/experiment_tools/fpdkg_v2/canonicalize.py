from __future__ import annotations

from dataclasses import dataclass, replace

from .schema import Trajectory, stable_json_hash


@dataclass(frozen=True, slots=True)
class CanonicalizationAudit:
    input_count: int
    output_count: int
    duplicate_count: int
    duplicate_groups: int

    def to_dict(self) -> dict[str, int]:
        return {
            "input_count": self.input_count,
            "output_count": self.output_count,
            "duplicate_count": self.duplicate_count,
            "duplicate_groups": self.duplicate_groups,
        }


def _state_trace_signature(trajectory: Trajectory) -> tuple[tuple[str, str], ...]:
    return tuple(
        (step.state.visible_signature, step.selected_action_id)
        for step in trajectory.steps
    )


def canonicalize_trajectories(
    trajectories: list[Trajectory],
) -> tuple[list[Trajectory], CanonicalizationAudit]:
    # Eq. 1 removes identical executions, not all realizations of a scoring
    # unit. Eq. 2 subsequently divides each unit's mass across its realizations.
    groups: dict[tuple, list[Trajectory]] = {}
    for trajectory in trajectories:
        groups.setdefault((trajectory.qid, trajectory.execution_key), []).append(trajectory)

    canonical_counts: dict[str, int] = {}
    for rows in groups.values():
        canonical_counts[rows[0].canonical_id] = canonical_counts.get(rows[0].canonical_id, 0) + 1

    output: list[Trajectory] = []
    duplicate_groups = 0
    for rows in groups.values():
        rows = sorted(rows, key=lambda row: row.trajectory_id)
        if len(rows) > 1:
            duplicate_groups += 1
        # Silently picking one contradictory label/score would make the result
        # depend on input order rather than on the validated teacher cache.
        for field in ("question", "successful", "scoring_unit_id", "llm_score", "heuristic_score"):
            if len({getattr(row, field) for row in rows}) != 1:
                raise ValueError(f"Duplicate execution has inconsistent {field}")
        chosen = rows[0]
        trajectory_id = chosen.canonical_id
        if canonical_counts[trajectory_id] > 1:
            trajectory_id += "::" + stable_json_hash(chosen.execution_key)
        output.append(replace(chosen, trajectory_id=trajectory_id))

    output.sort(key=lambda row: (row.qid, row.trajectory_id))
    audit = CanonicalizationAudit(
        input_count=len(trajectories),
        output_count=len(output),
        duplicate_count=len(trajectories) - len(output),
        duplicate_groups=duplicate_groups,
    )
    return output, audit
