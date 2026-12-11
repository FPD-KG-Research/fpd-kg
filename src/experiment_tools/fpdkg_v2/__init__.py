"""Faithful implementation components for the FPD-KG v2 protocol."""

from .canonicalize import CanonicalizationAudit, canonicalize_trajectories
from .posterior import PosteriorVariant, build_trajectory_posteriors
from .projector import ProjectionResult, project_trajectory_posteriors
from .schema import Action, Trajectory, TrajectoryStep, VisibleState

__all__ = [
    "Action",
    "CanonicalizationAudit",
    "PosteriorVariant",
    "ProjectionResult",
    "Trajectory",
    "TrajectoryStep",
    "VisibleState",
    "build_trajectory_posteriors",
    "canonicalize_trajectories",
    "project_trajectory_posteriors",
]
