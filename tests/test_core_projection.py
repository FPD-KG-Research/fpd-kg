"""Tiny synthetic invariants for paper Eqs. 1-5; no benchmark or LLM calls."""
from dataclasses import replace
import math
import pytest

from experiment_tools.fpdkg_v2.schema import Action, Trajectory, TrajectoryStep, VisibleState
from experiment_tools.fpdkg_v2.canonicalize import canonicalize_trajectories
from experiment_tools.fpdkg_v2.posterior import build_trajectory_posteriors
from experiment_tools.fpdkg_v2.projector import project_trajectory_posteriors


def trajectory(name="t", answers=("gold",), score=0.5, unit=None):
    edge = Action.edge("topic", "r", name)
    stop = Action.stop()
    root = VisibleState("q", 0, ("topic",), (), (edge, stop))
    leaf = VisibleState("q", 1, (name,), (edge,), (stop,))
    return Trajectory(name, "q", "Which entity?", (
        TrajectoryStep(root, edge.action_id), TrajectoryStep(leaf, stop.action_id)
    ), answers, True, llm_score=score, canonical_unit=unit)


def test_eq2_unit_mass_is_invariant_to_realization_multiplicity():
    rows = [trajectory(f"a{i}", unit="a") for i in range(5)] + [trajectory("b", unit="b")]
    mass = build_trajectory_posteriors(rows, "llm_soft_posterior")["q"]
    assert sum(mass[f"a{i}"] for i in range(5)) == pytest.approx(0.5)
    assert mass["b"] == pytest.approx(0.5)
    assert sum(mass.values()) == pytest.approx(1)


def test_eq1_exact_dedup_does_not_delete_distinct_unit_realizations():
    a, b = trajectory("a", unit="same"), trajectory("b", unit="same")
    deduped, audit = canonicalize_trajectories([a, replace(a, trajectory_id="copy"), b])
    assert len(deduped) == 2
    assert audit.duplicate_count == 1
    assert {t.scoring_unit_id for t in deduped} == {"same"}
    with pytest.raises(ValueError, match="inconsistent llm_score"):
        canonicalize_trajectories([a, replace(a, llm_score=0.1)])


def test_inconsistent_unit_scores_are_rejected():
    with pytest.raises(ValueError, match="Inconsistent scores"):
        build_trajectory_posteriors([trajectory("a", unit="z"), trajectory("b", score=0.2, unit="z")], "llm_soft_posterior")


def test_unvalidated_units_produce_no_llm_targets():
    row = trajectory(score=None)
    posterior = build_trajectory_posteriors([row], "llm_soft_posterior")
    assert posterior == {}
    assert project_trajectory_posteriors([row], posterior, {"q": {"gold"}}).questions == {}


@pytest.mark.parametrize("temperature", [0, -1, float("nan"), float("inf")])
def test_invalid_temperatures_rejected(temperature):
    with pytest.raises(ValueError, match="temperature"):
        build_trajectory_posteriors([trajectory()], "llm_soft_posterior", temperature)


def test_eq3_unmapped_steps_drop_mass_then_normalize_within_question():
    row = trajectory()
    leaf = row.steps[1].state
    result = project_trajectory_posteriors([row], {"q": {"t": 1}}, {"q": {"gold"}},
        {"q": {"gold"}}, deployment_actions_by_qid={"q": {leaf.state_id: leaf.available_action_ids}}).questions["q"]
    assert result.frontier_retained_mass == pytest.approx(0.5)
    assert len(result.states) == 1
    assert result.states[0].state_mass == pytest.approx(1)
    assert result.states[0].action_posterior == {"__STOP__": 1}


def test_eq3_no_visible_decisions_has_no_frontier_target():
    row = trajectory()
    result = project_trajectory_posteriors([row], {"q": {"t": 1}}, {"q": {"gold"}},
        {"q": {"gold"}}, deployment_actions_by_qid={}).questions["q"]
    assert result.frontier_retained_mass == 0
    assert result.states == ()
    assert result.candidate_pool_mass == 1


def test_eq5_terminal_attribution_is_not_filtered_by_gold():
    row = trajectory(answers=("gold", "other"))
    result = project_trajectory_posteriors([row], {"q": {"t": 1}}, {"q": {"gold"}},
        {"q": {"other", "negative"}}).questions["q"]
    assert result.candidate_posterior == {"gold": 0.5, "other": 0.5}
    assert result.candidate_pool_mass == pytest.approx(0.5)
    assert result.projected_candidate_posterior == {"negative": 0, "other": 1}


def test_explicit_empty_pool_does_not_fall_back_to_teacher_outputs():
    row = trajectory()
    result = project_trajectory_posteriors([row], {"q": {"t": 1}}, {"q": {"gold"}}, {}).questions["q"]
    assert result.candidate_pool_mass == 0
    assert result.projected_candidate_posterior == {}


def test_explicit_program_terminal_attribution_can_drop_mass():
    row = trajectory()
    result = project_trajectory_posteriors([row], {"q": {"t": 1}}, {"q": {"gold"}},
        {"q": {"program"}}, terminal_attributions_by_qid={"q": {"t": {"program": 0.25}}}).questions["q"]
    assert result.candidate_pool_mass == 0.25
    assert result.projected_candidate_posterior == {"program": 1}


@pytest.mark.parametrize("mass", [{"t": float("nan")}, {"t": -1, "x": 2}])
def test_invalid_posterior_rejected(mass):
    with pytest.raises(ValueError):
        project_trajectory_posteriors([trajectory()], {"q": mass}, {"q": {"gold"}})


def test_duplicate_ids_cannot_overwrite_posterior_mass():
    with pytest.raises(ValueError, match="identifiers"):
        build_trajectory_posteriors([trajectory(), trajectory(answers=("other",))], "llm_soft_posterior")


def test_stopping_early_and_continuing_is_invalid():
    row = trajectory()
    with pytest.raises(ValueError, match="STOP may occur only"):
        replace(row, steps=(replace(row.steps[0], selected_action_id="__STOP__"), row.steps[1]))


def test_representative_unit_score_covers_every_realization_before_multiplicity_split():
    rows = [trajectory("a0", score=.5, unit="a"),
            trajectory("a1", score=None, unit="a"),
            trajectory("b", score=.5, unit="b"),
            trajectory("unvalidated", score=None, unit="missing")]
    mass = build_trajectory_posteriors(rows, "llm_soft_posterior")["q"]
    assert mass == pytest.approx({"a0": .25, "a1": .25, "b": .5})
    assert rows[1].llm_score is None  # Pure projection; never mutate evidence.


def test_hard_top1_inherits_unit_score_but_selects_exactly_one_trajectory():
    rows = [trajectory("a0", score=.9, unit="a"),
            trajectory("a1", score=None, unit="a"),
            trajectory("b", score=.5, unit="b")]
    mass = build_trajectory_posteriors(rows, "hard_top1_llm")["q"]
    assert mass == {"a0": 0, "a1": 1, "b": 0}
    assert sum(value > 0 for value in mass.values()) == 1


@pytest.mark.parametrize("variant", ["llm_soft_posterior", "hard_top1_llm"])
def test_partial_unit_scores_reject_conflicts_for_both_llm_variants(variant):
    rows = [trajectory("a0", score=.9, unit="a"),
            trajectory("a1", score=None, unit="a"),
            trajectory("a2", score=.2, unit="a")]
    with pytest.raises(ValueError, match="Inconsistent scores"):
        build_trajectory_posteriors(rows, variant)
