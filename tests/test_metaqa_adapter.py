from dataclasses import replace

import pytest

from experiment_tools.fpdkg_v2.metaqa_backend import (
    MetaQABoundedActionGenerator, MetaQAExample, MetaQAGraph, mine_successful_trajectories,
)
from experiment_tools.fpdkg_v2.metaqa_candidates import build_candidate_pool
from experiment_tools.fpdkg_v2.metaqa_dataset_builder import build_split, load_llm_scores
from experiment_tools.fpdkg_v2.posterior import PosteriorVariant


def graph_example(tmp_path, gold=("B", "C")):
    kb = tmp_path / "kb.txt"
    kb.write_text("S|r|A\nA|r|B\nS|z|Z\nZ|r|C\n", encoding="utf-8")
    generator = MetaQABoundedActionGenerator(MetaQAGraph(kb), edge_budget=8, bidirectional=False)
    example = MetaQAExample("q", "train", "r", ("S",), gold, 2, 0)
    return generator, example


def test_gold_and_hop_labels_do_not_change_deployment_pool(tmp_path):
    generator, example = graph_example(tmp_path)
    supports_a, supports_b = {}, {}
    kwargs = dict(max_depth=2, beam_width=1, candidate_budget=20)
    a, audit_a = build_candidate_pool(example, generator, **kwargs, deployment_actions_by_state=supports_a)
    b, audit_b = build_candidate_pool(replace(example, gold_answer_ids=("UNRELATED",), source_hop=999),
                                      generator, **kwargs, deployment_actions_by_state=supports_b)
    assert a == b and audit_a == audit_b and supports_a == supports_b
    assert {c.candidate_id for c in a} == {"S", "A", "B"}


def test_directed_mining_keeps_longer_answer_paths_and_depth_stop(tmp_path):
    generator, example = graph_example(tmp_path, gold=("A", "B"))
    paths, _ = mine_successful_trajectories(example, generator, max_depth=2,
                                           max_trajectories=20, max_expanded_states=50)
    assert {t.terminal_answer_ids for t in paths} == {("A",), ("B",)}
    deep = next(t for t in paths if t.terminal_answer_ids == ("B",))
    assert deep.steps[-1].state.available_action_ids == ("__STOP__",)


def test_projection_omits_gold_mined_states_outside_deployment_beam(tmp_path):
    generator, example = graph_example(tmp_path)
    frontier, candidates, summary = build_split(
        [example], generator, posterior_variant=PosteriorVariant.UNIFORM_SUCCESSFUL,
        temperature=1.0, max_depth=2, max_trajectories=20, max_expanded_states=50,
        beam_width=1, candidate_budget=20)
    supports = {}
    build_candidate_pool(example, generator, max_depth=2, beam_width=1, candidate_budget=20,
                         deployment_actions_by_state=supports)
    assert frontier and all(row["state_id"] in supports for row in frontier)
    assert summary["avg_frontier_retained_mass"] == pytest.approx(2 / 3)
    assert summary["avg_posterior_coverage"] == pytest.approx(0.5)
    assert sum(row["posterior_target"] for row in candidates) == pytest.approx(1)
    assert next(row for row in candidates if row["candidate_id"] == "B")["posterior_target"] == 1


@pytest.mark.parametrize("value", [True, "0.8", -0.1, 1.1, float("nan")])
def test_score_loader_rejects_invalid_scalars(tmp_path, value):
    import json
    cache = tmp_path / "scores.jsonl"
    cache.write_text(json.dumps({"trajectory_id": "t", "llm_score": value}) + "\n")
    with pytest.raises(ValueError):
        load_llm_scores(cache)


def test_score_loader_rejects_conflicting_cache(tmp_path):
    cache = tmp_path / "scores.jsonl"
    cache.write_text('{"trajectory_id":"t","llm_score":0.2}\n'
                     '{"trajectory_id":"t","llm_score":0.9}\n')
    with pytest.raises(ValueError, match="Conflicting"):
        load_llm_scores(cache)


def test_relation_chain_scoring_units_share_mass_across_realizations(tmp_path):
    from experiment_tools.fpdkg_v2.metaqa_dataset_builder import trajectory_score_record
    from experiment_tools.fpdkg_v2.posterior import build_trajectory_posteriors
    kb = tmp_path / "kb.txt"
    kb.write_text("S|r|A\nS|r|B\nS|z|C\n")
    generator = MetaQABoundedActionGenerator(MetaQAGraph(kb), edge_budget=8, bidirectional=False)
    example = MetaQAExample("q", "train", "question", ("S",), ("A", "B", "C"), 1, 0)
    paths, _ = mine_successful_trajectories(example, generator, max_depth=1,
                                           max_trajectories=20, max_expanded_states=50)
    paths = [replace(t, llm_score=0.5) for t in paths]
    by_answer = {t.terminal_answer_ids[0]: t for t in paths}
    assert by_answer["A"].scoring_unit_id == by_answer["B"].scoring_unit_id
    assert by_answer["A"].scoring_unit_id != by_answer["C"].scoring_unit_id
    assert trajectory_score_record(by_answer["A"], "train")["path_text"] == trajectory_score_record(by_answer["B"], "train")["path_text"]
    posterior = build_trajectory_posteriors(paths, PosteriorVariant.LLM_SOFT, temperature=1)["q"]
    assert posterior[by_answer["A"].trajectory_id] == pytest.approx(0.25)
    assert posterior[by_answer["B"].trajectory_id] == pytest.approx(0.25)
    assert posterior[by_answer["C"].trajectory_id] == pytest.approx(0.5)


def test_one_scored_unit_supervises_all_its_realizations(tmp_path):
    from experiment_tools.fpdkg_v2.canonicalize import canonicalize_trajectories
    kb = tmp_path / "kb.txt"
    kb.write_text("S|r|A\nS|r|B\n")
    generator = MetaQABoundedActionGenerator(MetaQAGraph(kb), edge_budget=8, bidirectional=False)
    example = MetaQAExample("q", "train", "question", ("S",), ("A", "B"), 1, 0)
    raw, _ = mine_successful_trajectories(example, generator, max_depth=1,
                                         max_trajectories=20, max_expanded_states=50)
    paths, _ = canonicalize_trajectories(raw)
    _, rows, summary = build_split([example], generator, posterior_variant=PosteriorVariant.LLM_SOFT,
        temperature=1, max_depth=1, max_trajectories=20, max_expanded_states=50,
        beam_width=20, candidate_budget=20, llm_scores={paths[0].trajectory_id: 0.8})
    assert summary["excluded_unscored_llm_trajectories"] == 0
    assert {r["candidate_id"]: r["posterior_target"] for r in rows} == {"A": 0.5, "B": 0.5, "S": 0.0}
