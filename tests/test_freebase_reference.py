import copy

import pytest

from experiment_tools.fpdkg_v2.freebase_reference import (
    Budget, TripleGraph, enumerate_programs, make_rows, finite_score,
)
from experiment_tools.fpdkg_v2.freebase_contract import canonical_unit_key
from experiment_tools.fpdkg_v2 import webqsp_dataset_builder as webqsp
from experiment_tools.fpdkg_v2 import cwq_dataset_builder as cwq
from experiment_tools.fpdkg_v2 import grailqa_dataset_builder as grail
from experiment_tools.fpdkg_v2.score_reference_programs import cache_key


@pytest.fixture
def graph():
    return TripleGraph([
        ("city", "resident", "alice"), ("city", "resident", "bob"),
        ("alice", "age", "20"), ("alice", "age", "40"), ("bob", "age", "30"),
        ("alice", "profession", "researcher"), ("bob", "profession", "artist"),
    ])


def test_program_execution_preserves_direction_scope_and_operators(graph):
    city = ("ENTITY", "city")
    residents = ("JOIN", "out", "resident", city)
    researchers = ("JOIN", "in", "profession", ("ENTITY", "researcher"))
    assert graph.execute(residents) == {"alice", "bob"}
    assert graph.execute(("JOIN", "in", "resident", city)) == set()
    assert graph.execute(("AND", residents, researchers)) == {"alice"}
    assert graph.execute(("COUNT", residents)) == {"2"}
    assert graph.execute(("ARGMAX", "out", "age", residents)) == {"alice"}
    assert graph.execute(("ARGMIN", "out", "age", residents)) == {"alice"}
    assert graph.execute(("GT", "out", "age", residents, "35")) == {"alice"}
    assert graph.execute(("LT", "out", "age", residents, "25")) == {"alice"}
    assert graph.execute(("COUNT", ("AND", residents, researchers))) == {"1"}


def test_gold_and_teacher_never_change_candidate_support(graph):
    pool = enumerate_programs(graph, "Which city residents are researchers?", ["city", "researcher"], [], Budget(2, 8, 30, 6))
    original = copy.deepcopy(pool)
    make_rows("q", pool, {"alice"}, {c["candidate_id"]: 0.9 for c in pool["candidates"]})
    make_rows("q", pool, {"bob"}, {c["candidate_id"]: 0.1 for c in pool["candidates"]})
    assert pool == original
    assert pool == enumerate_programs(graph, pool["question"], ["researcher", "city"], [], Budget(2, 8, 30, 6))


def test_projection_mass_and_zero_scored_questions(graph):
    pool = enumerate_programs(graph, "residents", ["city"], [], Budget(2, 6, 20, 6))
    scores = {c["candidate_id"]: 0.7 for c in pool["candidates"]}
    frontier, candidates, requests = make_rows("q", pool, {"alice"}, scores)
    state_mass = {}
    targets = {}
    for row in frontier:
        state_mass[row["state_id"]] = row["state_mass"]
        targets[row["state_id"]] = targets.get(row["state_id"], 0) + row["target"]
    assert sum(state_mass.values()) == pytest.approx(1)
    assert all(value == pytest.approx(1) for value in targets.values())
    assert sum(row["posterior_target"] for row in candidates) == pytest.approx(1)
    assert sum(row["answer_target"] for row in candidates) == pytest.approx(1)
    assert requests and all("answers" not in row for row in requests)
    empty_frontier, empty_candidates, _ = make_rows("q", pool, {"alice"}, {})
    assert empty_frontier == []
    assert all(row["posterior_target"] == row["posterior_coverage"] == 0 for row in empty_candidates)
    assert sum(row["answer_target"] for row in empty_candidates) == pytest.approx(1)


@pytest.mark.parametrize("score", [True, "0.7", float("nan"), float("inf"), -0.1, 5.0, None])
def test_invalid_scalar_not_repaired(score):
    assert finite_score(score) is None


def test_program_identity_preserves_order_binding_scope():
    assert canonical_unit_key({"relations": ["r", "s"]}) != canonical_unit_key({"relations": ["s", "r"]})
    assert canonical_unit_key({"program": "(COUNT (JOIN r e))"}) != canonical_unit_key({"program": "(JOIN r (COUNT e))"})
    assert canonical_unit_key({"relations": ["r"], "directions": ["out"]}) != canonical_unit_key({"relations": ["r"], "directions": ["in"]})
    assert webqsp.norm_relation("a_b.c") != webqsp.norm_relation("a.b_c")


def test_no_gold_aware_capping_in_imported_builders():
    pool = [{"qid": "q", "question": "q", "candidates": [
        {"candidate_id": "bad"}, {"candidate_id": "gold"}]}]
    rows, _ = webqsp.build_candidate_rows(pool, [{"qid": "q", "answers": ["gold"]}], [], "answer_only", .5, 2, 1)
    assert [r["candidate_id"] for r in rows] == ["bad"]
    packs = [{"qid": "q", "question": "q", "candidates": [
        {"candidate_id": "bad", "code": "bad"}, {"candidate_id": "gold", "code": "gold"}]}]
    rows, _ = grail.build_candidate_rows(packs, [{"qid": "q", "answer_mids": ["gold"]}], [], "answer_only", .5, 1)
    assert [r["candidate_id"] for r in rows] == ["bad"]
    examples = [{"qid": "q", "question": "q", "candidates": [
        {"sparql": "first", "label": 0, "fpd_gpt55_target": .25},
        {"sparql": "second", "label": 1, "fpd_gpt55_target": .75}]}]
    rows, _ = cwq.build_candidate_rows(examples, "llm_soft_posterior", 1)
    assert not rows[0]["is_gold_answer"]
    assert rows[0]["posterior_coverage"] == pytest.approx(.25)


def test_score_cache_changes_with_question_model_program():
    row = {"qid": "q", "unit_id": "u", "question": "q", "program": '["ENTITY","e"]'}
    key = cache_key(row, "fixed-model", "https://example.org/v1")
    for changed in ({**row, "question": "other"}, {**row, "program": '["ENTITY","x"]'}):
        assert cache_key(changed, "fixed-model", "https://example.org/v1") != key
    assert cache_key(row, "other-model", "https://example.org/v1") != key


