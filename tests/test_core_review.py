"""Independent regression checks for scoring and optional verification contracts."""
import json
from pathlib import Path
from unittest.mock import patch
import pytest
from experiment_tools.darekg_fpd import fpd_llm_path_scorer as scoring
from experiment_tools.darekg_fpd.fpd_low_api_verifier import build_verifier_payload, calibrate_margin_threshold


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_verifier_receives_actual_evaluator_evidence_and_denotation():
    payload = build_verifier_payload("Question", [{
        "candidate_id": "p1", "candidate_text": "JOIN out relation ENTITY topic",
        "denotation": ["entity-one", "entity-two"],
    }])
    packed = json.dumps(payload)
    assert "JOIN out relation ENTITY topic" in packed
    assert "entity-one" in packed and "entity-two" in packed


def test_nested_verifier_evidence_does_not_leak_supervision():
    payload = build_verifier_payload("Question", [{
        "candidate_id": "p1", "path_evidence": [{
            "path_text": "topic follows relation", "gold_label": True,
            "teacher_score": .9, "posterior_target": .8,
        }],
        "candidate_answer": {"text": "one", "is_gold_answer": True},
    }])
    packed = json.dumps(payload)
    for field in ["gold_label", "teacher_score", "posterior_target", "is_gold_answer"]:
        assert field not in packed


def test_singleton_nonfinite_score_is_rejected_during_calibration():
    with pytest.raises(ValueError, match="finite"):
        calibrate_margin_threshold([[float("nan")], [1., 0.]], .5)


def test_conflicting_duplicate_score_cache_fails(tmp_path):
    source, cache, output = [tmp_path / name for name in ["source.jsonl", "cache.jsonl", "output.jsonl"]]
    trajectory = {"qid": "q", "trajectory_id": "t", "question": "Question", "path_text": "topic relation endpoint", "successful": True}
    key = scoring.score_cache_key("mock", trajectory["question"], trajectory["path_text"])
    rows = [{"protocol": scoring.SCORE_PROTOCOL, "cache_key": key, "model": "mock", "llm_semantic_score": score} for score in [.1, .9]]
    write_rows(source, [trajectory]); write_rows(cache, rows)
    with pytest.raises(ValueError, match="[Cc]onflict|[Dd]uplicate|[Ii]nconsistent"):
        scoring.apply_scores_to_trajectories(source, cache, output)


def test_sequential_selection_respects_per_question_cap(tmp_path):
    source, output, costs = [tmp_path / name for name in ["source.jsonl", "cache.jsonl", "cost.tsv"]]
    write_rows(source, [{"qid": "q", "trajectory_id": f"t{i}", "question": "Question", "path_text": f"relation-{i}", "successful": True} for i in range(3)])
    with patch.object(scoring, "pick_model_cfg", return_value={"model_name": "mock", "api_base": "https://example.invalid", "api_key_env_var": "MOCK_KEY"}), \
         patch.object(scoring, "env_key_for_model", return_value="mock"), \
         patch.object(scoring, "fetch_available_models", return_value=["mock"]), \
         patch.object(scoring, "call_score", return_value=(.5, {"ok": True, "usage": {}})):
        report = scoring.score_train_paths(source, output, costs, model_name="mock", selection="sequential", max_per_qid=1)
    assert report["new_scored_paths"] == 1
    assert report["new_api_calls"] == 1


def test_privacy_scanner_finds_escaped_user_paths_and_private_key_variants():
    import importlib.util
    tool = Path(__file__).resolve().parents[1] / "tools" / "verify_artifact.py"
    spec = importlib.util.spec_from_file_location("artifact_scanner_review", tool)
    scanner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scanner)
    private_path = "C:" + chr(92) * 2 + "Users" + chr(92) * 2 + "example-person" + chr(92) * 2 + "private"
    assert any(pattern.search(private_path) for pattern in scanner.SECRET_PATTERNS)
    for variant in ["RSA ", "EC ", "ENCRYPTED "]:
        header = "-----BEGIN " + variant + "PRIVATE KEY-----"
        assert any(pattern.search(header) for pattern in scanner.SECRET_PATTERNS)


def test_path_sanitization_preserves_relation_identifiers():
    evidence = "topic --web.answer.author--> endpoint; ANS: hidden-name"
    sanitized = scoring.sanitize_path_evidence(evidence)
    assert "web.answer.author" in sanitized
    assert "hidden-name" not in sanitized
