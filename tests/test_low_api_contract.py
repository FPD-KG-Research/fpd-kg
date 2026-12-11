from experiment_tools.darekg_fpd.fpd_low_api_verifier import (
    build_verifier_payload,
    margin_trigger,
    validate_verifier_choice,
)


def test_verifier_is_restricted_to_existing_candidates() -> None:
    candidates = [
        {"candidate_id": "c1", "candidate_answer": "one"},
        {"candidate_id": "c2", "candidate_answer": "two"},
    ]
    payload = build_verifier_payload("question", candidates)
    assert payload["allowed_candidate_ids"] == ["c1", "c2"]
    assert validate_verifier_choice(payload["allowed_candidate_ids"], "c2")
    assert not validate_verifier_choice(payload["allowed_candidate_ids"], "new")
    assert margin_trigger([0.51, 0.50], threshold=0.02)
    assert not margin_trigger([0.70, 0.50], threshold=0.02)
