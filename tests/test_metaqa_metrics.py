from experiment_tools.fpdkg_v2.metaqa_rollout_eval import compute_ranking_metrics


def test_compute_ranking_metrics() -> None:
    rows = [
        {"best_gold_rank_eval_only": 1},
        {"best_gold_rank_eval_only": 3},
        {"best_gold_rank_eval_only": 7},
        {"best_gold_rank_eval_only": None},
    ]
    metrics = compute_ranking_metrics(rows)
    assert metrics["H@1"] == 0.25
    assert metrics["H@3"] == 0.5
    assert metrics["H@10"] == 0.75
    assert abs(metrics["MRR"] - (1.0 + 1.0 / 3.0 + 1.0 / 7.0) / 4.0) < 1e-12
    assert metrics["Candidate Visibility"] == 0.75
    assert abs(metrics["Conditional H@1"] - 1.0 / 3.0) < 1e-12
