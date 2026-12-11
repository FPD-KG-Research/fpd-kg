import torch

from experiment_tools.fpdkg_v2.losses import weighted_group_cross_entropy


def test_candidate_coverage_remains_an_absolute_weight() -> None:
    logits = torch.tensor([0.0, 0.0])
    targets = torch.tensor([1.0, 0.0])
    coverage = torch.tensor([0.25])
    base = torch.log(torch.tensor(2.0))

    normalized_by_weight = weighted_group_cross_entropy(
        logits, targets, [2], coverage, normalize_by="weight_sum"
    )
    normalized_by_valid_groups = weighted_group_cross_entropy(
        logits, targets, [2], coverage, normalize_by="valid_group_count"
    )

    assert torch.allclose(normalized_by_weight, base)
    assert torch.allclose(normalized_by_valid_groups, 0.25 * base)
