"""Eq. 6/7 loss and shared-encoder architecture checks on synthetic inputs."""
import math
import pytest
import torch
from experiment_tools.fpdkg_v2.losses import complete_student_loss, weighted_group_cross_entropy


def test_frontier_weights_average_questions_not_states():
    # Question 1 has two states whose masses sum to 1; question 2 has one.
    logits = torch.tensor([0., 0., 2., 0., 0., 2.], requires_grad=True)
    targets = torch.tensor([1., 0., 1., 0., 1., 0.])
    weights = torch.tensor([.25, .75, 1.])
    loss = weighted_group_cross_entropy(logits, targets, [2, 2, 2], weights)
    ce = -torch.log_softmax(logits.reshape(3, 2), dim=1)[:, 0]
    assert loss.item() == pytest.approx(((.25 * ce[0] + .75 * ce[1] + ce[2]) / 2).item())
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_terminal_coverage_remains_a_loss_scale_and_zero_mass_is_omitted():
    logits = torch.zeros(6, requires_grad=True)
    targets = torch.tensor([1., 0., 0., 1., 0., 0.])
    result = weighted_group_cross_entropy(logits, targets, [2, 2, 2], torch.tensor([.2, .8, 0.]), normalize_by="valid_group_count")
    assert result.item() == pytest.approx(0.5 * math.log(2))


@pytest.mark.parametrize("weights", [torch.ones(2, 1), torch.ones(1), torch.tensor([float("nan"), 1.]), torch.tensor([-1., 1.])])
def test_invalid_group_weights_fail_instead_of_broadcasting(weights):
    with pytest.raises(ValueError):
        weighted_group_cross_entropy(torch.zeros(4), torch.ones(4), [2, 2], weights)


@pytest.mark.parametrize("sizes, targets", [([0, 4], torch.ones(4)), ([2, 1], torch.ones(4)), ([2, 2], torch.tensor([1., -1., 1., 0.])), ([2, 2], torch.ones(4, 1))])
def test_invalid_group_shapes_or_targets_fail(sizes, targets):
    with pytest.raises(ValueError):
        weighted_group_cross_entropy(torch.zeros(4), targets, sizes, torch.ones(2))


def test_empty_or_unsupervised_batch_returns_differentiable_zero():
    for logits, targets, sizes, weights in [
        (torch.empty(0, requires_grad=True), torch.empty(0), [], torch.empty(0)),
        (torch.zeros(2, requires_grad=True), torch.zeros(2), [2], torch.ones(1)),
    ]:
        loss = weighted_group_cross_entropy(logits, targets, sizes, weights)
        loss.backward()
        assert loss.item() == 0
        assert logits.grad is not None


def test_complete_loss_preserves_all_three_coefficients():
    front = torch.zeros(2, requires_grad=True)
    candidate = torch.zeros(2, requires_grad=True)
    result = complete_student_loss(
        frontier_logits=front, frontier_targets=torch.tensor([1., 0.]),
        frontier_group_sizes=[2], frontier_state_masses=torch.ones(1),
        candidate_logits=candidate, candidate_posterior_targets=torch.tensor([.25, .75]),
        candidate_answer_targets=torch.tensor([1., 0.]), candidate_group_sizes=[2],
        candidate_posterior_coverages=torch.tensor([.2]), lambda_f=2., lambda_p=3., lambda_a=4.)
    assert result.total.item() == pytest.approx((2 + 3 * .2 + 4) * math.log(2))
    result.total.backward()
    assert front.grad is not None and candidate.grad is not None


def test_student_uses_one_encoder_and_two_trainable_heads(monkeypatch):
    from transformers import BertConfig, BertModel
    from experiment_tools.fpdkg_v2.student_model import FPDKGStudent, AutoModel
    # No download: tiny random BERT verifies shape and gradient plumbing only.
    config = BertConfig(vocab_size=20, hidden_size=8, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=16)
    monkeypatch.setattr(AutoModel, "from_pretrained", lambda *args, **kwargs: BertModel(config))
    student = FPDKGStudent("synthetic-local-model")
    inputs = dict(input_ids=torch.tensor([[1, 2, 3], [1, 4, 0]]), attention_mask=torch.tensor([[1, 1, 1], [1, 1, 0]]))
    frontier = student(head="frontier", **inputs)
    candidates = student(head="candidate", **inputs)
    assert frontier.shape == candidates.shape == (2,)
    (frontier.sum() + candidates.sum()).backward()
    assert student.frontier_head.weight.grad is not None
    assert student.candidate_head.weight.grad is not None
    assert student.encoder.embeddings.word_embeddings.weight.grad is not None
    with pytest.raises(ValueError, match="Unknown student head"):
        student(head="invalid", **inputs)
