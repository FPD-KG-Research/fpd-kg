import json
import sys

import pytest
import torch

from experiment_tools.fpdkg_v2 import metaqa_train_smoke as training
from experiment_tools.fpdkg_v2.metaqa_rollout_eval import rollout_candidates
from test_metaqa_adapter import graph_example
from experiment_tools.fpdkg_v2.metaqa_candidates import build_candidate_pool


def test_fixed_inference_is_identical_to_training_pool(tmp_path):
    generator, example = graph_example(tmp_path)
    expected, _ = build_candidate_pool(example, generator, max_depth=2, beam_width=1, candidate_budget=20)
    # None model/tokenizer deliberately prove that fixed support needs no teacher or model.
    actual, audit = rollout_candidates(example, generator, None, None, device=torch.device("cpu"),
        max_depth=2, beam_width=1, candidate_budget=20, max_length=32,
        score_batch_size=4, frontier_policy="fixed")
    assert [(c.candidate_id, c.candidate_text) for c in actual] == [
        (c.candidate_id, c.evidence_text) for c in expected]
    assert audit["scored_actions"] == 0


def test_empty_cycle_fails_instead_of_hanging():
    with pytest.raises(ValueError, match="empty"):
        next(training.cycle_loader([]))


def test_toy_answer_only_training_with_zero_valid_teacher_units(tmp_path, monkeypatch):
    class Tokenizer:
        def __call__(self, questions, evidence, **kwargs):
            return {"input_ids": torch.tensor([[1.0 if text == "A" else 2.0] for text in evidence]),
                    "attention_mask": torch.ones(len(evidence), 1)}
        def save_pretrained(self, path):
            path.mkdir(parents=True, exist_ok=True)

    class TinyStudent(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.layer = torch.nn.Linear(1, 1)
        def forward(self, *, head, input_ids, **kwargs):
            return self.layer(input_ids.float()).squeeze(-1)
        def trainable_parameter_count(self):
            return sum(p.numel() for p in self.parameters())

    monkeypatch.setattr(training.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: Tokenizer())
    monkeypatch.setattr(training, "FPDKGStudent", TinyStudent)
    rows = [{"qid": "q", "question": "question", "candidate_id": name, "candidate_text": name,
             "posterior_target": 0, "posterior_coverage": 0, "answer_target": int(name == "A"),
             "is_gold_answer": name == "A"} for name in ("A", "B")]
    for split in ("train", "dev"):
        (tmp_path / f"{split}_frontier_rows.jsonl").write_text("")
        (tmp_path / f"{split}_candidate_rows.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows))
    out = tmp_path / "checkpoint"
    monkeypatch.setattr(sys, "argv", ["train", "--dataset-dir", str(tmp_path),
                                     "--output-dir", str(out), "--max-steps", "1"])
    training.main()
    summary = json.loads((out / "training_summary.json").read_text())
    assert summary["frontier_training_questions"] == 0
    assert summary["posterior_training_questions"] == 0
    assert summary["answer_training_questions"] == 1
    assert summary["last_loss"]["answer"] > 0
    assert summary["last_loss"]["candidate_posterior"] == 0
    assert (out / "student_state_dict.pt").exists()


def test_offline_tiny_bert_joint_train_save_reload_and_infer(tmp_path, monkeypatch):
    from transformers import BertConfig, BertModel, BertTokenizerFast, AutoTokenizer
    from experiment_tools.fpdkg_v2.metaqa_dataset_builder import build_split, write_jsonl
    from experiment_tools.fpdkg_v2.metaqa_rollout_eval import score_pairs
    from experiment_tools.fpdkg_v2.posterior import PosteriorVariant
    from experiment_tools.fpdkg_v2.student_model import FPDKGStudent

    torch.set_num_threads(1)
    model_dir = tmp_path / "tiny-bert"
    model_dir.mkdir()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "s", "r", "a", "b", "c", "z",
             "candidate", "path", "depth", "frontier", "action", "source", "target", "relation", "stop"]
    (model_dir / "vocab.txt").write_text("\n".join(vocab) + "\n")
    tokenizer = BertTokenizerFast(vocab_file=str(model_dir / "vocab.txt"))
    tokenizer.save_pretrained(model_dir)
    BertModel(BertConfig(vocab_size=len(vocab), hidden_size=12, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=24,
                        max_position_embeddings=64)).save_pretrained(model_dir)
    generator, example = graph_example(tmp_path)
    frontier, candidates, _ = build_split([example], generator,
        posterior_variant=PosteriorVariant.UNIFORM_SUCCESSFUL, temperature=1,
        max_depth=2, max_trajectories=20, max_expanded_states=50,
        beam_width=1, candidate_budget=20)
    data = tmp_path / "data"
    for split in ("train", "dev"):
        write_jsonl(data / f"{split}_frontier_rows.jsonl", frontier)
        write_jsonl(data / f"{split}_candidate_rows.jsonl", candidates)
    checkpoint = tmp_path / "student"
    monkeypatch.setattr(sys, "argv", ["train", "--dataset-dir", str(data), "--output-dir", str(checkpoint),
        "--model-name", str(model_dir), "--max-steps", "1", "--max-length", "48"])
    training.main()
    summary = json.loads((checkpoint / "training_summary.json").read_text())
    assert all(summary["last_loss"][key] > 0 for key in ("frontier", "candidate_posterior", "answer"))
    student = FPDKGStudent(str(model_dir))
    student.load_state_dict(torch.load(checkpoint / "student_state_dict.pt", weights_only=True))
    student.eval()
    saved_tokenizer = AutoTokenizer.from_pretrained(checkpoint / "tokenizer", local_files_only=True)
    pool, _ = rollout_candidates(example, generator, student, saved_tokenizer,
        device=torch.device("cpu"), max_depth=2, beam_width=1, candidate_budget=20,
        max_length=48, score_batch_size=8, frontier_policy="fixed")
    logits = score_pairs(student, saved_tokenizer, head="candidate",
        questions=[example.question] * len(pool), evidence=[c.candidate_text for c in pool],
        device=torch.device("cpu"), max_length=48, batch_size=8)
    assert logits.shape == (len(pool),)
    assert torch.isfinite(torch.tensor(logits)).all()
