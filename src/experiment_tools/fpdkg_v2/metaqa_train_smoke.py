from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from .losses import StudentLosses, weighted_group_cross_entropy
from .student_model import FPDKGStudent


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def grouped(rows: list[dict[str, Any]], key: str) -> list[list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row[key])].append(row)
    return [groups[group_id] for group_id in sorted(groups)]


def frontier_groups_by_question(
    rows: list[dict[str, Any]],
) -> tuple[list[list[dict[str, Any]]], list[list[list[dict[str, Any]]]]]:
    state_groups = grouped(rows, "state_id")
    by_qid: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    for state_group in state_groups:
        qids = {str(row["qid"]) for row in state_group}
        if len(qids) != 1:
            raise ValueError(f"Frontier state spans multiple questions: {sorted(qids)}")
        by_qid[next(iter(qids))].append(state_group)
    for qid, question_groups in by_qid.items():
        mass = sum(float(group[0]["state_mass"]) for group in question_groups)
        if abs(mass - 1.0) > 1e-6:
            raise ValueError(f"Frontier state mass must sum to one for {qid}, got {mass}")
    return state_groups, [by_qid[qid] for qid in sorted(by_qid)]


class GroupDataset(Dataset):
    def __init__(self, groups: list[list[dict[str, Any]]]) -> None:
        self.groups = groups

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, index: int) -> list[dict[str, Any]]:
        return self.groups[index]


class QuestionFrontierDataset(Dataset):
    def __init__(self, question_groups: list[list[list[dict[str, Any]]]]) -> None:
        self.question_groups = question_groups

    def __len__(self) -> int:
        return len(self.question_groups)

    def __getitem__(self, index: int) -> list[list[dict[str, Any]]]:
        return self.question_groups[index]


def make_frontier_collate(tokenizer: Any, max_length: int):
    def collate(batch: list[list[dict[str, Any]]]) -> dict[str, Any]:
        flat = [row for group in batch for row in group]
        encoded = tokenizer(
            [str(row["question"]) for row in flat],
            [f"{row['state_text']}; {row['action_text']}" for row in flat],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded["targets"] = torch.tensor(
            [float(row["target"]) for row in flat], dtype=torch.float32
        )
        encoded["group_sizes"] = [len(group) for group in batch]
        encoded["group_weights"] = torch.tensor(
            [float(group[0]["state_mass"]) for group in batch], dtype=torch.float32
        )
        return encoded

    return collate


def make_question_frontier_collate(tokenizer: Any, max_length: int):
    state_collate = make_frontier_collate(tokenizer, max_length)

    def collate(batch: list[list[list[dict[str, Any]]]]) -> dict[str, Any]:
        state_groups = [state_group for question_groups in batch for state_group in question_groups]
        encoded = state_collate(state_groups)
        encoded["question_count"] = len(batch)
        mass = float(encoded["group_weights"].sum())
        if abs(mass - len(batch)) > 1e-5:
            raise ValueError(
                f"Batched frontier mass must equal question count: mass={mass}, questions={len(batch)}"
            )
        return encoded

    return collate


def make_candidate_collate(tokenizer: Any, max_length: int):
    def collate(batch: list[list[dict[str, Any]]]) -> dict[str, Any]:
        flat = [row for group in batch for row in group]
        encoded = tokenizer(
            [str(row["question"]) for row in flat],
            [str(row["candidate_text"]) for row in flat],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded["posterior_targets"] = torch.tensor(
            [float(row["posterior_target"]) for row in flat], dtype=torch.float32
        )
        encoded["answer_targets"] = torch.tensor(
            [float(row["answer_target"]) for row in flat], dtype=torch.float32
        )
        encoded["group_sizes"] = [len(group) for group in batch]
        encoded["group_weights"] = torch.tensor(
            [float(group[0]["posterior_coverage"]) for group in batch],
            dtype=torch.float32,
        )
        return encoded

    return collate


def move_inputs(batch: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        key: value.to(device)
        for key, value in batch.items()
        if key in {"input_ids", "attention_mask", "token_type_ids"}
    }


def cycle_loader(loader: DataLoader) -> Iterator[dict[str, Any]]:
    if len(loader) == 0:
        raise ValueError("Cannot cycle an empty training loader")
    while True:
        yield from loader


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def score_groups(
    model: FPDKGStudent,
    loader: DataLoader,
    *,
    head: str,
    device: torch.device,
) -> list[np.ndarray]:
    model.eval()
    output: list[np.ndarray] = []
    for batch in loader:
        logits = model(head=head, **move_inputs(batch, device)).detach().cpu().numpy()
        start = 0
        for size in batch["group_sizes"]:
            output.append(logits[start : start + size])
            start += size
    return output


def evaluate_frontier(
    model: FPDKGStudent,
    groups: list[list[dict[str, Any]]],
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    scores = score_groups(model, loader, head="frontier", device=device)
    correct = 0
    weighted_correct = 0.0
    weight_total = 0.0
    for rows, group_scores in zip(groups, scores):
        predicted = int(np.argmax(group_scores))
        target = int(np.argmax([float(row["target"]) for row in rows]))
        hit = int(predicted == target)
        weight = float(rows[0]["state_mass"])
        correct += hit
        weighted_correct += weight * hit
        weight_total += weight
    return {
        "state_top1_agreement": correct / max(1, len(groups)),
        "state_mass_weighted_top1_agreement": weighted_correct / max(1e-12, weight_total),
        "state_groups": len(groups),
    }


def evaluate_candidates(
    model: FPDKGStudent,
    groups: list[list[dict[str, Any]]],
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    scores = score_groups(model, loader, head="candidate", device=device)
    h1 = mrr = visible = 0.0
    by_hop: dict[int, list[tuple[bool, int | None]]] = defaultdict(list)
    for rows, group_scores in zip(groups, scores):
        order = np.argsort(-group_scores)
        gold_positions = [
            rank
            for rank, index in enumerate(order, start=1)
            if bool(rows[int(index)]["is_gold_answer"])
        ]
        best = min(gold_positions) if gold_positions else None
        if best is not None:
            visible += 1
            h1 += int(best == 1)
            mrr += 1.0 / best
        hop = int(rows[0].get("source_hop_diagnostic", 0))
        by_hop[hop].append((best is not None, best))
    n = max(1, len(groups))
    return {
        "H@1": h1 / n,
        "MRR": mrr / n,
        "Candidate Visibility": visible / n,
        "Conditional H@1": h1 / max(1.0, visible),
        "question_groups": len(groups),
        "by_hop_diagnostic": {
            str(hop): {
                "questions": len(values),
                "H@1": sum(best == 1 for _, best in values) / max(1, len(values)),
                "Candidate Visibility": sum(flag for flag, _ in values) / max(1, len(values)),
            }
            for hop, values in sorted(by_hop.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model-name", default="bert-base-uncased")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--frontier-group-batch-size", type=int, default=2)
    parser.add_argument("--eval-frontier-group-batch-size", type=int, default=16)
    parser.add_argument("--candidate-group-batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--lambda-f", type=float, default=1.0)
    parser.add_argument("--lambda-p", type=float, default=1.0)
    parser.add_argument("--lambda-a", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--skip-static-dev-eval", action="store_true")
    args = parser.parse_args()
    if args.max_steps <= 0 or min(args.frontier_group_batch_size, args.candidate_group_batch_size,
                                 args.eval_frontier_group_batch_size, args.max_length) <= 0:
        parser.error("Training steps and batch/token budgets must be positive")
    if any(not math.isfinite(value) or value < 0 for value in (args.lambda_f, args.lambda_p, args.lambda_a)):
        parser.error("Loss coefficients must be finite and non-negative")
    seed_everything(args.seed)

    train_frontier_rows = read_jsonl(args.dataset_dir / "train_frontier_rows.jsonl")
    train_frontier_groups, train_frontier_questions = frontier_groups_by_question(
        train_frontier_rows
    )
    dev_frontier_groups = grouped(
        read_jsonl(args.dataset_dir / "dev_frontier_rows.jsonl"), "state_id"
    )
    train_candidate_groups = grouped(
        read_jsonl(args.dataset_dir / "train_candidate_rows.jsonl"), "qid"
    )
    dev_candidate_groups = grouped(
        read_jsonl(args.dataset_dir / "dev_candidate_rows.jsonl"), "qid"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=True)
    train_frontier_loader = DataLoader(
        QuestionFrontierDataset(train_frontier_questions),
        batch_size=args.frontier_group_batch_size,
        shuffle=bool(train_frontier_questions),
        collate_fn=make_question_frontier_collate(tokenizer, args.max_length),
    )
    dev_frontier_loader = DataLoader(
        GroupDataset(dev_frontier_groups),
        batch_size=args.eval_frontier_group_batch_size,
        shuffle=False,
        collate_fn=make_frontier_collate(tokenizer, args.max_length),
    )
    # Each expectation in Eq. 6 averages over its own eligible questions.
    # Sample these sets separately, so batches without teacher labels do not
    # implicitly weaken lambda_p and unsupported questions remain trainable.
    posterior_groups = [group for group in train_candidate_groups
                        if float(group[0]["posterior_coverage"]) > 0
                        and sum(float(row["posterior_target"]) for row in group) > 0]
    answer_groups = [group for group in train_candidate_groups
                     if sum(float(row["answer_target"]) for row in group) > 0]
    def training_loader(groups):
        return DataLoader(GroupDataset(groups), batch_size=args.candidate_group_batch_size,
                          shuffle=bool(groups),
                          collate_fn=make_candidate_collate(tokenizer, args.max_length))
    posterior_loader = training_loader(posterior_groups)
    answer_loader = training_loader(answer_groups)
    active_frontier = args.lambda_f > 0 and bool(train_frontier_questions)
    active_posterior = args.lambda_p > 0 and bool(posterior_groups)
    active_answer = args.lambda_a > 0 and bool(answer_groups)
    if not any((active_frontier, active_posterior, active_answer)):
        parser.error("No eligible training questions for any enabled objective")
    dev_candidate_loader = DataLoader(
        GroupDataset(dev_candidate_groups),
        batch_size=args.candidate_group_batch_size,
        shuffle=False,
        collate_fn=make_candidate_collate(tokenizer, args.max_length),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FPDKGStudent(args.model_name, local_files_only=True).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    frontier_iterator = cycle_loader(train_frontier_loader) if active_frontier else None
    posterior_iterator = cycle_loader(posterior_loader) if active_posterior else None
    answer_iterator = cycle_loader(answer_loader) if active_answer else None
    loss_history = []
    started = time.time()
    model.train()
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16 and device.type == "cuda")
    for step in range(1, args.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        zero = next(model.parameters()).sum() * 0.0
        frontier_loss = posterior_loss = answer_loss = zero
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=args.fp16 and device.type == "cuda"):
            if frontier_iterator is not None:
                batch = next(frontier_iterator)
                logits = model(head="frontier", **move_inputs(batch, device))
                frontier_loss = weighted_group_cross_entropy(
                    logits, batch["targets"].to(device), batch["group_sizes"],
                    batch["group_weights"].to(device))
            if posterior_iterator is not None:
                batch = next(posterior_iterator)
                logits = model(head="candidate", **move_inputs(batch, device))
                posterior_loss = weighted_group_cross_entropy(
                    logits, batch["posterior_targets"].to(device), batch["group_sizes"],
                    batch["group_weights"].to(device), normalize_by="valid_group_count")
            if answer_iterator is not None:
                batch = next(answer_iterator)
                logits = model(head="candidate", **move_inputs(batch, device))
                answer_loss = weighted_group_cross_entropy(
                    logits, batch["answer_targets"].to(device), batch["group_sizes"],
                    torch.ones_like(batch["group_weights"]).to(device),
                    normalize_by="valid_group_count")
            losses = StudentLosses(frontier_loss, posterior_loss, answer_loss,
                args.lambda_f * frontier_loss + args.lambda_p * posterior_loss + args.lambda_a * answer_loss)
        scaler.scale(losses.total).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        loss_history.append(
            {
                "step": step,
                "frontier": float(losses.frontier.detach().cpu()),
                "candidate_posterior": float(losses.candidate_posterior.detach().cpu()),
                "answer": float(losses.answer.detach().cpu()),
                "total": float(losses.total.detach().cpu()),
            }
        )
        if step == 1 or step % 10 == 0:
            print(json.dumps(loss_history[-1]), flush=True)

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "student_state_dict.pt")
    tokenizer.save_pretrained(out / "tokenizer")
    training_config = {key: (value.name if isinstance(value, Path) else value)
                       for key, value in vars(args).items()}
    adapter_manifest = args.dataset_dir / "metaqa_unified_dataset_summary.json"
    if adapter_manifest.exists():
        training_config["adapter_config"] = json.loads(adapter_manifest.read_text(encoding="utf-8"))["config"]
    (out / "training_config.json").write_text(json.dumps(training_config, indent=2) + "\n", encoding="utf-8")

    if args.skip_static_dev_eval:
        frontier_metrics = {
            "status": "SKIPPED_IN_FAVOR_OF_POLICY_ROLLOUT",
            "state_groups": len(dev_frontier_groups),
        }
        candidate_metrics = {
            "status": "SKIPPED_IN_FAVOR_OF_POLICY_ROLLOUT",
            "question_groups": len(dev_candidate_groups),
        }
    else:
        frontier_metrics = (
            evaluate_frontier(model, dev_frontier_groups, dev_frontier_loader, device)
            if args.lambda_f > 0
            else {
                "status": "NOT_EVALUATED_WITHOUT_FRONTIER_LOSS",
                "state_groups": len(dev_frontier_groups),
            }
        )
        candidate_metrics = evaluate_candidates(
            model, dev_candidate_groups, dev_candidate_loader, device
        )
    summary = {
        "verdict": "FPDKG_V2_METAQA_JOINT_TRAINING_SMOKE_COMPLETE",
        "scope": "candidate-pool ranking and teacher-supported frontier states; not final policy rollout",
        "model_name": args.model_name,
        "trainable_parameters": model.trainable_parameter_count(),
        "device": str(device),
        "seed": args.seed,
        "max_steps": args.max_steps,
        "frontier_sampling_unit": "question",
        "frontier_training_questions": len(train_frontier_questions),
        "posterior_training_questions": len(posterior_groups),
        "answer_training_questions": len(answer_groups),
        "candidate_sampling_unit": "question_within_each_eligible_objective_subset",
        "static_dev_eval_skipped": bool(args.skip_static_dev_eval),
        "lambdas": {
            "frontier": args.lambda_f,
            "candidate_posterior": args.lambda_p,
            "answer": args.lambda_a,
        },
        "first_loss": loss_history[0],
        "last_loss": loss_history[-1],
        "dev_frontier": frontier_metrics,
        "dev_candidate_pool_ranking": candidate_metrics,
        "elapsed_s": time.time() - started,
        "paper_status": "SMOKE_ONLY_NOT_PAPER_RESULT",
    }
    (out / "metaqa_joint_training_smoke_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out / "training_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
