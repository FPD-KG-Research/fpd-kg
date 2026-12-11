from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

from .student_model import FPDKGStudent


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-rows", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-name", default="bert-base-uncased")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--expected-questions", type=int, required=True)
    parser.add_argument("--split", required=True)
    args = parser.parse_args()

    rows = read_jsonl(args.candidate_rows)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=True)
    model = FPDKGStudent(args.model_name, local_files_only=True)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    scores = []
    started = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            encoded = tokenizer(
                [str(row["question"]) for row in batch],
                [str(row["candidate_text"]) for row in batch],
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            logits = model(head="candidate", **encoded)
            scores.extend(float(value) for value in logits.detach().cpu())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    grouped: dict[str, list[tuple[dict[str, Any], float]]] = defaultdict(list)
    for row, score in zip(rows, scores):
        grouped[str(row["qid"])].append((row, score))

    h1 = h3 = h10 = mrr = visible = 0.0
    predictions = []
    for qid, items in sorted(grouped.items()):
        ranked = sorted(items, key=lambda item: (-item[1], int(item[0].get("candidate_rank", 10**9))))
        gold_positions = [index for index, (row, _) in enumerate(ranked, start=1) if row.get("is_gold_answer", False)]
        best = min(gold_positions) if gold_positions else None
        if best is not None:
            visible += 1
            h1 += int(best <= 1)
            h3 += int(best <= 3)
            h10 += int(best <= 10)
            mrr += 1.0 / best
        predictions.append(
            {
                "qid": qid,
                "question": str(ranked[0][0]["question"]),
                "candidates": [
                    {"candidate_id": row["candidate_id"],
                     "candidate_answer": "; ".join(map(str, row.get("denotation", []))) or row["candidate_id"],
                     "candidate_answer_name_or_text": str(row.get("candidate_text", "")),
                     "path_evidence": str(row.get("candidate_text", ""))}
                    for row, _ in ranked],
                "scores": [score for _, score in ranked],
                "ranked_candidates": [
                    {"candidate_id": row["candidate_id"], "score": score, "is_gold_answer": bool(row.get("is_gold_answer", False))}
                    for row, score in ranked[:10]
                ],
            }
        )

    n = args.expected_questions
    if n <= 0 or n < len(grouped):
        raise ValueError("expected-questions must be positive and at least the observed question count")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / f"{args.split}_predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row in predictions:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    metrics = {
        "labels_available": bool(rows) and all("is_gold_answer" in row for row in rows),
        "split": args.split,
        "expected_questions": n,
        "questions_with_candidates": len(grouped),
        "missing_candidate_questions": n - len(grouped),
        "H@1": h1 / n,
        "H@3": h3 / n,
        "H@10": h10 / n,
        "MRR": mrr / n,
        "Candidate Visibility": visible / n,
        "Conditional H@1": h1 / max(1.0, visible),
        "score_only_elapsed_s": elapsed,
        "score_only_latency_s_per_expected_question": elapsed / n,
        "API_calls_per_query": 0.0,
        "trainable_parameters": model.trainable_parameter_count(),
    }
    if not metrics["labels_available"]:
        for key in ("H@1", "H@3", "H@10", "MRR", "Candidate Visibility", "Conditional H@1"):
            metrics[key] = None
    write_json(args.output_dir / f"{args.split}_metrics.json", metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
