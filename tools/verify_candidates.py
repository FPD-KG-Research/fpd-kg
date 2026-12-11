"""Calibrate on dev, then optionally verify existing student candidates.

Input JSONL: {qid, question, candidates: [{candidate_id, ...}], scores: [...]}.
Candidates and scores must come from the frozen student, never teacher targets.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment_tools.darekg_fpd.fpd_common import read_jsonl, write_jsonl
from experiment_tools.darekg_fpd.fpd_low_api_verifier import (
    api_verifier, calibrate_margin_threshold, select_with_verifier,
)
from experiment_tools.darekg_fpd.model_config import (
    env_key_for_model, pick_model_cfg,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    calibrate = sub.add_parser("calibrate")
    calibrate.add_argument("--dev-predictions", type=Path, required=True)
    calibrate.add_argument("--budget", type=float, required=True)
    calibrate.add_argument("--output", type=Path, required=True)
    select = sub.add_parser("select")
    select.add_argument("--predictions", type=Path, required=True)
    select.add_argument("--calibration", type=Path)
    select.add_argument("--output", type=Path, required=True)
    select.add_argument("--top-k", type=int, default=5)
    select.add_argument("--enable-api", action="store_true")
    select.add_argument("--model-name", default="gpt-4o")
    args = parser.parse_args()
    if args.command == "calibrate":
        rows = read_jsonl(args.dev_predictions)
        threshold = calibrate_margin_threshold([row["scores"] for row in rows], args.budget)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"split": "dev", "threshold": threshold, "budget": args.budget, "questions": len(rows)}, indent=2) + "\n", encoding="utf-8")
        return
    callback = lambda _: None
    threshold = -1.0
    if args.enable_api:
        if args.calibration is None:
            parser.error("--enable-api requires a saved development calibration")
        calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
        if calibration.get("split") != "dev":
            parser.error("Expected development calibration")
        threshold = float(calibration["threshold"])
        cfg = pick_model_cfg(args.model_name)
        key = env_key_for_model(cfg)
        if not key:
            parser.error("Configured API-key environment variable is unset")
        callback = api_verifier(cfg, key)
    results = []
    for row in read_jsonl(args.predictions):
        result = select_with_verifier(row["question"], row["candidates"], row["scores"], threshold=threshold, top_k=args.top_k, verifier=callback)
        results.append({"qid": row["qid"], **result})
    write_jsonl(args.output, results)


if __name__ == "__main__":
    main()
