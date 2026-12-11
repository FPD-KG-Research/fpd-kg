from __future__ import annotations

import argparse
import json
import math
import re
import time
import urllib.request
from pathlib import Path
from typing import Any
from collections import defaultdict

from experiment_tools.darekg_fpd.fpd_common import ensure_dir, read_jsonl, sha256_text, write_json, write_jsonl, write_tsv
from experiment_tools.darekg_fpd.model_config import (
    env_key_for_model,
    estimate_cost,
    fetch_available_models,
    pick_model_cfg,
)


SCORE_PROTOCOL = "fpd-path-scalar-v3"


def valid_scalar_score(value: Any) -> float | None:
    """Accept a finite JSON number in [0, 1]; never repair malformed scores."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) and 0.0 <= value <= 1.0 else None


def score_cache_key(model_name: str, question: str, path_text: str, api_base: str = "") -> str:
    payload = {"protocol": SCORE_PROTOCOL, "model": model_name,
               "api_base": api_base.rstrip("/"), "question": question,
               "evidence": sanitize_path_evidence(path_text)}
    return sha256_text(json.dumps(payload, ensure_ascii=False, sort_keys=True))


def sanitize_path_evidence(path_text: str) -> str:
    text = re.sub(r";\s*ANS\s*:\s*.*$", "", str(path_text), flags=re.IGNORECASE)
    return text.strip()


def build_messages(question: str, path_text: str) -> list[dict[str, str]]:
    evidence = sanitize_path_evidence(path_text)
    return [
        {
            "role": "system",
            "content": "You score whether a knowledge-graph path semantically aligns with the question. Do not answer the question. Return JSON only.",
        },
        {
            "role": "user",
            "content": (
                "Question:\n"
                f"{question}\n\n"
                "Path evidence, with endpoint names removed when available:\n"
                f"{evidence}\n\n"
                "Return {\"score\": number between 0 and 1, \"reason\": short string}. "
                "Score semantic alignment of relations/path with the question, not answer correctness."
            ),
        },
    ]


def build_batch_messages(items: list[dict[str, Any]]) -> list[dict[str, str]]:
    packed = []
    for item in items:
        packed.append(
            {
                "id": item["request_id"],
                "question": str(item["question"]),
                "path_evidence": sanitize_path_evidence(str(item["path_text"])),
            }
        )
    return [
        {
            "role": "system",
            "content": (
                "You score whether each knowledge-graph path semantically aligns with its question. "
                "Do not answer any question. Score relation/path semantics only. Return JSON only."
            ),
        },
        {
            "role": "user",
            "content": (
                "For each item, return a score in [0, 1] and a very short reason. "
                "Endpoint names may be masked or generic, so focus on the relation/path semantics.\n\n"
                f"Items:\n{json.dumps(packed, ensure_ascii=False)}\n\n"
                "Return {\"scores\":[{\"id\":...,\"score\":...,\"reason\":...}, ...]} with exactly one score per id."
            ),
        },
    ]


def estimate_model_cost(model_cfg: dict[str, Any], prompt_tokens: int, completion_tokens: int) -> float | None:
    return estimate_cost(model_cfg, prompt_tokens, completion_tokens)


def call_score(model_cfg: dict[str, Any], api_key: str, messages: list[dict[str, str]]) -> tuple[float | None, dict[str, Any]]:
    url = model_cfg["api_base"].rstrip("/") + "/chat/completions"
    schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "fpd_path_alignment_score",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"score": {"type": "number"}, "reason": {"type": "string"}},
                "required": ["score", "reason"],
                "additionalProperties": False,
            },
        },
    }
    payload = {
        "model": model_cfg["model_name"],
        "messages": messages,
        "temperature": 0,
        "max_tokens": 160,
        "response_format": schema,
    }
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), method="POST")
    req.add_header("Authorization", f"Bearer {api_key}")
    req.add_header("Content-Type", "application/json")
    start = time.time()
    try:
        with urllib.request.urlopen(req, timeout=model_cfg.get("timeout", 60)) as resp:
            body = json.loads(resp.read().decode("utf-8", "replace"))
        latency_ms = int((time.time() - start) * 1000)
        content = body["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        usage = body.get("usage") or {}
        cost = estimate_model_cost(model_cfg, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)))
        score = valid_scalar_score(parsed.get("score"))
        if score is None:
            raise ValueError("Invalid scalar score")
        return score, {
            "ok": True,
            "latency_ms": latency_ms,
            "usage": usage,
            "cost": cost,
            "reason": parsed.get("reason", ""),
        }
    except Exception as exc:
        return None, {"ok": False, "error": repr(exc), "latency_ms": int((time.time() - start) * 1000)}


def call_batch_score(
    model_cfg: dict[str, Any],
    api_key: str,
    batch_items: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    url = model_cfg["api_base"].rstrip("/") + "/chat/completions"
    schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "fpd_path_alignment_scores",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "scores": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "score": {"type": "number"},
                                "reason": {"type": "string"},
                            },
                            "required": ["id", "score", "reason"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["scores"],
                "additionalProperties": False,
            },
        },
    }
    payload = {
        "model": model_cfg["model_name"],
        "messages": build_batch_messages(batch_items),
        "temperature": 0,
        "max_tokens": max(int(model_cfg.get("max_tokens", 400)), min(1200, 90 * max(1, len(batch_items)))),
        "response_format": schema,
    }
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), method="POST")
    req.add_header("Authorization", f"Bearer {api_key}")
    req.add_header("Content-Type", "application/json")
    start = time.time()
    try:
        with urllib.request.urlopen(req, timeout=model_cfg.get("timeout", 60)) as resp:
            body = json.loads(resp.read().decode("utf-8", "replace"))
        latency_ms = int((time.time() - start) * 1000)
        content = body["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        usage = body.get("usage") or {}
        cost = estimate_model_cost(model_cfg, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)))
        out: dict[str, dict[str, Any]] = {}
        expected = {item["request_id"] for item in batch_items}
        seen: set[str] = set()
        for score_row in parsed["scores"]:
            rid = score_row.get("id")
            if rid not in expected or rid in seen:
                raise ValueError("Unexpected or duplicate score id")
            seen.add(rid)
            score = valid_scalar_score(score_row.get("score"))
            if score is not None:
                out[rid] = {"score": score, "reason": str(score_row.get("reason", ""))}
        missing = [item["request_id"] for item in batch_items if item["request_id"] not in out]
        return out, {
            "ok": not missing,
            "latency_ms": latency_ms,
            "usage": usage,
            "cost": cost,
            "missing_ids": missing,
            "returned_count": len(out),
            "batch_size": len(batch_items),
        }
    except Exception as exc:
        return {}, {
            "ok": False,
            "error": repr(exc),
            "latency_ms": int((time.time() - start) * 1000),
            "batch_size": len(batch_items),
        }


def score_train_paths(
    trajectory_jsonl: Path,
    output_jsonl: Path,
    cost_tsv: Path,
    model_name: str = "gpt-4o",
    limit: int | None = None,
    batch_size: int = 1,
    selection: str = "sequential",
    max_per_qid: int | None = None,
    failure_policy: str = "error",
    max_retries: int = 5,
    retry_backoff_s: float = 2.0,
) -> dict[str, Any]:
    if failure_policy not in {"error", "skip"}:
        raise ValueError("LLM supervision permits only error or skip; use the heuristic ablation separately")
    if batch_size < 1 or (limit is not None and limit < 0):
        raise ValueError("batch_size must be positive and limit nonnegative")
    ensure_dir(output_jsonl.parent)
    model_cfg = pick_model_cfg(model_name)
    api_key = env_key_for_model(model_cfg)
    if not api_key:
        raise RuntimeError(f"missing API key env var: {model_cfg['api_key_env_var']}")
    available = fetch_available_models(model_cfg["api_base"], api_key)
    if model_name not in available:
        raise RuntimeError(f"model not available: {model_name}")

    cache: dict[str, dict[str, Any]] = {}
    if output_jsonl.exists():
        for row in read_jsonl(output_jsonl):
            if (row.get("protocol") == SCORE_PROTOCOL
                    and valid_scalar_score(row.get("llm_semantic_score")) is not None
                    and not row.get("fallback_to_heuristic", False)):
                if row.get("api_base", "").rstrip("/") != model_cfg["api_base"].rstrip("/"):
                    raise ValueError("Score cache endpoint differs from the selected teacher endpoint")
                if row.get("model") != model_name:
                    raise ValueError("Score cache must contain one frozen teacher model")
                key = str(row["cache_key"])
                if key in cache and cache[key]["llm_semantic_score"] != row["llm_semantic_score"]:
                    raise ValueError("Conflicting scores for one cached canonical unit")
                cache[key] = row
    out_rows = list(cache.values())
    previous_cost_rows: list[dict[str, Any]] = []
    if cost_tsv.exists():
        lines = cost_tsv.read_text(encoding="utf-8").splitlines()
        if len(lines) > 1:
            headers = lines[0].split("\t")
            for line in lines[1:]:
                parts = line.split("\t")
                previous_cost_rows.append({k: parts[idx] if idx < len(parts) else "" for idx, k in enumerate(headers)})
    cost_rows: list[dict[str, Any]] = list(previous_cost_rows)
    calls = 0
    batch_id = len({row.get("batch_id") for row in previous_cost_rows if row.get("batch_id")})
    pending: list[dict[str, Any]] = []
    scored_new = 0
    retry_attempts = 0

    def flush() -> None:
        nonlocal calls, batch_id, scored_new, out_rows, cost_rows, retry_attempts
        if not pending:
            return
        current = list(pending)
        pending.clear()
        scores: dict[str, dict[str, Any]] = {}
        remaining = list(current)
        attempt_metas: list[dict[str, Any]] = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_latency_ms = 0
        total_cost = 0.0
        saw_cost = False

        for attempt in range(max(0, max_retries) + 1):
            if len(remaining) == 1 and batch_size <= 1:
                item = remaining[0]
                score, attempt_meta = call_score(model_cfg, api_key, item["messages"])
                attempt_scores = (
                    {item["request_id"]: {"score": score, "reason": attempt_meta.get("reason", "")}}
                    if score is not None
                    else {}
                )
            else:
                attempt_scores, attempt_meta = call_batch_score(model_cfg, api_key, remaining)
            calls += 1
            scores.update(attempt_scores)
            attempt_metas.append(attempt_meta)

            usage = attempt_meta.get("usage") or {}
            total_prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
            total_completion_tokens += int(usage.get("completion_tokens", 0) or 0)
            total_latency_ms += int(attempt_meta.get("latency_ms", 0) or 0)
            attempt_cost = attempt_meta.get("cost")
            if attempt_cost is not None:
                total_cost += float(attempt_cost)
                saw_cost = True

            remaining = [item for item in remaining if item["request_id"] not in scores]
            if not remaining or attempt >= max(0, max_retries):
                break

            retry_attempts += 1
            delay_s = min(60.0, max(0.0, retry_backoff_s) * (2**attempt))
            error_text = str(attempt_meta.get("error") or "incomplete batch response")
            print(
                "LLM scoring retry "
                f"{attempt + 1}/{max_retries}: missing={len(remaining)}, "
                f"delay_s={delay_s:.1f}, error={error_text}",
                flush=True,
            )
            time.sleep(delay_s)

        last_meta = attempt_metas[-1] if attempt_metas else {}
        meta = {
            "ok": not remaining,
            "attempt_count": len(attempt_metas),
            "retry_attempts": max(0, len(attempt_metas) - 1),
            "latency_ms": total_latency_ms,
            "usage": {
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
            },
            "cost": total_cost if saw_cost else None,
            "missing_ids": [item["request_id"] for item in remaining],
            "returned_count": len(scores),
            "batch_size": len(current),
        }
        if last_meta.get("error"):
            meta["last_error"] = last_meta["error"]
        batch_id += 1
        usage = meta.get("usage") or {}
        total_cost = meta.get("cost")
        cost_share = (float(total_cost) / max(1, len(current))) if total_cost is not None else ""
        for item in current:
            scored = scores.get(item["request_id"])
            fallback = scored is None
            if fallback and failure_policy == "error":
                raise RuntimeError(
                    "LLM trajectory scoring failed under strict policy: "
                    f"qid={item['qid']}, trajectory_id={item['trajectory_id']}, meta={meta}"
                )
            if fallback and failure_policy == "skip":
                continue
            score_value = item["heuristic_alignment_score"] if fallback else scored["score"]
            row_meta = dict(meta)
            row_meta["reason"] = "" if fallback else scored.get("reason", "")
            row_meta["cost_share"] = cost_share
            row = {
                "protocol": SCORE_PROTOCOL,
                "api_base": model_cfg["api_base"].rstrip("/"),
                "cache_key": item["cache_key"],
                "trajectory_id": item["trajectory_id"],
                "qid": item["qid"],
                "model": model_name,
                "llm_semantic_score": score_value,
                "fallback_to_heuristic": fallback,
                "meta": row_meta,
            }
            cache[item["cache_key"]] = row
            out_rows.append(row)
            scored_new += 1
            cost_rows.append(
                {
                    "batch_id": batch_id,
                    "qid": item["qid"],
                    "trajectory_id": item["trajectory_id"],
                    "ok": row_meta.get("ok"),
                    "fallback_to_heuristic": fallback,
                    "cost": cost_share,
                    "batch_cost": total_cost if total_cost is not None else "",
                    "prompt_tokens": usage.get("prompt_tokens", ""),
                    "completion_tokens": usage.get("completion_tokens", ""),
                    "latency_ms": row_meta.get("latency_ms"),
                    "batch_size": len(current),
                }
            )
        write_jsonl(output_jsonl, out_rows)
        write_tsv(cost_tsv, cost_rows)

    candidate_by_key: dict[str, dict[str, Any]] = {}
    for traj in read_jsonl(trajectory_jsonl):
        if not traj.get("successful"):
            continue
        key = score_cache_key(model_name, str(traj.get("question")), str(traj.get("path_text")), model_cfg["api_base"])
        if key in cache or key in candidate_by_key:
            continue
        candidate_by_key[key] = {
            "request_id": f"p{len(pending)}_{sha256_text(str(traj['trajectory_id']))[:10]}",
            "cache_key": key,
            "trajectory_id": traj["trajectory_id"],
            "qid": traj["qid"],
            "question": traj.get("question"),
            "path_text": traj.get("path_text"),
            "heuristic_alignment_score": float(traj.get("heuristic_alignment_score", 0.0)),
            "messages": build_messages(str(traj.get("question")), str(traj.get("path_text"))),
        }
    candidate_items = list(candidate_by_key.values())

    if selection == "qid_round_robin":
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in candidate_items:
            grouped[str(item["qid"])].append(item)
        for qid in grouped:
            grouped[qid].sort(key=lambda item: (-float(item["heuristic_alignment_score"]), str(item["trajectory_id"])))
            if max_per_qid is not None:
                grouped[qid] = grouped[qid][: max(0, max_per_qid)]
        ordered: list[dict[str, Any]] = []
        qids = sorted(grouped)
        depth = 0
        while True:
            added = 0
            for qid in qids:
                rows = grouped[qid]
                if depth < len(rows):
                    ordered.append(rows[depth])
                    added += 1
            if added == 0:
                break
            depth += 1
        candidate_items = ordered
    elif selection == "heuristic_desc":
        candidate_items.sort(key=lambda item: (-float(item["heuristic_alignment_score"]), str(item["qid"]), str(item["trajectory_id"])))
        if max_per_qid is not None:
            kept: list[dict[str, Any]] = []
            counts: dict[str, int] = defaultdict(int)
            for item in candidate_items:
                qid = str(item["qid"])
                if counts[qid] >= max_per_qid:
                    continue
                counts[qid] += 1
                kept.append(item)
            candidate_items = kept
    elif selection != "sequential":
        raise ValueError(f"unknown selection: {selection}")

    if max_per_qid is not None:
        counts: dict[str, int] = defaultdict(int)
        capped = []
        for item in candidate_items:
            qid = str(item["qid"])
            if counts[qid] < max(0, max_per_qid):
                capped.append(item)
                counts[qid] += 1
        candidate_items = capped
    if limit is not None:
        candidate_items = candidate_items[:limit]
    for idx, item in enumerate(candidate_items):
        item["request_id"] = f"p{idx % max(1, batch_size)}_{sha256_text(str(item['trajectory_id']))[:10]}"
        pending.append(item)
        if len(pending) >= max(1, batch_size):
            flush()
    flush()
    write_tsv(cost_tsv, cost_rows)
    return {
        "scored_rows": len(out_rows),
        "new_scored_paths": scored_new,
        "new_api_calls": calls,
        "batch_size": batch_size,
        "selection": selection,
        "max_per_qid": max_per_qid,
        "failure_policy": failure_policy,
        "max_retries": max_retries,
        "retry_backoff_s": retry_backoff_s,
        "new_retry_attempts": retry_attempts,
        "output_jsonl": str(output_jsonl),
        "cost_tsv": str(cost_tsv),
    }


def apply_scores_to_trajectories(trajectory_jsonl: Path, scores_jsonl: Path, output_jsonl: Path) -> dict[str, Any]:
    by_key: dict[str, dict[str, Any]] = {}
    if scores_jsonl.exists():
        for row in read_jsonl(scores_jsonl):
            if (row.get("protocol") == SCORE_PROTOCOL
                    and valid_scalar_score(row.get("llm_semantic_score")) is not None
                    and not row.get("fallback_to_heuristic", False)):
                key = str(row["cache_key"])
                if key in by_key and (by_key[key]["llm_semantic_score"] != row["llm_semantic_score"]
                                      or by_key[key]["model"] != row["model"]):
                    raise ValueError("Conflicting scores for one cached canonical unit")
                by_key[key] = row
    models = {str(row["model"]) for row in by_key.values()}
    if len(models) > 1:
        raise ValueError("Use one frozen teacher model per score cache")
    model = next(iter(models), "")
    endpoints = {str(row.get("api_base", "")) for row in by_key.values()}
    if len(endpoints) > 1:
        raise ValueError("Use one teacher endpoint per score cache")
    endpoint = next(iter(endpoints), "")
    out_rows: list[dict[str, Any]] = []
    applied = 0
    fallback = 0
    for original in read_jsonl(trajectory_jsonl):
        traj = dict(original)
        key = score_cache_key(model, str(traj.get("question")), str(traj.get("path_text")), endpoint)
        scored = by_key.get(key) if traj.get("successful") else None
        if scored:
            traj["llm_semantic_score"] = scored["llm_semantic_score"]
            traj["llm_score_model"] = scored["model"]
            traj["llm_score_fallback_to_heuristic"] = False
            applied += 1
        else:
            traj["llm_semantic_score"] = None
            traj["llm_score_model"] = None
            traj["llm_score_fallback_to_heuristic"] = True
            fallback += 1
        out_rows.append(traj)
    write_jsonl(output_jsonl, out_rows)
    summary = {
        "trajectory_jsonl": str(trajectory_jsonl),
        "scores_jsonl": str(scores_jsonl),
        "output_jsonl": str(output_jsonl),
        "trajectory_count": len(out_rows),
        "llm_score_applied_count": applied,
        "unscored_count": fallback,
    }
    write_json(output_jsonl.with_suffix(".summary.json"), summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory-jsonl", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--cost-tsv", required=True)
    parser.add_argument("--model-name", default="gpt-4o")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--selection", default="sequential", choices=["sequential", "qid_round_robin", "heuristic_desc"])
    parser.add_argument("--max-per-qid", type=int, default=None)
    parser.add_argument(
        "--failure-policy",
        choices=["error", "skip"],
        default="error",
        help="Strict runs must not silently replace failed LLM scores with heuristic values.",
    )
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--retry-backoff-s", type=float, default=2.0)
    parser.add_argument("--augmented-trajectory-jsonl", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = score_train_paths(
        Path(args.trajectory_jsonl),
        Path(args.output_jsonl),
        Path(args.cost_tsv),
        args.model_name,
        args.limit,
        args.batch_size,
        args.selection,
        args.max_per_qid,
        args.failure_policy,
        args.max_retries,
        args.retry_backoff_s,
    )
    if args.augmented_trajectory_jsonl:
        summary["augmentation"] = apply_scores_to_trajectories(Path(args.trajectory_jsonl), Path(args.output_jsonl), Path(args.augmented_trajectory_jsonl))
    print(summary)


if __name__ == "__main__":
    main()
