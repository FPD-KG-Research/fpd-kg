"""Model configuration shared by offline scoring and optional verification."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
import urllib.request


def read_model_config() -> list[dict[str, Any]]:
    path = Path(os.environ.get(
        "FPDKG_MODEL_CONFIG", str(Path(__file__).with_name("model_config.example.json")),
    ))
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)["models"]


def env_key_for_model(model_cfg: dict[str, Any]) -> str | None:
    return os.environ.get(model_cfg["api_key_env_var"])


def pick_model_cfg(model_name: str) -> dict[str, Any]:
    for cfg in read_model_config():
        if cfg["model_name"] == model_name:
            return cfg
    raise ValueError(f"Missing model config for {model_name}")


def fetch_available_models(api_base: str, api_key: str) -> list[str]:
    req = urllib.request.Request(api_base.rstrip("/") + "/models", method="GET")
    req.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8", "replace"))
    return [item.get("id") for item in payload.get("data", [])]


def estimate_cost(cost_cfg: dict[str, Any], prompt_tokens: int, completion_tokens: int) -> float | None:
    pin = cost_cfg.get("cost_per_input_mtok")
    pout = cost_cfg.get("cost_per_output_mtok")
    if pin is None or pout is None:
        return None
    return round((prompt_tokens / 1_000_000.0) * float(pin) + (completion_tokens / 1_000_000.0) * float(pout), 8)
