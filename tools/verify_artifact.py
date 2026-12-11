#!/usr/bin/env python3
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
IGNORED_NAMES = {".git", ".venv", "__pycache__", ".pytest_cache"}
FORBIDDEN_TEXT = {
    "/home/": "absolute Linux home path",
    "/Users/": "absolute macOS home path",
    "BEGIN PRIVATE KEY": "private key",
    "BEGIN OPENSSH PRIVATE KEY": "SSH private key",
}
SECRET_PATTERNS = [
    re.compile(r"-----BEGIN (?:RSA |EC |DSA |ENCRYPTED |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"(?i)[A-Z]:[\\/]+(?:Users|Documents and Settings)[\\/]+[^\s\"']+"),
    re.compile(r"https?://[^/\s:@]+:[^/\s@]+@"),
]


def files() -> list[Path]:
    return [
        path
        for path in ROOT.rglob("*")
        if path.is_file() and not any(part in IGNORED_NAMES for part in path.parts)
    ]


def module_names(python_files: list[Path]) -> set[str]:
    names: set[str] = set()
    src = ROOT / "src"
    for path in python_files:
        if not path.is_relative_to(src):
            continue
        relative = path.relative_to(src)
        parts = list(relative.with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        if parts:
            names.add(".".join(parts))
    return names


def import_errors(python_files: list[Path]) -> list[str]:
    known = module_names(python_files)
    errors: list[str] = []
    for path in python_files:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if node.module.startswith("experiment_tools"):
                    if not any(
                        node.module == name or name.startswith(node.module + ".")
                        for name in known
                    ):
                        errors.append(f"{path.relative_to(ROOT)}: unresolved {node.module}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if "." not in alias.name and (path.parent / f"{alias.name}.py").exists():
                        continue
                    if alias.name.startswith("experiment_tools") and not any(
                        alias.name == name or name.startswith(alias.name + ".")
                        for name in known
                    ):
                        errors.append(f"{path.relative_to(ROOT)}: unresolved {alias.name}")
    return errors


def main() -> int:
    all_files = files()
    python_files = [path for path in all_files if path.suffix == ".py"]
    json_files = [path for path in all_files if path.suffix == ".json"]
    errors: list[str] = []

    for path in python_files:
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except Exception as exc:
            errors.append(f"invalid Python {path.relative_to(ROOT)}: {exc}")
    for path in json_files:
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"invalid JSON {path.relative_to(ROOT)}: {exc}")

    errors.extend(import_errors(python_files))
    for path in all_files:
        if ((path.name == ".env" or path.name.startswith(".env.")) and path.name != ".env.example") or path.name in {"id_rsa", "id_ed25519", "model_config.local.json"}:
            errors.append(f"{path.relative_to(ROOT)}: private local configuration/key file")
        if path.resolve() == Path(__file__).resolve():
            continue
        if path.suffix.lower() in {".zip", ".gz", ".pt", ".bin", ".safetensors"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for needle, description in FORBIDDEN_TEXT.items():
            if needle in text:
                errors.append(f"{path.relative_to(ROOT)}: {description}")
        for pattern in SECRET_PATTERNS:
            if pattern.search(text):
                errors.append(f"{path.relative_to(ROOT)}: possible credential")

    summary = {
        "files": len(all_files),
        "python_files": len(python_files),
        "json_files": len(json_files),
        "errors": len(errors),
    }
    print(json.dumps(summary, indent=2))
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
