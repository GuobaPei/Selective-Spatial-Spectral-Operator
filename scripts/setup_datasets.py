#!/usr/bin/env python3
"""
Generate or update ``configs/datasets.yaml`` from command-line arguments.

This is a small convenience for users who would rather not edit YAML by hand.
Existing values are preserved unless overridden on the command line, so the
script can be re-run to update individual paths.

Example
-------
    python scripts/setup_datasets.py \
        --cave-train /data/CAVE/Train \
        --cave-test  /data/CAVE/Test \
        --harvard-train /data/Harvard/Train \
        --harvard-test  /data/Harvard/Test \
        --chikusei-train /data/Chikusei/train_Chikusei.h5 \
        --chikusei-test  /data/Chikusei/test_Chikusei.h5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "datasets.yaml"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Write dataset paths to configs/datasets.yaml.",
    )
    p.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="Output YAML path (default: configs/datasets.yaml).",
    )
    # CAVE
    p.add_argument("--cave-train", help="CAVE training data root.")
    p.add_argument("--cave-test", help="CAVE test data root.")
    # Harvard
    p.add_argument("--harvard-train", help="Harvard training data root.")
    p.add_argument("--harvard-test", help="Harvard test data root.")
    # Chikusei
    p.add_argument("--chikusei-train", help="Chikusei training .h5 path.")
    p.add_argument("--chikusei-test", help="Chikusei test .h5 path.")
    return p.parse_args()


def _load_existing(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise SystemExit(
            f"error: existing config at {path} must be a mapping at the top level"
        )
    return data


def _merge(cfg: Dict[str, Any], section: str, **fields: Any) -> None:
    """Update ``cfg[section]`` with the non-None ``fields``."""
    if not any(v is not None for v in fields.values()):
        return
    sub = cfg.setdefault(section, {})
    if not isinstance(sub, dict):
        raise SystemExit(
            f"error: existing config section '{section}' must be a mapping"
        )
    for key, value in fields.items():
        if value is None:
            continue
        sub[key] = value


def main() -> int:
    args = parse_args()

    out_path = Path(args.config).expanduser()
    if not out_path.is_absolute():
        out_path = (PROJECT_ROOT / out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = _load_existing(out_path)

    _merge(cfg, "cave", train_root=args.cave_train, test_root=args.cave_test)
    _merge(cfg, "harvard", train_root=args.harvard_train, test_root=args.harvard_test)
    _merge(cfg, "chikusei", train_h5=args.chikusei_train, test_h5=args.chikusei_test)

    if not cfg:
        print(
            "warning: no dataset paths supplied; nothing to write.",
            file=sys.stderr,
        )
        return 0

    header = (
        "# Dataset root configuration for S3O\n"
        "#\n"
        "# Edit the paths below to point to your local dataset copies.\n"
        "# Relative paths are resolved against the project root.\n\n"
    )
    body = yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False)

    with out_path.open("w") as f:
        f.write(header)
        f.write(body)

    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
