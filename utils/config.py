"""
Dataset configuration helpers for S3O.

The training and evaluation entry points read dataset locations from a YAML
file (``configs/datasets.yaml`` by default). This module provides a tiny
wrapper around that file so callers can fetch a dataset root with a sensible
fallback when a key is missing.

Example
-------
    from utils.config import load_dataset_config, get_dataset_root

    cfg = load_dataset_config("configs/datasets.yaml")
    train_root = get_dataset_root(cfg, "cave", "train_root", "data/CAVE/Train")
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import yaml


# The project root is the parent of the ``utils`` package directory.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Default location of the dataset configuration file, resolved relative to
# the project root.
DEFAULT_DATASET_CONFIG: Path = PROJECT_ROOT / "configs" / "datasets.yaml"


PathLike = Union[str, os.PathLike]


def resolve_path(path: PathLike, root: Optional[PathLike] = None) -> Path:
    """
    Resolve ``path`` against ``root`` (or :data:`PROJECT_ROOT` by default).

    Absolute paths are returned unchanged. Relative paths are joined to the
    project root so that scripts can be invoked from any working directory
    without breaking dataset references.
    """
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    base = Path(root).expanduser() if root is not None else PROJECT_ROOT
    return (base / p).resolve()


def load_dataset_config(
    config_path: Optional[PathLike] = None,
) -> Mapping[str, Any]:
    """
    Load a dataset configuration YAML file.

    Parameters
    ----------
    config_path
        Path to the YAML file. ``None`` selects :data:`DEFAULT_DATASET_CONFIG`.

    Returns
    -------
    Mapping[str, Any]
        Parsed YAML content. An empty mapping is returned if the file does
        not exist; this lets callers rely on per-key defaults via
        :func:`get_dataset_root` when running on a fresh checkout.
    """
    cfg_path = Path(config_path) if config_path is not None else DEFAULT_DATASET_CONFIG
    cfg_path = cfg_path.expanduser()
    if not cfg_path.is_absolute():
        cfg_path = (PROJECT_ROOT / cfg_path).resolve()

    if not cfg_path.exists():
        return {}

    with cfg_path.open("r") as f:
        data = yaml.safe_load(f) or {}

    if not isinstance(data, Mapping):
        raise ValueError(
            f"Dataset config at {cfg_path} must be a mapping at the top level."
        )
    return data


def get_dataset_root(
    cfg: Mapping[str, Any],
    dataset: str,
    key: str,
    default: PathLike,
) -> Path:
    """
    Look up a dataset path from the loaded YAML, falling back to ``default``.

    Parameters
    ----------
    cfg
        Mapping returned by :func:`load_dataset_config`.
    dataset
        Top-level section, e.g. ``"cave"``, ``"harvard"``, ``"chikusei"``.
    key
        Field inside the dataset section, e.g. ``"train_root"``, ``"test_h5"``.
    default
        Path to use when ``cfg[dataset][key]`` is missing or ``None``. The
        default is also resolved against the project root if it is relative.

    Returns
    -------
    Path
        An absolute :class:`pathlib.Path`.
    """
    section = cfg.get(dataset) if isinstance(cfg, Mapping) else None
    value: Optional[PathLike] = None
    if isinstance(section, Mapping):
        value = section.get(key)
    if value in (None, ""):
        value = default
    return resolve_path(value)


__all__ = [
    "PROJECT_ROOT",
    "DEFAULT_DATASET_CONFIG",
    "resolve_path",
    "load_dataset_config",
    "get_dataset_root",
]
