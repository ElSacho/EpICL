"""The weights, read from a local folder or downloaded once from the Hugging Face Hub at a pinned revision:

    kumo-small.safetensors, kumo-large.safetensors   Kumo-Tabular's regressors (S, L) as released by NVIDIA, unchanged
    <model>/config.json, <model>/model.safetensors   each EpICL model's retrained tail and settings, <model> in MODELS
                                                     or AMORTISED
"""
from __future__ import annotations

import json
import os
from pathlib import Path

REPO_ID = "PotoSacho/epicl"    # the Hub repository of the weights
REVISION = "v1.1.0"
MODELS = {("large", False): "epicl-large", ("small", False): "epicl-small",
          ("large", True): "epicl-lat-large", ("small", True): "epicl-lat-small"}
AMORTISED = {"large": "epicl-amort-large", "small": "epicl-amort-small"}      # the amortised copulas of KumoEpiRegressor


def resolve(name: str, size: str, weights: str | None = None) -> Path:
    """The folder holding the files of model ``name``: ``weights`` itself if it is a folder, else the Hub repository
    ``weights`` (default REPO_ID at REVISION), of which only these files are downloaded, to the Hugging Face cache.
    Without ``weights``, the environment variable EPICL_WEIGHTS (a folder or a repository) is read first."""
    weights = weights or os.environ.get("EPICL_WEIGHTS")
    if weights is not None and Path(weights).is_dir():
        return Path(weights)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(weights or REPO_ID, revision=None if weights else REVISION,
                                  allow_patterns=[f"kumo-{size}.safetensors", f"{name}/*"]))


def load(folder: Path, name: str, size: str) -> tuple[dict, dict, dict]:
    """(config, the Kumo trunk's state, the EpICL tail's state)."""
    from safetensors.torch import load_file
    config = json.loads((folder / name / "config.json").read_text())
    assert config["size"] == size, (name, config["size"], size)
    return config, load_file(folder / f"kumo-{size}.safetensors"), load_file(folder / name / "model.safetensors")
