from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .propagation import normalized_edges, propagate


def load_herp_view(
    dataset: str,
    num_nodes: int,
    feature_dim: int,
    root: str | Path = "/home/lmr/TAMG/SFAR-code/LLMs",
    llm_model: str = "ChatGPT3.5",
    lm_model: str = "bert-large-uncased",
    scale: float = 1.0,
) -> torch.Tensor:
    root = Path(root)
    origin = _load_memmap(root / "Origin" / f"{lm_model}.emb", num_nodes, feature_dim)
    expert = _load_memmap(root / llm_model / f"{lm_model}.emb", num_nodes, feature_dim)
    return origin + scale * expert


def contextualize(
    features: torch.Tensor,
    edge_index: torch.Tensor | None = None,
    dataset_edge_context=None,
    mode: str = "two-hop",
    weights: list[float] | None = None,
) -> torch.Tensor:
    if edge_index is None:
        return F.normalize(features.float(), dim=1, eps=1e-12)
    mode = mode.lower().replace("_", "-")
    if mode in {"none", "off"}:
        return features.float()
    if weights is None:
        weights = [0.6, 0.4] if mode in {"one-hop", "1-hop"} else [0.5, 0.3, 0.2]
    edges, w = normalized_edges(edge_index.to(features.device), features.size(0), self_loops=True)
    out = weights[0] * features.float()
    h1 = propagate(features.float(), edges, w)
    out = out + weights[1] * h1
    if len(weights) > 2:
        out = out + weights[2] * propagate(h1, edges, w)
    return F.normalize(out, dim=1, eps=1e-12)


def _load_memmap(path: Path, num_nodes: int, feature_dim: int) -> torch.Tensor:
    if not path.exists():
        raise FileNotFoundError(path)
    values = np.memmap(path, mode="r", dtype=np.float16)
    target_size = num_nodes * feature_dim
    factor = int(values.size // target_size)
    if factor <= 0:
        raise ValueError(f"{path} is too small for ({num_nodes}, {feature_dim}).")
    arr = np.asarray(values[: factor * target_size], dtype=np.float32)
    arr = arr.reshape(target_size, factor).mean(axis=1)
    return torch.from_numpy(arr.reshape(num_nodes, feature_dim)).float()
