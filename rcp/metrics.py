from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.cluster import KMeans


@torch.no_grad()
def continuous_fidelity(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    pred = pred.float()
    target = target.float()
    mse = F.mse_loss(pred, target).item()
    rmse = math.sqrt(mse)
    ss_res = ((target - pred) ** 2).sum()
    ss_tot = ((target - target.mean(dim=0, keepdim=True)) ** 2).sum().clamp_min(1e-12)
    cosine = F.cosine_similarity(pred, target, dim=1, eps=1e-12).mean().item()
    return {"MSE": mse, "RMSE": rmse, "R2": (1.0 - ss_res / ss_tot).item(), "Cosine": cosine}


@torch.no_grad()
def recall_at_k(pred: torch.Tensor, target: torch.Tensor, k: int) -> float:
    k = min(k, pred.size(1))
    topk = pred.topk(k, dim=1).indices
    rows = torch.arange(target.size(0), device=target.device).unsqueeze(1)
    hits = target[rows, topk].sum(dim=1)
    positives = target.sum(dim=1)
    valid = positives > 0
    return (hits[valid] / positives[valid].clamp_min(1)).mean().item() if valid.any() else 0.0


@torch.no_grad()
def precision_at_k(pred: torch.Tensor, target: torch.Tensor, k: int) -> float:
    k = min(k, pred.size(1))
    topk = pred.topk(k, dim=1).indices
    rows = torch.arange(target.size(0), device=target.device).unsqueeze(1)
    return (target[rows, topk].sum(dim=1) / k).mean().item()


@torch.no_grad()
def ndcg_at_k(pred: torch.Tensor, target: torch.Tensor, k: int) -> float:
    k = min(k, pred.size(1))
    pred_idx = pred.topk(k, dim=1, sorted=True).indices
    rows = torch.arange(target.size(0), device=target.device).unsqueeze(1)
    gains = target[rows, pred_idx]
    discount = torch.log2(torch.arange(k, device=target.device).float() + 2.0)
    dcg = (gains / discount).sum(dim=1)
    ideal = target.sort(dim=1, descending=True).values[:, :k]
    idcg = (ideal / discount).sum(dim=1).clamp_min(1e-12)
    valid = target.sum(dim=1) > 0
    return (dcg[valid] / idcg[valid]).mean().item() if valid.any() else 0.0


@torch.no_grad()
def feature_f1_at_k(pred: torch.Tensor, target: torch.Tensor, k: int) -> float:
    k = min(k, pred.size(1))
    topk = pred.topk(k, dim=1).indices
    rows = torch.arange(target.size(0), device=target.device).unsqueeze(1)
    tp = target[rows, topk].sum(dim=1)
    true_pos = target.sum(dim=1).clamp_min(1)
    return (2 * tp / (k + true_pos)).mean().item()


def sparse_fidelity(pred: torch.Tensor, target: torch.Tensor, ks: Iterable[int] = (10, 20, 50)) -> dict[str, float]:
    out: dict[str, float] = {}
    binary_target = (target > 0).float()
    for k in ks:
        out[f"Recall@{k}"] = recall_at_k(pred, binary_target, k)
        out[f"Precision@{k}"] = precision_at_k(pred, binary_target, k)
        out[f"nDCG@{k}"] = ndcg_at_k(pred, binary_target, k)
        out[f"F1@{k}"] = feature_f1_at_k(pred, binary_target, k)
    return out


@torch.no_grad()
def edge_cosines(x: torch.Tensor, edge_index: torch.Tensor, max_edges: int = 50000) -> torch.Tensor:
    src, dst = edge_index
    if src.numel() > max_edges:
        perm = torch.randperm(src.numel(), device=src.device)[:max_edges]
        src, dst = src[perm], dst[perm]
    xn = F.normalize(x.float(), dim=1, eps=1e-12)
    return (xn[src] * xn[dst]).sum(dim=1)


@torch.no_grad()
def geometry_metrics(
    h: torch.Tensor,
    x_true: torch.Tensor,
    y: torch.Tensor,
    edge_index: torch.Tensor,
    seed: int = 11,
) -> dict[str, float]:
    torch.manual_seed(seed)
    h_edge = edge_cosines(h, edge_index)
    x_edge = edge_cosines(x_true, edge_index)
    fhd = (h_edge.mean() - x_edge.mean()).abs().item()
    esd = wasserstein_1d(h_edge.cpu().numpy(), x_edge.cpu().numpy())
    sample = min(2000, h.size(0))
    idx = torch.randperm(h.size(0), device=h.device)[:sample]
    hn = F.normalize(h[idx].float(), dim=1, eps=1e-12)
    yn = y[idx].cpu().numpy()
    dist = torch.cdist(hn, hn).pow(2)
    same = torch.from_numpy((yn[:, None] == yn[None, :])).to(h.device)
    same.fill_diagonal_(False)
    align = dist[same].mean().item() if same.any() else 0.0
    mask = ~torch.eye(sample, dtype=torch.bool, device=h.device)
    unif = torch.log(torch.exp(-2.0 * dist[mask]).mean().clamp_min(1e-12)).item()
    erank = effective_rank(h[idx])
    return {
        "FHD": fhd,
        "ESD": esd,
        "Alignment": align,
        "Uniformity": unif,
        "ERank": erank,
        "EdgeCosTrue": x_edge.mean().item(),
        "EdgeCosH": h_edge.mean().item(),
    }


def wasserstein_1d(a: np.ndarray, b: np.ndarray) -> float:
    n = min(a.size, b.size, 50000)
    if n == 0:
        return 0.0
    a = np.sort(a[:n])
    b = np.sort(b[:n])
    return float(np.mean(np.abs(a - b)))


@torch.no_grad()
def effective_rank(h: torch.Tensor) -> float:
    h = h.float() - h.float().mean(dim=0, keepdim=True)
    try:
        s = torch.linalg.svdvals(h)
    except RuntimeError:
        return 0.0
    p = (s.square() / s.square().sum().clamp_min(1e-12)).clamp_min(1e-12)
    return torch.exp(-(p * p.log()).sum()).item()


def clustering_metrics(h: torch.Tensor, y: torch.Tensor, num_classes: int, seed: int) -> dict[str, float]:
    z = h.detach().cpu().numpy()
    labels = y.detach().cpu().numpy()
    pred = KMeans(n_clusters=num_classes, n_init=10, random_state=seed).fit_predict(z)
    return {
        "NMI": float(normalized_mutual_info_score(labels, pred)),
        "ARI": float(adjusted_rand_score(labels, pred)),
    }
