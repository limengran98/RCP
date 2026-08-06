from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from .model import DualViewAligner, FeatureDecoderGNN, ProjectedDualViewAligner, RCPEncoder
from .propagation import normalized_edges


def train_self_supervised(
    x_input: torch.Tensor,
    x_true: torch.Tensor,
    edge_index: torch.Tensor,
    observed: torch.Tensor,
    reliability: torch.Tensor | None,
    hidden_dim: int = 256,
    epochs: int = 200,
    lr: float = 1e-3,
    dropout: float = 0.2,
    conv: str = "gcn",
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = device or torch.device("cpu")
    x_input = x_input.to(device)
    x_true = x_true.to(device)
    edge_index = edge_index.to(device)
    observed = observed.to(device)
    edge_weight = None
    if reliability is not None:
        edges, edge_weight = normalized_edges(edge_index, x_input.size(0), reliability.to(device), self_loops=True)
        edge_index = edges
    model = RCPEncoder(x_input.size(1), hidden_dim, dropout, conv).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    use_bce = bool(x_true.min() >= 0 and x_true.max() <= 1)
    pos_weight = None
    if use_bce:
        pos = x_true[observed].sum().clamp_min(1.0)
        neg = x_true[observed].numel() - pos
        pos_weight = (neg / pos).clamp(max=20.0)
    best_loss = float("inf")
    best_z = None
    best_x = None
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        masked = x_input.clone()
        drop = observed[torch.randperm(observed.numel(), device=device)[: max(1, observed.numel() // 5)]]
        masked[drop] = x_input[observed].mean(dim=0)
        z, recon = model(masked, edge_index, edge_weight)
        loss = reconstruction_loss(recon[observed], x_true[observed], use_bce, pos_weight)
        loss = loss + 0.2 * reconstruction_loss(recon[drop], x_true[drop], use_bce, pos_weight)
        loss.backward()
        opt.step()
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_z = z.detach().cpu()
            best_x = torch.sigmoid(recon).detach().cpu() if use_bce else recon.detach().cpu()
    assert best_z is not None and best_x is not None
    return best_z, best_x


def train_svga_like(
    x_input: torch.Tensor,
    structural_view: torch.Tensor,
    x_true: torch.Tensor,
    edge_index: torch.Tensor,
    observed: torch.Tensor,
    hidden_dim: int = 256,
    epochs: int = 150,
    lr: float = 1e-3,
    dropout: float = 0.2,
    conv: str = "gcn",
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = device or torch.device("cpu")
    x_input = x_input.to(device)
    structural_view = structural_view.to(device)
    x_true = x_true.to(device)
    edge_index = edge_index.to(device)
    observed = observed.to(device)
    model_input = torch.cat([x_input, structural_view], dim=1)
    model = FeatureDecoderGNN(model_input.size(1), x_true.size(1), hidden_dim, dropout, conv).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    use_bce = bool(x_true.min() >= 0 and x_true.max() <= 1)
    pos_weight = None
    if use_bce:
        pos = x_true[observed].sum().clamp_min(1.0)
        neg = x_true[observed].numel() - pos
        pos_weight = (neg / pos).clamp(max=20.0)
    best_loss = float("inf")
    best_z = None
    best_x = None
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        z, recon = model(model_input, edge_index)
        loss = reconstruction_loss(recon[observed], x_true[observed], use_bce, pos_weight)
        loss = loss + 0.05 * edge_reconstruction_loss(z, edge_index, 20000)
        loss.backward()
        opt.step()
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_z = z.detach().cpu()
            best_x = torch.sigmoid(recon).detach().cpu() if use_bce else recon.detach().cpu()
    assert best_z is not None and best_x is not None
    best_x[observed.cpu()] = x_true[observed].detach().cpu()
    return best_z, best_x


def train_official_svga(
    x_true: torch.Tensor,
    y: torch.Tensor,
    edge_index: torch.Tensor,
    observed: torch.Tensor,
    val_nodes: torch.Tensor,
    feature_kind: str,
    hidden_dim: int = 256,
    epochs: int = 600,
    updates: int = 5,
    lr: float = 1e-3,
    lamda: float = 1.0,
    beta: float = 1.0,
    layers: int = 2,
    conv: str = "gcn",
    dropout: float = 0.5,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Train the official SVGA model under the current 40/10/50 split."""
    svga_root = Path("/home/lmr/TAMG/SVGA-main/src")
    if str(svga_root) not in sys.path:
        sys.path.insert(0, str(svga_root))
    from models.svga import SVGA  # type: ignore

    device = device or torch.device("cpu")
    x_true = x_true.to(device)
    y = y.to(device)
    edge_index = edge_index.to(device)
    observed = observed.to(device)
    val_nodes = val_nodes.to(device)
    use_continuous = feature_kind == "continuous"
    model = SVGA(
        edge_index,
        x_true.size(0),
        x_true.size(1),
        int(y.max().item() + 1),
        hidden_size=hidden_dim,
        lamda=lamda,
        beta=beta,
        num_layers=layers,
        conv=conv,
        dropout=dropout,
        x_type="diag",
        x_loss="gaussian" if use_continuous else "balanced",
        emb_norm="unit",
        obs_nodes=observed,
        obs_features=x_true[observed],
        dec_bias=False,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_score = -float("inf")
    best_z = None
    best_x = None
    for epoch in range(epochs + 1):
        model.train()
        for _ in range(updates):
            losses = model.to_losses(edge_index, observed, x_true[observed])
            opt.zero_grad()
            sum(losses).backward()
            opt.step()
        if epoch % 5 != 0 and epoch != epochs:
            continue
        model.eval()
        with torch.no_grad():
            z, x_hat_raw, _ = model(edge_index, for_loss=True)
            x_hat = x_hat_raw if use_continuous else torch.sigmoid(x_hat_raw)
            score = svga_val_score(x_hat_raw[val_nodes], x_true[val_nodes], use_continuous)
        if score > best_score:
            best_score = score
            best_z = z.detach().cpu()
            best_x = x_hat.detach().cpu()
    assert best_z is not None and best_x is not None
    best_x[observed.cpu()] = x_true[observed].detach().cpu()
    return best_z, best_x


@torch.no_grad()
def svga_val_score(pred: torch.Tensor, target: torch.Tensor, continuous: bool) -> float:
    if continuous:
        mse = F.mse_loss(pred.float(), target.float()).item()
        cos = F.cosine_similarity(pred.float(), target.float(), dim=1, eps=1e-12).mean().item()
        return cos - mse
    binary = (target > 0).float()
    k = min(50, pred.size(1))
    idx = pred.topk(k, dim=1, sorted=True).indices
    rows = torch.arange(pred.size(0), device=pred.device).unsqueeze(1)
    gains = binary[rows, idx]
    discount = torch.log2(torch.arange(k, device=pred.device).float() + 2.0)
    dcg = (gains / discount).sum(dim=1)
    ideal = binary.sort(dim=1, descending=True).values[:, :k]
    idcg = (ideal / discount).sum(dim=1).clamp_min(1e-12)
    valid = binary.sum(dim=1) > 0
    return (dcg[valid] / idcg[valid]).mean().item() if valid.any() else 0.0


def train_dual_view_alignment(
    view_a: torch.Tensor,
    view_b: torch.Tensor,
    edge_index: torch.Tensor,
    hidden_dim: int = 256,
    epochs: int = 100,
    lr: float = 1e-3,
    dropout: float = 0.2,
    conv: str = "gcn",
    edge_loss_weight: float = 0.1,
    edge_samples: int = 20000,
    device: torch.device | None = None,
) -> torch.Tensor:
    device = device or torch.device("cpu")
    xa = view_a.to(device)
    xb = view_b.to(device)
    edge_index = edge_index.to(device)
    model = DualViewAligner(xa.size(1), xb.size(1), hidden_dim, dropout, conv).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    best_loss = float("inf")
    best_z = None
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        za, zb, pa, pb = model(xa, xb, edge_index)
        loss = byol_loss(pa, zb.detach()) + byol_loss(pb, za.detach())
        loss = loss + 0.05 * (variance_loss(za) + variance_loss(zb))
        if edge_loss_weight > 0:
            loss = loss + edge_loss_weight * edge_reconstruction_loss(0.5 * (za + zb), edge_index, edge_samples)
        loss.backward()
        opt.step()
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_z = F.normalize(0.5 * (za.detach() + zb.detach()), dim=1, eps=1e-12).cpu()
    assert best_z is not None
    return best_z


def train_contrastive_alignment(
    view_a: torch.Tensor,
    view_b: torch.Tensor,
    edge_index: torch.Tensor,
    hidden_dim: int = 256,
    epochs: int = 50,
    lr: float = 1e-3,
    dropout: float = 0.2,
    conv: str = "gcn",
    temperature: float = 0.2,
    include_a: bool = True,
    device: torch.device | None = None,
) -> torch.Tensor:
    device = device or torch.device("cpu")
    xa = view_a.to(device)
    xb = view_b.to(device)
    edge_index = edge_index.to(device)
    model = DualViewAligner(xa.size(1), xb.size(1), hidden_dim, dropout, conv).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    best_loss = float("inf")
    best_z = None
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        za, zb, pa, pb = model(xa, xb, edge_index)
        loss = 0.5 * (info_nce(pa, zb.detach(), temperature) + info_nce(pb, za.detach(), temperature))
        loss.backward()
        opt.step()
        if loss.item() < best_loss:
            best_loss = loss.item()
            parts = [za.detach(), zb.detach()]
            if include_a:
                parts.append(xa.detach())
            best_z = F.normalize(torch.cat(parts, dim=1), dim=1, eps=1e-12).cpu()
    assert best_z is not None
    return best_z


def train_sfar_ckd(
    afp_view: torch.Tensor,
    herp_view: torch.Tensor,
    edge_index: torch.Tensor,
    hidden_dim: int = 256,
    epochs: int = 50,
    lr: float = 1e-3,
    dropout: float = 0.2,
    conv: str = "gcn",
    temperature: float = 0.2,
    include_afp: bool = True,
    device: torch.device | None = None,
) -> torch.Tensor:
    device = device or torch.device("cpu")
    afp = afp_view.to(device)
    herp = herp_view.to(device)
    edge_index = edge_index.to(device)
    model = ProjectedDualViewAligner(afp.size(1), herp.size(1), hidden_dim, dropout, conv).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_loss = float("inf")
    best_z = None
    for _ in range(epochs + 1):
        model.train()
        opt.zero_grad()
        afp_z, herp_z, afp_p, herp_p = model(afp, herp, edge_index)
        loss = 0.5 * (
            info_nce(herp_p, afp_z.detach(), temperature)
            + info_nce(afp_p, herp_z.detach(), temperature)
        )
        loss.backward()
        opt.step()
        if loss.item() < best_loss:
            best_loss = loss.item()
            parts = [herp_z.detach(), afp_z.detach()]
            if include_afp:
                parts.append(afp.detach())
            best_z = F.normalize(torch.cat(parts, dim=1), dim=1, eps=1e-12).cpu()
    assert best_z is not None
    return best_z


def train_feature_learner(
    initial: torch.Tensor,
    x_true: torch.Tensor,
    edge_index: torch.Tensor,
    observed: torch.Tensor,
    missing: torch.Tensor,
    hidden_dim: int = 256,
    epochs: int = 150,
    lr: float = 1e-3,
    dropout: float = 0.2,
    conv: str = "gcn",
    edge_loss_weight: float = 0.1,
    reg_weight: float = 0.05,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = device or torch.device("cpu")
    initial = initial.to(device)
    x_true = x_true.to(device)
    edge_index = edge_index.to(device)
    observed = observed.to(device)
    missing = missing.to(device)
    use_bce = bool(x_true.min() >= 0 and x_true.max() <= 1)
    if use_bce:
        init = initial[missing].clamp(1e-4, 1 - 1e-4)
        feature_param = torch.nn.Parameter(torch.logit(init))
    else:
        feature_param = torch.nn.Parameter(initial[missing].clone())
    model = RCPEncoder(initial.size(1), hidden_dim, dropout, conv).to(device)
    opt = torch.optim.Adam(list(model.parameters()) + [feature_param], lr=lr, weight_decay=1e-5)
    pos_weight = None
    if use_bce:
        pos = x_true[observed].sum().clamp_min(1.0)
        neg = x_true[observed].numel() - pos
        pos_weight = (neg / pos).clamp(max=20.0)
    best_loss = float("inf")
    best_x = None
    best_z = None
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        learned = torch.sigmoid(feature_param) if use_bce else feature_param
        x_full = initial.clone()
        x_full[observed] = x_true[observed]
        x_full[missing] = learned
        z, recon = model(x_full, edge_index)
        loss = reconstruction_loss(recon[observed], x_true[observed], use_bce, pos_weight)
        loss = loss + edge_loss_weight * edge_reconstruction_loss(z, edge_index, 20000)
        loss = loss + reg_weight * F.mse_loss(learned, initial[missing])
        loss.backward()
        opt.step()
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_x = x_full.detach().cpu()
            best_z = z.detach().cpu()
    assert best_x is not None and best_z is not None
    return best_x, best_z


def byol_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred = F.normalize(pred, dim=1, eps=1e-12)
    target = F.normalize(target, dim=1, eps=1e-12)
    return 2.0 - 2.0 * (pred * target).sum(dim=1).mean()


def info_nce(query: torch.Tensor, key: torch.Tensor, temperature: float) -> torch.Tensor:
    query = F.normalize(query, dim=1, eps=1e-12)
    key = F.normalize(key, dim=1, eps=1e-12)
    logits = query @ key.t() / temperature
    labels = torch.arange(query.size(0), device=query.device)
    return F.cross_entropy(logits, labels)


def variance_loss(z: torch.Tensor) -> torch.Tensor:
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    return F.relu(1.0 - std).mean()


def edge_reconstruction_loss(z: torch.Tensor, edge_index: torch.Tensor, samples: int) -> torch.Tensor:
    num_edges = edge_index.size(1)
    take = min(samples, num_edges)
    perm = torch.randperm(num_edges, device=edge_index.device)[:take]
    pos = edge_index[:, perm]
    neg = torch.stack([
        torch.randint(0, z.size(0), (take,), device=z.device),
        torch.randint(0, z.size(0), (take,), device=z.device),
    ])
    pos_logits = (z[pos[0]] * z[pos[1]]).sum(dim=1)
    neg_logits = (z[neg[0]] * z[neg[1]]).sum(dim=1)
    logits = torch.cat([pos_logits, neg_logits], dim=0)
    labels = torch.cat([torch.ones_like(pos_logits), torch.zeros_like(neg_logits)], dim=0)
    return F.binary_cross_entropy_with_logits(logits, labels)


def reconstruction_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    use_bce: bool,
    pos_weight: torch.Tensor | None,
) -> torch.Tensor:
    if use_bce:
        return F.binary_cross_entropy_with_logits(pred, target, pos_weight=pos_weight)
    return F.mse_loss(pred, target)
