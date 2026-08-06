from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch_geometric.utils import add_remaining_self_loops, coalesce


@dataclass
class ReliabilityInfo:
    threshold: float
    temperature: float
    pseudo_mse: float
    harmful_mass_fp: float
    harmful_mass_rcp: float

    @property
    def hmr(self) -> float:
        return self.harmful_mass_fp - self.harmful_mass_rcp


def row_normalize(edge_index: torch.Tensor, edge_weight: torch.Tensor, num_nodes: int) -> torch.Tensor:
    dst = edge_index[1]
    denom = torch.zeros(num_nodes, device=edge_weight.device).index_add_(0, dst, edge_weight)
    return edge_weight / denom[dst].clamp_min(1e-12)


def normalized_edges(
    edge_index: torch.Tensor,
    num_nodes: int,
    edge_weight: torch.Tensor | None = None,
    self_loops: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    if edge_weight is None:
        edge_weight = torch.ones(edge_index.size(1), device=edge_index.device)
    if self_loops:
        edge_index, edge_weight = add_remaining_self_loops(
            edge_index, edge_weight, fill_value=1.0, num_nodes=num_nodes
        )
    edge_index, edge_weight = coalesce(edge_index, edge_weight, num_nodes, num_nodes)
    return edge_index, row_normalize(edge_index, edge_weight, num_nodes)


def propagate(x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
    src, dst = edge_index
    out = torch.zeros_like(x)
    max_message_elements = 50_000_000
    if src.numel() * max(1, x.size(1)) <= max_message_elements:
        out.index_add_(0, dst, x[src] * edge_weight.unsqueeze(1))
        return out
    chunk_size = max(1, max_message_elements // max(1, x.size(1)))
    for start in range(0, src.numel(), chunk_size):
        end = min(start + chunk_size, src.numel())
        out.index_add_(0, dst[start:end], x[src[start:end]] * edge_weight[start:end].unsqueeze(1))
    return out


def mean_impute(x: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    mean = x[known].mean(dim=0, keepdim=True)
    out[:] = mean
    out[known] = x[known]
    return out


@torch.no_grad()
def fp_impute(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    known: torch.Tensor,
    iterations: int = 50,
    reset: float = 1.0,
) -> torch.Tensor:
    edges, weights = normalized_edges(edge_index, x.size(0), self_loops=True)
    out = mean_impute(x, known)
    known_x = x[known].clone()
    for _ in range(iterations):
        out = propagate(out, edges, weights)
        out[known] = reset * known_x + (1.0 - reset) * out[known]
    return out


@torch.no_grad()
def afp_impute(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    known: torch.Tensor,
    alpha: float = 0.85,
    beta: float = 0.1,
    iterations: int = 50,
) -> torch.Tensor:
    edges, weights = normalized_edges(edge_index, x.size(0), self_loops=True)
    out = mean_impute(x, known)
    known_x = x[known].clone()
    global_mean = known_x.mean(dim=0, keepdim=True)
    for _ in range(iterations):
        out = alpha * propagate(out, edges, weights) + (1.0 - alpha) * global_mean
        out[known] = (1.0 - beta) * known_x + beta * out[known]
    return out


@torch.no_grad()
def app_impute(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    known: torch.Tensor,
    alpha: float = 0.15,
    iterations: int = 50,
) -> torch.Tensor:
    edges, weights = normalized_edges(edge_index, x.size(0), self_loops=True)
    restart = mean_impute(x, known)
    out = restart.clone()
    for _ in range(iterations):
        out = (1.0 - alpha) * propagate(out, edges, weights) + alpha * restart
        out[known] = x[known]
    return out


@torch.no_grad()
def aap_impute(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    known: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 0.01,
    iterations: int = 20,
) -> torch.Tensor:
    # AAP/UMTP-style propagation: strong graph smoothing with soft resets on observed nodes.
    edges, weights = normalized_edges(edge_index, x.size(0), self_loops=True)
    out = mean_impute(x, known)
    known_x = x[known].clone()
    global_mean = known_x.mean(dim=0, keepdim=True)
    for _ in range(iterations):
        out = alpha * propagate(out, edges, weights) + (1.0 - alpha) * global_mean
        out[known] = beta * out[known] + (1.0 - beta) * known_x
    return out


@torch.no_grad()
def pcfi_impute(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    known: torch.Tensor,
    alpha: float = 0.85,
    beta: float = 0.3,
    iterations: int = 50,
) -> torch.Tensor:
    base = app_impute(x, edge_index, known, alpha=1.0 - alpha, iterations=iterations)
    known_x = x[known].float()
    if known_x.size(0) < 2:
        return base
    centered = known_x - known_x.mean(dim=0, keepdim=True)
    std = centered.std(dim=0, keepdim=True).clamp_min(1e-6)
    normed = centered / std
    corr = (normed.t() @ normed) / max(1, known_x.size(0) - 1)
    corr = corr.nan_to_num().clamp(-1.0, 1.0)
    corr.fill_diagonal_(0.0)
    correction = (base - known_x.mean(dim=0, keepdim=True)) @ corr / corr.size(0) ** 0.5
    out = base + beta * correction
    out[known] = x[known]
    return out


@torch.no_grad()
def rcp_impute(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    known: torch.Tensor,
    threshold: float | None = None,
    alpha: float = 0.85,
    beta: float = 0.1,
    gamma: float = 0.75,
    temperature: float = 0.15,
    reliability_floor: float = 0.2,
    reliability: torch.Tensor | None = None,
    base: torch.Tensor | None = None,
    iterations: int = 50,
) -> tuple[torch.Tensor, torch.Tensor, ReliabilityInfo]:
    h0 = base if base is not None else afp_impute(x, edge_index, known, alpha=alpha, beta=beta, iterations=iterations)
    if reliability is None:
        score = edge_similarity(h0, edge_index)
        if threshold is None:
            threshold = float(score.median())
        raw_rel = torch.sigmoid((score - threshold) / temperature)
        rel = reliability_floor + (1.0 - reliability_floor) * raw_rel
    else:
        rel = reliability.to(x.device)
        threshold = float(threshold or 0.0)
    edges, weights = normalized_edges(edge_index, x.size(0), rel, self_loops=True)
    out = h0.clone()
    known_x = x[known].clone()
    for _ in range(iterations):
        msg = propagate(out, edges, weights)
        out = gamma * msg + (1.0 - gamma) * h0
        out[known] = (1.0 - beta) * known_x + beta * out[known]
    info = ReliabilityInfo(float(threshold), temperature, 0.0, 0.0, 0.0)
    return out, rel, info


@torch.no_grad()
def reliability_control_weights(
    learned: torch.Tensor,
    base: torch.Tensor,
    edge_index: torch.Tensor,
    floor: float,
    control: str = "learned",
    seed: int = 0,
) -> torch.Tensor:
    """Construct a matched message-weight control for RCP ablations.

    The output has the same edge order and admissible range as the learned
    reliability vector.  It is used only in controlled experiments; the
    default ``learned`` path returns the calibrated weights unchanged.
    """
    mode = control.lower()
    if mode == "learned":
        return learned
    if mode == "uniform":
        return torch.ones_like(learned)
    if mode == "shuffled":
        generator = torch.Generator(device=learned.device)
        generator.manual_seed(int(seed))
        return learned[torch.randperm(learned.numel(), generator=generator, device=learned.device)]
    if mode == "raw-score":
        score = edge_similarity(base, edge_index)
    elif mode == "degree":
        src, dst = edge_index
        degree = torch.bincount(dst, minlength=base.size(0)).float().clamp_min(1.0)
        score = 1.0 / torch.sqrt(degree[src] * degree[dst])
    else:
        raise ValueError(f"Unknown reliability control: {control}")
    lower, upper = torch.quantile(score, torch.tensor([0.01, 0.99], device=score.device))
    scaled = ((score - lower) / (upper - lower).clamp_min(1e-12)).clamp(0.0, 1.0)
    return float(floor) + (1.0 - float(floor)) * scaled


@torch.no_grad()
def calibrate_edge_reliability(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    anchors: torch.Tensor,
    pseudo: torch.Tensor,
    base: torch.Tensor,
    bins: int = 8,
    floor: float = 0.5,
    target_mode: str = "delta",
) -> tuple[torch.Tensor, dict[str, list[float]]]:
    score, target, train_edges = edge_propagation_utility_targets(
        x, edge_index, anchors, pseudo, base, target_mode=target_mode
    )
    if int(train_edges.sum()) < max(10, bins):
        return torch.full_like(score, floor), {"score": [], "target": [], "reliability": []}
    train_score = score[train_edges]
    target = target[train_edges]
    boundaries = torch.quantile(train_score, torch.linspace(0, 1, bins + 1, device=x.device))
    boundaries = torch.unique(boundaries)
    if boundaries.numel() <= 2:
        return torch.ones_like(score), {"score": [float(train_score.mean())], "target": [float(target.mean())], "reliability": [1.0]}

    cuts = boundaries[1:-1].contiguous()
    train_bin = torch.bucketize(train_score.contiguous(), cuts)
    all_bin = torch.bucketize(score.contiguous(), cuts)
    num_bins = cuts.numel() + 1
    bin_target = torch.zeros(num_bins, device=x.device)
    bin_score = torch.zeros(num_bins, device=x.device)
    for b in range(num_bins):
        mask = train_bin == b
        if mask.any():
            bin_target[b] = target[mask].mean()
            bin_score[b] = train_score[mask].mean()
        else:
            bin_target[b] = target.mean()
            bin_score[b] = train_score.mean()
    lo, hi = bin_target.min(), bin_target.max()
    if float((hi - lo).abs()) < 1e-8:
        rel_values = torch.ones_like(bin_target)
    else:
        rel_values = floor + (1.0 - floor) * (bin_target - lo) / (hi - lo)
    rel = rel_values[all_bin]
    curve = {
        "score": [float(v) for v in bin_score.cpu()],
        "target": [float(v) for v in bin_target.cpu()],
        "reliability": [float(v) for v in rel_values.cpu()],
    }
    return rel, curve


@torch.no_grad()
def edge_propagation_utility_targets(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    anchors: torch.Tensor,
    pseudo: torch.Tensor,
    base: torch.Tensor,
    target_mode: str = "delta",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return edge scores and pseudo-missing propagation-utility targets.

    RCP does not learn an attention weight for task prediction.  It estimates
    whether a message is useful for recovering a pseudo-missing node.  For an
    anchor-to-pseudo edge (i, j), the default target is

        Delta_ij = cos(x_i, x_j) - cos(mean_anchor_x, x_j).

    Positive Delta means that using node i as a message source is more helpful
    than falling back to the observed-feature prior.  Reliability is obtained by
    calibrating edge scores against this utility target and then reused for all
    edges during propagation.
    """
    score = edge_similarity(base, edge_index)
    src, dst = edge_index
    anchor_mask = torch.zeros(x.size(0), dtype=torch.bool, device=x.device)
    pseudo_mask = torch.zeros(x.size(0), dtype=torch.bool, device=x.device)
    anchor_mask[anchors] = True
    pseudo_mask[pseudo] = True
    train_edges = anchor_mask[src] & pseudo_mask[dst]

    x_norm = F.normalize(x.float(), dim=1, eps=1e-12)
    edge_target = torch.zeros_like(score)
    if train_edges.any():
        edge_target[train_edges] = (x_norm[src[train_edges]] * x_norm[dst[train_edges]]).sum(dim=1)
        if target_mode == "delta":
            prior = F.normalize(x[anchors].float().mean(dim=0, keepdim=True), dim=1, eps=1e-12)
            prior_target = (prior * x_norm[dst[train_edges]]).sum(dim=1)
            edge_target[train_edges] = edge_target[train_edges] - prior_target
    return score, edge_target, train_edges


@torch.no_grad()
def calibrate_threshold(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    anchors: torch.Tensor,
    pseudo: torch.Tensor,
    alpha: float,
    beta: float,
    iterations: int,
    temperature: float,
    candidates: int = 5,
    calibration_iterations: int | None = None,
    reliability_floor: float = 0.2,
) -> tuple[float, float]:
    base = afp_impute(x, edge_index, anchors, alpha=alpha, beta=beta, iterations=iterations)
    score = edge_similarity(base, edge_index)
    q = torch.linspace(0.25, 0.75, candidates, device=score.device)
    thresholds = torch.quantile(score, q)
    best_threshold = float(score.median())
    best_mse = float("inf")
    cal_iters = calibration_iterations or max(6, min(iterations // 2, 12))
    for th in thresholds.tolist():
        pred, _, _ = rcp_impute(
            x, edge_index, anchors, threshold=th, alpha=alpha, beta=beta,
            gamma=0.75, temperature=temperature, reliability_floor=reliability_floor,
            iterations=cal_iters
        )
        mse = F.mse_loss(pred[pseudo], x[pseudo]).item()
        if mse < best_mse:
            best_mse = mse
            best_threshold = float(th)
    return best_threshold, best_mse


@torch.no_grad()
def edge_similarity(h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    hn = F.normalize(h.float(), dim=1, eps=1e-12)
    src, dst = edge_index
    return (hn[src] * hn[dst]).sum(dim=1)


@torch.no_grad()
def residual_gate_diagnostics(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    observed: torch.Tensor,
    anchors: torch.Tensor,
    pseudo: torch.Tensor,
    base: torch.Tensor,
    rcp: torch.Tensor,
    reliability: torch.Tensor,
    feature_kind: str,
    args,
) -> dict[str, float | int | list[float]]:
    """Measure label-free evidence for admitting the RCP residual.

    These are diagnostics only: they never affect ``rcp``.  The primary score
    is a two-fold cross-fit pseudo-missing gain, so a pseudo node used to
    calibrate edge reliability is never used to score that same calibration.
    """
    pseudo_base = afp_impute(
        x, edge_index, anchors, args.alpha, args.beta, args.iterations
    )
    score_gain, mse_gain, cosine_gain, transfer = [], [], [], []
    if pseudo.numel() >= 2:
        generator = torch.Generator()
        generator.manual_seed(int(getattr(args, "pseudo_seed", 0)) + 7001)
        order = torch.randperm(pseudo.numel(), generator=generator).to(pseudo.device)
        shuffled = pseudo[order]
        midpoint = max(1, shuffled.numel() // 2)
        first, second = shuffled[:midpoint], shuffled[midpoint:]
        if second.numel() == 0:
            second = first
        for calibration, validation in ((first, second), (second, first)):
            cf_rel, _ = calibrate_edge_reliability(
                x, edge_index, anchors, calibration, pseudo_base,
                bins=args.reliability_bins,
                floor=args.reliability_floor,
                target_mode=args.reliability_target,
            )
            cf_rcp, _, _ = rcp_impute(
                x, edge_index, anchors, alpha=args.alpha, beta=args.beta,
                gamma=args.rcp_gamma, iterations=args.iterations,
                temperature=args.temperature,
                reliability_floor=args.reliability_floor,
                reliability=cf_rel, base=pseudo_base,
            )
            base_metrics = _pseudo_fidelity_metrics(pseudo_base[validation], x[validation], feature_kind)
            rcp_metrics = _pseudo_fidelity_metrics(cf_rcp[validation], x[validation], feature_kind)
            score_gain.append(rcp_metrics["score"] - base_metrics["score"])
            mse_gain.append(base_metrics["mse"] - rcp_metrics["mse"])
            cosine_gain.append(rcp_metrics["cosine"] - base_metrics["cosine"])
            _, edge_target, heldout_edges = edge_propagation_utility_targets(
                x, edge_index, anchors, validation, pseudo_base,
                target_mode=args.reliability_target,
            )
            transfer.append(_spearman(cf_rel[heldout_edges], edge_target[heldout_edges]))

    observed_mask = torch.zeros(x.size(0), dtype=torch.bool, device=x.device)
    observed_mask[observed] = True
    missing = (~observed_mask).nonzero(as_tuple=False).view(-1)
    prop_edges, prop_weights = normalized_edges(
        edge_index, x.size(0), edge_weight=reliability, self_loops=True
    )
    residual = rcp - base
    propagated_residual = propagate(residual, prop_edges, prop_weights)
    if missing.numel():
        numerator = torch.linalg.vector_norm(residual[missing] - propagated_residual[missing], dim=1).mean()
        denominator = torch.linalg.vector_norm(residual[missing], dim=1).mean().clamp_min(1e-12)
        propagation_discrepancy = float((numerator / denominator).item())
        residual_magnitude = float(
            (torch.linalg.vector_norm(residual[missing], dim=1).mean()
             / torch.linalg.vector_norm(base[missing], dim=1).mean().clamp_min(1e-12)).item()
        )
    else:
        propagation_discrepancy = 0.0
        residual_magnitude = 0.0

    src, dst = edge_index
    observed_edges = observed_mask[src] & observed_mask[dst]
    if observed_edges.any():
        src_obs, dst_obs = src[observed_edges], dst[observed_edges]
        reference_cos = _edge_cosine(x, src_obs, dst_obs)
        base_drift = (_edge_cosine(base, src_obs, dst_obs) - reference_cos).abs().mean()
        rcp_drift = (_edge_cosine(rcp, src_obs, dst_obs) - reference_cos).abs().mean()
        geometry_excess = float((rcp_drift - base_drift).item())
        observed_edge_cosine = float(reference_cos.mean().item())
    else:
        geometry_excess = 0.0
        observed_edge_cosine = 0.0

    base_rank = _normalized_effective_rank(base, missing)
    rcp_rank = _normalized_effective_rank(rcp, missing)
    return {
        "CrossFitFolds": int(len(score_gain)),
        "CrossFitPseudoScoreGain": _mean_or_zero(score_gain),
        "CrossFitPseudoMSEGain": _mean_or_zero(mse_gain),
        "CrossFitPseudoCosineGain": _mean_or_zero(cosine_gain),
        "CrossFitPseudoFoldScoreGains": [float(value) for value in score_gain],
        "CrossFitEdgeTransfer": _mean_or_zero(transfer),
        "CrossFitEdgeTransferFolds": [float(value) for value in transfer],
        "ResidualGeometryExcess": geometry_excess,
        "ResidualPropagationDiscrepancy": propagation_discrepancy,
        "ResidualMagnitude": residual_magnitude,
        "ObservedEdgeCosine": observed_edge_cosine,
        "BaseEffectiveRank": base_rank,
        "RCPEffectiveRank": rcp_rank,
        "EffectiveRankRatio": float(rcp_rank / max(base_rank, 1e-12)),
        "ReliabilityMean": float(reliability.mean().item()),
        "ReliabilityStd": float(reliability.std(unbiased=False).item()),
    }


@torch.no_grad()
def _pseudo_fidelity_metrics(pred: torch.Tensor, target: torch.Tensor, feature_kind: str) -> dict[str, float]:
    pred = pred.float()
    target = target.float()
    mse = float(F.mse_loss(pred, target).item())
    cosine = float(F.cosine_similarity(pred, target, dim=1, eps=1e-12).mean().item())
    if feature_kind == "sparse":
        binary = (target > 0).float()
        k = min(50, pred.size(1))
        indices = pred.topk(k, dim=1, sorted=True).indices
        rows = torch.arange(pred.size(0), device=pred.device).unsqueeze(1)
        gains = binary[rows, indices]
        discount = torch.log2(torch.arange(k, device=pred.device).float() + 2.0)
        dcg = (gains / discount).sum(dim=1)
        ideal = binary.sort(dim=1, descending=True).values[:, :k]
        idcg = (ideal / discount).sum(dim=1).clamp_min(1e-12)
        valid = binary.sum(dim=1) > 0
        score = float((dcg[valid] / idcg[valid]).mean().item()) if valid.any() else 0.0
    else:
        prior = target.mean(dim=0, keepdim=True)
        prior_mse = F.mse_loss(prior.expand_as(target), target).item()
        score = float((-mse / max(prior_mse, 1e-12)))
    return {"score": score, "mse": mse, "cosine": cosine}


@torch.no_grad()
def _spearman(left: torch.Tensor, right: torch.Tensor) -> float:
    if left.numel() < 3:
        return 0.0
    left_rank = torch.argsort(torch.argsort(left.float())).float()
    right_rank = torch.argsort(torch.argsort(right.float())).float()
    left_rank = left_rank - left_rank.mean()
    right_rank = right_rank - right_rank.mean()
    denominator = torch.linalg.vector_norm(left_rank) * torch.linalg.vector_norm(right_rank)
    return float((left_rank @ right_rank / denominator.clamp_min(1e-12)).item())


@torch.no_grad()
def _edge_cosine(h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    normalized = F.normalize(h.float(), dim=1, eps=1e-12)
    return (normalized[src] * normalized[dst]).sum(dim=1)


@torch.no_grad()
def _normalized_effective_rank(h: torch.Tensor, nodes: torch.Tensor, max_nodes: int = 512) -> float:
    if nodes.numel() == 0:
        return 0.0
    if nodes.numel() > max_nodes:
        positions = torch.linspace(0, nodes.numel() - 1, max_nodes, device=nodes.device).long()
        nodes = nodes[positions]
    z = h[nodes].float()
    z = z - z.mean(dim=0, keepdim=True)
    gram = z @ z.t()
    eigenvalues = torch.linalg.eigvalsh(gram).clamp_min(0)
    # Eigenvalues of the Gram matrix are already squared singular values.
    probability = (eigenvalues / eigenvalues.sum().clamp_min(1e-12)).clamp_min(1e-12)
    rank = torch.exp(-(probability * probability.log()).sum())
    return float((rank / min(z.size(0), z.size(1))).item())


def _mean_or_zero(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


@torch.no_grad()
def harmful_mass(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    known: torch.Tensor,
    reliability: torch.Tensor,
) -> tuple[float, float]:
    src, dst = edge_index
    known_mask = torch.zeros(x.size(0), dtype=torch.bool, device=x.device)
    known_mask[known] = True
    mask = known_mask[src] & known_mask[dst]
    if not mask.any():
        return 0.0, 0.0
    x_norm = F.normalize(x.float(), dim=1, eps=1e-12)
    prior = F.normalize(x[known].float().mean(dim=0, keepdim=True), dim=1, eps=1e-12)
    e_src, e_dst = src[mask], dst[mask]
    edge_sim = (x_norm[e_src] * x_norm[e_dst]).sum(dim=1)
    prior_sim = (prior * x_norm[e_dst]).sum(dim=1)
    harmful = (edge_sim - prior_sim) < 0
    if not harmful.any():
        return 0.0, 0.0
    fp_mass = float(harmful.float().mean())
    rel_mass = float((reliability[mask][harmful]).sum() / reliability[mask].sum().clamp_min(1e-12))
    return fp_mass, rel_mass


@torch.no_grad()
def structural_random_features(
    edge_index: torch.Tensor,
    num_nodes: int,
    dim: int = 128,
    steps: int = 2,
    seed: int = 11,
) -> torch.Tensor:
    gen = torch.Generator(device=edge_index.device)
    gen.manual_seed(seed)
    x = torch.randn(num_nodes, dim, generator=gen, device=edge_index.device)
    x = F.normalize(x, dim=1, eps=1e-12)
    edges, weights = normalized_edges(edge_index, num_nodes, self_loops=True)
    outs = [x]
    h = x
    for _ in range(steps):
        h = propagate(h, edges, weights)
        outs.append(F.normalize(h, dim=1, eps=1e-12))
    return torch.cat(outs, dim=1)


@torch.no_grad()
def latent_semantic_features(x: torch.Tensor, dim: int = 256) -> torch.Tensor:
    rank = min(dim, x.size(0) - 1, x.size(1) - 1)
    if rank <= 0:
        return x
    xc = x.float() - x.float().mean(dim=0, keepdim=True)
    try:
        u, s, _ = torch.pca_lowrank(xc, q=rank, center=False)
        z = u[:, :rank] * s[:rank]
    except RuntimeError:
        _, s, vh = torch.linalg.svd(xc, full_matrices=False)
        z = xc @ vh[:rank].t()
    return F.normalize(z, dim=1, eps=1e-12)


@torch.no_grad()
def multi_hop_features(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor | None = None,
    hops: int = 2,
    block_normalize: bool = True,
) -> torch.Tensor:
    edges, weights = normalized_edges(edge_index, x.size(0), edge_weight, self_loops=True)
    h = x
    outs = [normalize_block(h) if block_normalize else h]
    for _ in range(hops):
        h = propagate(h, edges, weights)
        outs.append(normalize_block(h) if block_normalize else h)
    return torch.cat(outs, dim=1)


def normalize_block(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x.float(), dim=1, eps=1e-12)
