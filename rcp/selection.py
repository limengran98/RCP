from __future__ import annotations

import torch
import torch.nn.functional as F

from .propagation import aap_impute, afp_impute, app_impute, fp_impute, pcfi_impute, rcp_impute
from .utils import set_seed


@torch.no_grad()
def view_reliable_impute(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    observed: torch.Tensor,
    anchors: torch.Tensor,
    pseudo: torch.Tensor,
    base: torch.Tensor,
    rcp: torch.Tensor,
    pseudo_base: torch.Tensor,
    pseudo_rcp: torch.Tensor,
    args,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    observed_candidates = {
        "FP": fp_impute(x, edge_index, observed, iterations=args.iterations),
        "APP": app_impute(x, edge_index, observed, alpha=0.15, iterations=args.iterations),
        "AAP": aap_impute(x, edge_index, observed, alpha=1.0, beta=0.01, iterations=max(2, min(args.iterations, 20))),
        "AFP": base,
        "RCP": rcp,
    }
    pseudo_candidates = {
        "FP": fp_impute(x, edge_index, anchors, iterations=args.iterations),
        "APP": app_impute(x, edge_index, anchors, alpha=0.15, iterations=args.iterations),
        "AAP": aap_impute(x, edge_index, anchors, alpha=1.0, beta=0.01, iterations=max(2, min(args.iterations, 20))),
        "AFP": pseudo_base,
        "RCP": pseudo_rcp,
    }
    if x.size(1) <= 2000:
        observed_candidates["PCFI"] = pcfi_impute(x, edge_index, observed, args.alpha, beta=0.3, iterations=args.iterations)
        pseudo_candidates["PCFI"] = pcfi_impute(x, edge_index, anchors, args.alpha, beta=0.3, iterations=args.iterations)
    names = list(observed_candidates)
    raw_scores = torch.tensor(
        [candidate_score(pseudo_candidates[name][pseudo], x[pseudo]) for name in names],
        device=x.device,
    )
    if bool(getattr(args, "uniform_recovery_weights", False)):
        weights = torch.full_like(raw_scores, 1.0 / max(1, raw_scores.numel()))
    else:
        weights = torch.softmax(raw_scores / max(args.vr_temperature, 1e-6), dim=0)
    out = torch.zeros_like(x)
    pseudo_out = torch.zeros_like(x)
    for weight, name in zip(weights, names):
        out += weight * observed_candidates[name]
        pseudo_out += weight * pseudo_candidates[name]
    out[observed] = x[observed]
    # Pseudo rows remain reconstructed; only anchor rows are restored.
    pseudo_out[anchors] = x[anchors]
    info = {
        "VRTemperature": float(args.vr_temperature),
        "VRUniformWeights": bool(getattr(args, "uniform_recovery_weights", False)),
        "VRCandidates": names,
        "VRScores": [float(v) for v in raw_scores.detach().cpu()],
        "VRWeights": [float(v) for v in weights.detach().cpu()],
        "VRBest": names[int(raw_scores.argmax().item())],
    }
    return out, pseudo_out, info


@torch.no_grad()
def candidate_score(pred: torch.Tensor, target: torch.Tensor) -> float:
    target = target.float()
    pred = pred.float()
    if sparse_like(target):
        binary = (target > 0).float()
        k = min(50, pred.size(1))
        return pseudo_ndcg(pred, binary, k) + 0.25 * pseudo_recall(pred, binary, k)
    mse = F.mse_loss(pred, target).item()
    cosine = F.cosine_similarity(pred, target, dim=1, eps=1e-12).mean().item()
    return cosine - mse


@torch.no_grad()
def sparse_like(x: torch.Tensor) -> bool:
    if x.numel() == 0:
        return False
    binary = ((x == 0) | (x == 1)).float().mean().item()
    density = (x != 0).float().mean().item()
    return binary > 0.95 and density < 0.6


@torch.no_grad()
def pseudo_ndcg(pred: torch.Tensor, target: torch.Tensor, k: int) -> float:
    k = min(k, pred.size(1))
    binary = (target > 0).float()
    idx = pred.topk(k, dim=1, sorted=True).indices
    rows = torch.arange(pred.size(0), device=pred.device).unsqueeze(1)
    gains = binary[rows, idx]
    discount = torch.log2(torch.arange(k, device=pred.device).float() + 2.0)
    dcg = (gains / discount).sum(dim=1)
    ideal = binary.sort(dim=1, descending=True).values[:, :k]
    idcg = (ideal / discount).sum(dim=1).clamp_min(1e-12)
    valid = binary.sum(dim=1) > 0
    return (dcg[valid] / idcg[valid]).mean().item() if valid.any() else 0.0


@torch.no_grad()
def pseudo_recall(pred: torch.Tensor, target: torch.Tensor, k: int) -> float:
    k = min(k, pred.size(1))
    idx = pred.topk(k, dim=1, sorted=False).indices
    rows = torch.arange(pred.size(0), device=pred.device).unsqueeze(1)
    hits = target[rows, idx].sum(dim=1)
    positives = target.sum(dim=1)
    valid = positives > 0
    return (hits[valid] / positives[valid].clamp_min(1)).mean().item() if valid.any() else 0.0


@torch.no_grad()
def view_reliable_representation(
    candidates: dict[str, torch.Tensor],
    pseudo_candidates: dict[str, torch.Tensor],
    x: torch.Tensor,
    edge_index: torch.Tensor,
    anchors: torch.Tensor,
    pseudo: torch.Tensor,
    args,
    force_names: tuple[str, ...] = (),
) -> tuple[torch.Tensor, dict]:
    """Select final views from strictly anchor-only pseudo counterparts.

    ``candidates`` are constructed with all genuinely observed rows available
    for deployment. ``pseudo_candidates`` have identical keys but are
    constructed with only ``anchors`` restored; pseudo-node attributes are
    therefore read only when computing their held-out recovery scores.
    """
    names = list(candidates)
    if names != list(pseudo_candidates):
        raise ValueError("Final and pseudo candidate banks must have identical ordered keys.")
    knn_temperature = float(getattr(args, "view_knn_temperature", 0.2))
    # Every candidate is scored on the same pseudo-target, anchor, edge, and
    # rank samples.  This makes the admission score a paired comparison rather
    # than a ranking contaminated by candidate-specific subsampling noise.
    paired_seed = int(getattr(args, "recovery_seed", args.seed)) + 71_001
    fidelity_values = []
    for name in names:
        set_seed(paired_seed)
        fidelity_values.append(knn_feature_score(pseudo_candidates[name], x, anchors, pseudo, knn_temperature))
    geometry_values = []
    for name in names:
        set_seed(paired_seed + 1)
        geometry_values.append(observed_geometry_drift(pseudo_candidates[name], x, edge_index, anchors))
    rank_values = []
    for name in names:
        set_seed(paired_seed + 2)
        rank_values.append(effective_rank_score(pseudo_candidates[name]))
    fidelity = torch.tensor(fidelity_values, device=x.device)
    geometry = torch.tensor(geometry_values, device=x.device)
    rank = torch.tensor(rank_values, device=x.device)
    fw = float(getattr(args, "view_fidelity_weight", 0.65))
    gw = float(getattr(args, "view_geometry_weight", 0.25))
    rw = float(getattr(args, "view_rank_weight", 0.10))
    scores = fw * standardize(fidelity) + gw * standardize(-geometry) + rw * standardize(rank)
    weights = torch.softmax(scores / max(args.view_temperature, 1e-6), dim=0)
    requested_topk = min(max(1, args.view_topk), len(names))
    topk = requested_topk
    admission_mode = str(getattr(args, "view_admission", "global"))
    selected_families: list[str] = []
    if admission_mode == "compact-complete":
        # A bounded deployment bank: raw attributes carry recovery, while
        # structural and corroborating evidence is represented in compact form.
        fixed_specs = (
            ("recovery", "RCP"),
            ("structural", "STRUCT-LOWRANK"),
            ("cross-view", "DV"),
            ("corroboration", "SCA-Z"),
        )
        unavailable = [name for _, name in fixed_specs if name not in candidates]
        if unavailable:
            raise ValueError(f"compact-complete deployment requires: {unavailable}")
        selected = [names.index(name) for _, name in fixed_specs]
        selected_families = [family for family, _ in fixed_specs]
        weights_local = torch.softmax(scores[torch.tensor(selected, device=x.device)] / max(args.view_temperature, 1e-6), dim=0)
        parts = [weight * normalize_view(candidates[names[i]]) for i, weight in zip(selected, weights_local)]
        composition_weights = [float(weight.detach().cpu()) for weight in weights_local]
        forced = []
        topk = len(selected)
    elif admission_mode == "fixed-complete":
        # Keep one complementary evidence representation from recovery,
        # multi-hop structure, cross-view agreement, and corroboration.
        fixed_specs = (
            ("recovery", "BASE-RCP"),
            ("structural", "LSA-HOP"),
            ("cross-view", "DV-LSA-HOP"),
            ("corroboration", "SCA"),
        )
        unavailable = [name for _, name in fixed_specs if name not in candidates]
        if unavailable:
            raise ValueError(f"fixed-complete deployment requires: {unavailable}")
        selected = [names.index(name) for _, name in fixed_specs]
        selected_families = [family for family, _ in fixed_specs]
        protected = {"DV-LSA-HOP", "SCA"}
        core = [i for i in selected if names[i] not in protected]
        safe_weight = weights[torch.tensor(core, device=x.device)].mean().clamp_min(0.1)
        parts = []
        composition_weights = []
        for i in selected:
            weight = torch.maximum(weights[i], safe_weight) if names[i] in protected else weights[i]
            parts.append(weight * normalize_view(candidates[names[i]]))
            composition_weights.append(float(weight.detach().cpu()))
        forced = [names.index(name) for name in protected if name in candidates]
        topk = len(selected)
    elif admission_mode == "family-balanced":
        families = (
            ("recovery", ("AFP", "RCP", "BASE-RCP", "RESIDUAL")),
            ("structural", ("HOP", "LSA-HOP", "LSA-HOP-RES")),
            ("corroboration", ("SCA",)),
            ("semantic", ("LSA",)),
        )
        selected = []
        for family, members in families:
            available = [names.index(name) for name in members if name in candidates]
            if not available:
                continue
            best = max(available, key=lambda i: float(scores[i]))
            selected.append(best)
            selected_families.append(family)
            if len(selected) >= topk:
                break
        if len(selected) < topk:
            for i in torch.argsort(scores, descending=True).tolist():
                if i not in selected:
                    selected.append(i)
                    selected_families.append("supplementary")
                if len(selected) >= topk:
                    break
        forced = [names.index(name) for name in force_names if name in candidates and names.index(name) not in selected]
        selected = selected + forced
        parts = [normalize_view(candidates[names[i]]) for i in selected]
        composition_weights = [1.0 for _ in selected]
    else:
        selected = torch.topk(weights, topk).indices.tolist()
        forced = [names.index(name) for name in force_names if name in candidates and names.index(name) not in selected]
        selected = selected + forced
        safe_weight = weights[torch.tensor(selected[:topk], device=x.device)].mean().clamp_min(0.1)
        parts = []
        composition_weights = []
        for i in selected:
            weight = torch.maximum(weights[i], safe_weight) if i in forced else weights[i]
            parts.append(weight * normalize_view(candidates[names[i]]))
            composition_weights.append(float(weight.detach().cpu()))
    info = {
        "ViewAdmission": admission_mode,
        "PairedScoreSeed": int(getattr(args, "recovery_seed", args.seed)) + 71_001,
        "ViewFamilies": selected_families,
        "ViewCompositionWeights": composition_weights,
        "ViewTemperature": float(args.view_temperature),
        "ViewTopK": int(topk),
        "ViewRequestedTopK": int(requested_topk),
        "ViewCandidates": names,
        "ViewSelected": [names[i] for i in selected],
        "ViewForced": [names[i] for i in forced],
        "ViewScores": [float(v) for v in scores.detach().cpu()],
        "ViewWeights": [float(v) for v in weights.detach().cpu()],
        "ViewFidelity": [float(v) for v in fidelity.detach().cpu()],
        "ViewGeometryDrift": [float(v) for v in geometry.detach().cpu()],
        "ViewRank": [float(v) for v in rank.detach().cpu()],
        "ViewFidelityWeight": fw,
        "ViewGeometryWeight": gw,
        "ViewRankWeight": rw,
        "ViewKNNTemperature": knn_temperature,
    }
    return torch.cat(parts, dim=1), info


@torch.no_grad()
def knn_feature_score(
    h: torch.Tensor,
    x: torch.Tensor,
    anchors: torch.Tensor,
    pseudo: torch.Tensor,
    temperature: float = 0.2,
) -> float:
    if pseudo.numel() == 0 or anchors.numel() == 0:
        return 0.0
    max_anchors = min(int(anchors.numel()), 4096)
    max_pseudo = min(int(pseudo.numel()), 2048)
    anchors = anchors[torch.randperm(anchors.numel(), device=anchors.device)[:max_anchors]]
    pseudo = pseudo[torch.randperm(pseudo.numel(), device=pseudo.device)[:max_pseudo]]
    ha = F.normalize(h[anchors].float(), dim=1, eps=1e-12)
    hp = F.normalize(h[pseudo].float(), dim=1, eps=1e-12)
    k = min(20, anchors.numel())
    sim, idx = (hp @ ha.t()).topk(k, dim=1)
    weight = torch.softmax(sim / max(temperature, 1e-6), dim=1)
    pred = (weight.unsqueeze(-1) * x[anchors[idx]].float()).sum(dim=1)
    return candidate_score(pred, x[pseudo])


@torch.no_grad()
def observed_geometry_drift(
    h: torch.Tensor,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    observed: torch.Tensor,
    max_edges: int = 50000,
) -> float:
    obs = torch.zeros(x.size(0), dtype=torch.bool, device=x.device)
    obs[observed] = True
    src, dst = edge_index
    keep = obs[src] & obs[dst]
    if int(keep.sum()) < 10:
        keep = torch.ones_like(src, dtype=torch.bool)
    src, dst = src[keep], dst[keep]
    if src.numel() > max_edges:
        perm = torch.randperm(src.numel(), device=x.device)[:max_edges]
        src, dst = src[perm], dst[perm]
    hn = F.normalize(h.float(), dim=1, eps=1e-12)
    xn = F.normalize(x.float(), dim=1, eps=1e-12)
    h_cos = (hn[src] * hn[dst]).sum(dim=1)
    x_cos = (xn[src] * xn[dst]).sum(dim=1)
    return float((h_cos.mean() - x_cos.mean()).abs().item())


@torch.no_grad()
def effective_rank_score(h: torch.Tensor) -> float:
    sample = min(h.size(0), 512)
    idx = torch.randperm(h.size(0), device=h.device)[:sample]
    z = h[idx].float()
    z = z - z.mean(dim=0, keepdim=True)
    try:
        s = torch.linalg.svdvals(z)
    except RuntimeError:
        return 0.0
    p = (s.square() / s.square().sum().clamp_min(1e-12)).clamp_min(1e-12)
    erank = torch.exp(-(p * p.log()).sum())
    return float((erank / min(z.shape)).clamp(max=1.0).item())


def standardize(v: torch.Tensor) -> torch.Tensor:
    return (v - v.mean()) / v.std(unbiased=False).clamp_min(1e-6)


@torch.no_grad()
def normalize_view(h: torch.Tensor) -> torch.Tensor:
    z = h.float()
    z = (z - z.mean(dim=0, keepdim=True)) / z.std(dim=0, keepdim=True).clamp_min(1e-6)
    return F.normalize(z, dim=1, eps=1e-12)
