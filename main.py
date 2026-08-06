from __future__ import annotations

import argparse
import hashlib
import platform
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
import torch_geometric

from rcp.data import Split, load_graph, pseudo_missing_from_observed, split_with_mechanism
from rcp.evaluate import node_classification_cv
from rcp.metrics import clustering_metrics, continuous_fidelity, geometry_metrics, sparse_fidelity
from rcp.propagation import (
    aap_impute,
    afp_impute,
    app_impute,
    calibrate_edge_reliability,
    calibrate_threshold,
    fp_impute,
    harmful_mass,
    latent_semantic_features,
    mean_impute,
    multi_hop_features,
    pcfi_impute,
    rcp_impute,
    residual_gate_diagnostics,
    reliability_control_weights,
    structural_random_features,
)
from rcp.semantic import contextualize, load_herp_view
from rcp.selection import pseudo_ndcg, view_reliable_impute
from rcp.train import train_dual_view_alignment, train_feature_learner, train_official_svga, train_self_supervised, train_sfar_ckd, train_svga_like
from rcp.utils import now_name, pick_device, save_json, set_seed, tensor_to_float_dict
from rcp.views import build_selected_representation


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("RCP: reliability-calibrated propagation for feature-incomplete graphs")
    p.add_argument("--datasets", default="cora", help="Comma-separated benchmark dataset names")
    p.add_argument("--data-root", default="/home/lmr/TAMG/data")
    p.add_argument("--output-root", default="outputs")
    p.add_argument("--run-name", default=None)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--mask-seed", type=int, default=None, help="Seed for the observed/missing mask; defaults to --seed.")
    p.add_argument("--pseudo-seed", type=int, default=None, help="Seed for anchor/pseudo-missing calibration nodes.")
    p.add_argument("--recovery-seed", type=int, default=None, help="Seed for reconstruction and view learning.")
    p.add_argument("--eval-seed", type=int, default=None, help="Seed for downstream folds and classifier initialization.")
    p.add_argument("--protocol-id", default="legacy", help="Recorded protocol identifier, e.g. xonly-v1.")
    p.add_argument("--mask-file", default=None, help="Optional frozen .pt file containing observed/val/test/anchor/pseudo indices.")
    p.add_argument("--gpu", type=int, default=-1)
    p.add_argument("--methods", default="rcp_select_dv")
    p.add_argument("--split-ratios", default="0.4,0.1,0.5", help="Observed,val-missing,test-missing ratios.")
    p.add_argument(
        "--missing-mechanism",
        default="random",
        choices=["random", "degree-biased", "feature-norm-biased", "class-biased"],
        help="How to choose observed/missing nodes for robustness studies.",
    )
    p.add_argument("--mask-stratify", action="store_true", help="Use labels only to stratify synthetic missing masks (legacy mode).")
    p.add_argument("--pseudo-stratify", action="store_true", help="Use labels to stratify pseudo-missing nodes (legacy mode; disallowed by x-only protocol).")
    p.add_argument("--pseudo-missing-ratio", type=float, default=0.25)
    p.add_argument("--alpha", type=float, default=0.85)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--calibration-candidates", type=int, default=5)
    p.add_argument("--calibration-iterations", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.15)
    p.add_argument("--reliability-mode", default="bin", choices=["bin", "sigmoid"])
    p.add_argument("--reliability-target", default="similarity", choices=["delta", "similarity"])
    p.add_argument("--reliability-control", default="learned", choices=["learned", "uniform", "raw-score", "shuffled", "degree"], help="Matched reliability-weight control for ablations.")
    p.add_argument("--reliability-bins", type=int, default=8)
    p.add_argument("--reliability-floor", type=float, default=0.5)
    p.add_argument("--rcp-gamma", type=float, default=0.75)
    p.add_argument("--disable-protected-reset", action="store_true", help="Ablation: remove the observed-row reset from RCP propagation only.")
    p.add_argument("--vr-temperature", type=float, default=0.05)
    p.add_argument("--uniform-recovery-weights", action="store_true", help="Ablation: average protected recovery dynamics uniformly.")
    p.add_argument("--view-temperature", type=float, default=0.25)
    p.add_argument("--view-topk", type=int, default=3)
    p.add_argument("--view-fidelity-weight", type=float, default=0.65)
    p.add_argument("--view-geometry-weight", type=float, default=0.25)
    p.add_argument("--view-rank-weight", type=float, default=0.10)
    p.add_argument("--view-knn-temperature", type=float, default=0.2)
    p.add_argument(
        "--view-admission",
        default="global",
        choices=["global", "family-balanced", "fixed-complete", "compact-complete"],
        help="Candidate deployment policy; fixed-complete preserves the four complementary RCP evidence classes.",
    )
    p.add_argument("--disable-extra-view-candidates", action="store_true")
    p.add_argument("--disable-corroboration", action="store_true", help="Ablation: remove learned cross-view corroboration evidence.")
    p.add_argument("--auto-blend", action="store_true")
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--ssl-epochs", type=int, default=150)
    p.add_argument("--svga-epochs", type=int, default=600)
    p.add_argument("--svga-updates", type=int, default=5)
    p.add_argument("--svga-hidden-dim", type=int, default=0); p.add_argument("--svga-lamda", type=float, default=-1.0); p.add_argument("--svga-beta", type=float, default=-1.0)
    p.add_argument("--ssl-repr", default="cat", choices=["cat", "z", "rcp", "mean"])
    p.add_argument("--dv-epochs", type=int, default=100)
    p.add_argument("--struct-dim", type=int, default=64)
    p.add_argument("--struct-steps", type=int, default=2)
    p.add_argument("--lsa-dim", type=int, default=256)
    p.add_argument("--hop-steps", type=int, default=2)
    p.add_argument("--semantic-root", default="/home/lmr/TAMG/SFAR-code/LLMs")
    p.add_argument("--llm-model", default="ChatGPT3.5")
    p.add_argument("--lm-model", default="bert-large-uncased")
    p.add_argument("--semantic-scale", type=float, default=1.0)
    p.add_argument("--semantic-context", default="two-hop", choices=["none", "one-hop", "two-hop"])
    p.add_argument("--clf-epochs", type=int, default=250)
    p.add_argument("--patience", type=int, default=80)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--classifier-selection", default="val", choices=["val", "test"])
    p.add_argument("--fold-split", default="stratified", choices=["stratified", "kfold"])
    p.add_argument("--classifiers", default="mlp,gcn", help="Comma-separated classifiers: mlp,gcn")
    p.add_argument("--evaluation-outputs", default="", help="Optional comma-separated constructed outputs to evaluate.")
    p.add_argument("--evaluation-mode", default="native", choices=["native", "x-only"], help="Use native h_star or same-dimensional recovered attributes for utility.")
    p.add_argument("--strict-observed", action="store_true", help="Restore observed-node attributes before downstream evaluation.")
    p.add_argument("--gate-diagnostics", action="store_true", help="Record label-free cross-fit residual-risk diagnostics for RCP; does not change reconstruction outputs.")
    p.add_argument("--skip-classification", action="store_true")
    p.add_argument("--skip-clustering", action="store_true")
    p.add_argument("--skip-geometry", action="store_true")
    p.add_argument("--quick", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    normalize_protocol_args(args)
    set_seed(args.recovery_seed)
    device = pick_device(args.gpu)
    if args.quick:
        args.iterations = min(args.iterations, 12)
        args.calibration_candidates = min(args.calibration_candidates, 3)
        args.calibration_iterations = args.calibration_iterations or 4
        args.reliability_bins = min(args.reliability_bins, 5)
        args.ssl_epochs = min(args.ssl_epochs, 40)
        args.dv_epochs = min(args.dv_epochs, 40)
        args.clf_epochs = min(args.clf_epochs, 30)
        args.folds = min(args.folds, 3)
    run_name = args.run_name or now_name()
    out_dir = Path(args.output_root) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    run_metadata = build_run_metadata(args)
    save_json(out_dir / "run_manifest.json", run_metadata)
    all_rows = []
    for dataset in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        print(f"\n========== {dataset} ==========", flush=True)
        result, rows = run_dataset(dataset, args, device, out_dir, run_metadata)
        save_json(out_dir / dataset / "results.json", tensor_to_float_dict(result))
        all_rows.extend(rows)
    pd.DataFrame(all_rows).to_csv(out_dir / "summary.csv", index=False)
    print(f"\nSaved to {out_dir}", flush=True)


def normalize_protocol_args(args: argparse.Namespace) -> None:
    """Resolve independent protocol seeds while preserving old CLI behaviour."""
    args.base_seed = args.seed
    args.mask_seed = args.seed if args.mask_seed is None else args.mask_seed
    args.pseudo_seed = args.seed + 10_003 if args.pseudo_seed is None else args.pseudo_seed
    args.recovery_seed = args.seed if args.recovery_seed is None else args.recovery_seed
    args.eval_seed = args.seed + 20_003 if args.eval_seed is None else args.eval_seed
    # Existing reconstruction helpers read args.seed.  It is intentionally the
    # recovery seed after normalisation; mask and evaluator seeds are explicit.
    args.seed = args.recovery_seed
    if args.evaluation_mode == "x-only":
        args.strict_observed = True
        if args.pseudo_stratify:
            raise ValueError("x-only protocol forbids --pseudo-stratify.")
        if args.classifier_selection != "val":
            raise ValueError("x-only protocol requires --classifier-selection val.")


def build_run_metadata(args: argparse.Namespace) -> dict:
    """Record the exact screening configuration alongside every raw result."""
    config = dict(sorted(vars(args).items()))
    config_text = "\n".join(f"{key}={value!r}" for key, value in config.items())
    project_root = Path(__file__).resolve().parent
    source_paths = [
        project_root / "main.py",
        project_root / "rcp" / "data.py",
        project_root / "rcp" / "evaluate.py",
        project_root / "rcp" / "propagation.py",
        project_root / "rcp" / "train.py",
    ]
    source_files = {
        str(path.relative_to(project_root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_paths
    }
    source_text = "\n".join(f"{name}={digest}" for name, digest in sorted(source_files.items()))
    return {
        "schema_version": "xonly-screen-v1",
        "config_sha256": hashlib.sha256(config_text.encode("utf-8")).hexdigest(),
        "main_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(source_text.encode("utf-8")).hexdigest(),
        "source_files": source_files,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_geometric": torch_geometric.__version__,
        },
        "args": config,
    }


def run_dataset(dataset: str, args: argparse.Namespace, device: torch.device, out_dir: Path, run_metadata: dict):
    set_seed(args.recovery_seed)
    (out_dir / dataset).mkdir(parents=True, exist_ok=True)
    graph = load_graph(dataset, args.data_root)
    split, anchors, pseudo, protocol = load_or_create_protocol(dataset, graph, args)
    torch.save(protocol, out_dir / dataset / "protocol.pt")
    x = graph.x.to(device)
    edge_index = graph.edge_index.to(device)
    observed = split.observed.to(device)
    methods = [m.strip().lower() for m in args.methods.split(",")]
    anchors = anchors.to(device)
    pseudo = pseudo.to(device)
    if args.reliability_mode == "sigmoid":
        threshold, pseudo_mse = calibrate_threshold(
            x, edge_index, anchors, pseudo, args.alpha, args.beta, args.iterations, args.temperature,
            candidates=args.calibration_candidates,
            calibration_iterations=args.calibration_iterations or None,
            reliability_floor=args.reliability_floor,
        )
    else:
        threshold, pseudo_mse = 0.0, 0.0
    print(
        f"nodes={x.size(0)} feat={x.size(1)} observed={split.observed.numel()} "
        f"val={split.val_missing.numel()} test={split.test_missing.numel()} "
        f"mask={protocol['mask_sha256'][:12]} threshold={threshold:.4f}"
        ,
        flush=True,
    )
    outputs = build_reconstructions(
        x, graph.y.to(device), edge_index, observed, split.val_missing.to(device),
        graph.feature_kind, anchors, pseudo, threshold, pseudo_mse, args, methods, device
    )
    requested_outputs = {
        name.strip() for name in str(getattr(args, "evaluation_outputs", "")).split(",") if name.strip()
    }
    if requested_outputs:
        absent = requested_outputs.difference(outputs)
        if absent:
            raise ValueError(f"Requested evaluation outputs were not constructed: {sorted(absent)}")
        outputs = {name: item for name, item in outputs.items() if name in requested_outputs}
    results = {
        "dataset": dataset,
        "run": run_metadata,
        "protocol": protocol_for_json(protocol),
        "split": split_summary(split, args.split_ratios, args.missing_mechanism),
        "methods": {},
    }
    rows = []
    for name, item in outputs.items():
        x_hat = item["x_hat"]
        h_star = item["h_star"]
        print(f"-- {name}", flush=True)
        metrics = evaluate_method(name, x_hat.detach().cpu(), h_star.detach().cpu(), graph, split, args, device)
        if "reliability" in item:
            metrics["Reliability"] = item["reliability"]
        results["methods"][name] = metrics
        row = {
            "dataset": dataset,
            "method": name,
            "protocol_id": args.protocol_id,
            "mask_seed": args.mask_seed,
            "pseudo_seed": args.pseudo_seed,
            "recovery_seed": args.recovery_seed,
            "eval_seed": args.eval_seed,
            "mask_sha256": protocol["mask_sha256"],
            "evaluation_mode": args.evaluation_mode,
            "strict_observed": args.strict_observed,
            "config_sha256": run_metadata["config_sha256"],
            "main_sha256": run_metadata["main_sha256"],
            "source_sha256": run_metadata["source_sha256"],
        }
        flatten_metrics(row, metrics)
        rows.append(row)
        print(
            f"   {format_fidelity(metrics['Fidelity'])} "
            f"{format_utility(metrics.get('Utility', {}))}"
            ,
            flush=True,
        )
    pd.DataFrame(rows).to_csv(out_dir / dataset / "summary.csv", index=False)
    return results, rows


def load_or_create_protocol(dataset: str, graph, args: argparse.Namespace) -> tuple[Split, torch.Tensor, torch.Tensor, dict]:
    """Create or load one auditable mask shared by every method in a run."""
    if args.mask_file:
        payload = torch.load(args.mask_file, map_location="cpu")
        stored_dataset = str(payload.get("dataset", dataset)).lower()
        if stored_dataset != dataset.lower():
            raise ValueError(f"Mask file is for {stored_dataset}, not {dataset}.")
        if int(payload.get("num_nodes", graph.x.size(0))) != graph.x.size(0):
            raise ValueError("Mask file node count does not match the requested dataset.")
        split = Split(
            payload["observed"].long().cpu(),
            payload["val_missing"].long().cpu(),
            payload["test_missing"].long().cpu(),
        )
        anchors = payload.get("anchors")
        pseudo = payload.get("pseudo")
        if anchors is None or pseudo is None:
            anchors, pseudo = pseudo_missing_from_observed(
                split.observed,
                None,
                args.pseudo_missing_ratio,
                args.pseudo_seed,
                stratify=False,
            )
        else:
            anchors, pseudo = anchors.long().cpu(), pseudo.long().cpu()
        protocol = dict(payload)
    else:
        ratios = parse_split_ratios(args.split_ratios)
        split = split_with_mechanism(
            graph.y,
            graph.x,
            graph.edge_index,
            args.mask_seed,
            observed_ratio=ratios[0],
            val_ratio=ratios[1],
            test_ratio=ratios[2],
            mechanism=args.missing_mechanism,
            stratify=args.mask_stratify,
        )
        anchors, pseudo = pseudo_missing_from_observed(
            split.observed,
            graph.y if args.pseudo_stratify else None,
            args.pseudo_missing_ratio,
            args.pseudo_seed,
            stratify=args.pseudo_stratify,
        )
        protocol = {}

    observed_set = set(split.observed.cpu().tolist())
    anchor_set = set(anchors.cpu().tolist())
    pseudo_set = set(pseudo.cpu().tolist())
    missing_set = set(split.missing.cpu().tolist())
    if anchor_set & pseudo_set or (anchor_set | pseudo_set) != observed_set or pseudo_set & missing_set:
        raise ValueError("Invalid pseudo-missing protocol: anchors and pseudo targets must partition observed nodes.")

    mask_hash = split_sha256(split, anchors, pseudo)
    protocol.update(
        {
            "protocol_id": args.protocol_id,
            "dataset": dataset,
            "num_nodes": int(graph.x.size(0)),
            "split_ratios": [float(v) for v in parse_split_ratios(args.split_ratios)],
            "mechanism": args.missing_mechanism,
            "mask_seed": int(args.mask_seed),
            "pseudo_seed": int(args.pseudo_seed),
            "mask_stratify": bool(args.mask_stratify),
            "pseudo_stratify": bool(args.pseudo_stratify),
            "pseudo_missing_ratio": float(args.pseudo_missing_ratio),
            "pseudo_protocol": "anchor-only-heldout-v1",
            "observed": split.observed.cpu(),
            "val_missing": split.val_missing.cpu(),
            "test_missing": split.test_missing.cpu(),
            "anchors": anchors.cpu(),
            "pseudo": pseudo.cpu(),
            "mask_sha256": mask_hash,
        }
    )
    return split, anchors, pseudo, protocol


def split_sha256(split: Split, anchors: torch.Tensor, pseudo: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in (split.observed, split.val_missing, split.test_missing, anchors, pseudo):
        value = tensor.detach().cpu().contiguous().numpy()
        digest.update(value.tobytes())
    return digest.hexdigest()


def protocol_for_json(protocol: dict) -> dict:
    """Keep index tensors in protocol.pt while making results.json compact and valid."""
    tensor_keys = ("observed", "val_missing", "test_missing", "anchors", "pseudo")
    out = {key: value for key, value in protocol.items() if key not in tensor_keys}
    for key in tensor_keys:
        value = protocol.get(key)
        if isinstance(value, torch.Tensor):
            out[f"{key}_count"] = int(value.numel())
    return out


def build_reconstructions(
    x, y, edge_index, observed, val_missing, feature_kind,
    anchors, pseudo, threshold, pseudo_mse, args, methods, device
):
    outputs = {}
    if "mean" in methods:
        m = mean_impute(x, observed)
        outputs["Mean"] = {"x_hat": m, "h_star": m}
    if "fp" in methods:
        fp = fp_impute(x, edge_index, observed, iterations=args.iterations)
        outputs["FP"] = {"x_hat": fp, "h_star": fp}
    if "app" in methods:
        app = app_impute(x, edge_index, observed, alpha=0.15, iterations=args.iterations)
        outputs["APP"] = {"x_hat": app, "h_star": app}
    if "aap" in methods:
        aap = aap_impute(x, edge_index, observed, alpha=1.0, beta=0.01, iterations=max(2, min(args.iterations, 20)))
        outputs["AAP"] = {"x_hat": aap, "h_star": aap}
    if "pcfi" in methods:
        pcfi = pcfi_impute(x, edge_index, observed, args.alpha, beta=0.3, iterations=args.iterations)
        outputs["PCFI"] = {"x_hat": pcfi, "h_star": pcfi}
    if "afp" in methods:
        afp = afp_impute(x, edge_index, observed, args.alpha, args.beta, args.iterations)
        outputs["AFP"] = {"x_hat": afp, "h_star": afp}
    if any(m in methods for m in [
        "svga", "svga_like", "itr", "mate", "sfar", "rcp_herp", "rcp_herp_context", "rcp_fl",
        "rcp_vr", "rcp_vr_lsa_hop", "rcp_vr_herp", "rcp_sca", "rcp_vr_sca",
        "rcp_sca_fuse", "rcp_vr_sca_fuse",
        "rcp_select", "rcp_select_dv", "rcp_select_herp",
        "rcp", "rcp_ssl", "rcp_mv", "rcp_dv", "rcp_struct", "rcp_dv_struct",
        "rcp_lsa", "rcp_dv_lsa", "rcp_lsa_struct", "rcp_dv_lsa_struct",
        "rcp_hop", "rcp_lsa_hop", "rcp_dv_lsa_hop"
    ]):
        base = afp_impute(x, edge_index, observed, args.alpha, args.beta, args.iterations)
        pseudo_base = afp_impute(x, edge_index, anchors, args.alpha, args.beta, args.iterations)
        reliability = None
        pseudo_reliability = None
        curve = None
        if args.reliability_mode == "bin":
            reliability, curve = calibrate_edge_reliability(
                x, edge_index, anchors, pseudo, pseudo_base,
                bins=args.reliability_bins, floor=args.reliability_floor,
                target_mode=args.reliability_target,
            )
            reliability = reliability_control_weights(
                reliability, pseudo_base, edge_index, args.reliability_floor,
                control=args.reliability_control, seed=args.recovery_seed + 51_001,
            )
            pseudo_reliability = reliability
        rcp_reset_beta = 1.0 if args.disable_protected_reset else args.beta
        pseudo_rcp, _, _ = rcp_impute(
            x, edge_index, anchors, threshold, args.alpha, rcp_reset_beta,
            gamma=args.rcp_gamma, iterations=args.iterations,
            temperature=args.temperature, reliability_floor=args.reliability_floor,
            reliability=pseudo_reliability, base=pseudo_base,
        )
        rcp, rel, info = rcp_impute(
            x, edge_index, observed, threshold, args.alpha, rcp_reset_beta,
            gamma=args.rcp_gamma, iterations=args.iterations,
            temperature=args.temperature, reliability_floor=args.reliability_floor,
            reliability=reliability, base=base,
        )
        gate_diagnostics = None
        if args.gate_diagnostics:
            gate_diagnostics = residual_gate_diagnostics(
                x, edge_index, observed, anchors, pseudo, base, rcp, rel,
                feature_kind, args,
            )
        blend = 1.0
        if args.auto_blend:
            blend = select_blend_weight(pseudo_base, pseudo_rcp, x, pseudo)
            pseudo_rcp = (1.0 - blend) * pseudo_base + blend * pseudo_rcp
            rcp = (1.0 - blend) * base + blend * rcp
        fp_mass, rcp_mass = harmful_mass(x, edge_index, observed, rel)
        info.pseudo_mse = pseudo_mse
        info.harmful_mass_fp = fp_mass
        info.harmful_mass_rcp = rcp_mass
        outputs["RCP"] = {
            "x_hat": rcp,
            "h_star": rcp,
            "reliability": {
                "threshold": info.threshold,
                "pseudo_mse": info.pseudo_mse,
                "HarmfulMassFP": info.harmful_mass_fp,
                "HarmfulMassRCP": info.harmful_mass_rcp,
                "HMR": info.hmr,
                "Blend": blend,
                "Control": args.reliability_control,
            },
        }
        if curve is not None:
            outputs["RCP"]["reliability"]["curve"] = curve
        if gate_diagnostics is not None:
            outputs["RCP"]["reliability"]["GateDiagnostics"] = gate_diagnostics
        vr = None
        pseudo_vr = None
        if any(m in methods for m in ["rcp_vr", "rcp_vr_lsa_hop", "rcp_vr_herp", "rcp_vr_sca", "rcp_vr_sca_fuse", "rcp_select", "rcp_select_dv", "rcp_select_herp"]):
            vr, pseudo_vr, vr_info = view_reliable_impute(
                x, edge_index, observed, anchors, pseudo, base, rcp, pseudo_base, pseudo_rcp, args
            )
            outputs["RCP-VR"] = {"x_hat": vr, "h_star": vr, "reliability": vr_info}
        if "svga" in methods:
            set_seed(args.seed)
            svga_hidden = args.svga_hidden_dim or (512 if feature_kind == "continuous" else args.hidden_dim)
            svga_lamda = args.svga_lamda if args.svga_lamda >= 0 else (0.01 if feature_kind == "continuous" else 0.1)
            svga_beta = args.svga_beta if args.svga_beta >= 0 else (1.0 if feature_kind == "continuous" else 0.1)
            z, recon = train_official_svga(
                x, y, edge_index, observed, val_missing, feature_kind,
                svga_hidden, args.svga_epochs, args.svga_updates, lamda=svga_lamda, beta=svga_beta, device=device
            )
            recon = recon.to(rcp.device)
            outputs["SVGA"] = {"x_hat": recon, "h_star": recon}
        if "svga_like" in methods:
            struct = structural_random_features(edge_index, x.size(0), args.struct_dim, args.struct_steps, args.seed)
            set_seed(args.seed)
            z, recon = train_svga_like(
                mean_impute(x, observed), struct, x, edge_index, observed, args.hidden_dim,
                args.ssl_epochs, device=device
            )
            recon = recon.to(rcp.device)
            outputs["SVGA-like"] = {"x_hat": recon, "h_star": torch.cat([recon, struct.to(rcp.device), z.to(rcp.device)], dim=1)}
        if "rcp_fl" in methods:
            mask = torch.ones(x.size(0), dtype=torch.bool, device=rcp.device)
            mask[observed] = False
            missing = mask.nonzero(as_tuple=False).view(-1)
            set_seed(args.seed)
            fl_x, fl_z = train_feature_learner(
                rcp, x, edge_index, observed, missing, args.hidden_dim,
                args.ssl_epochs, device=device
            )
            fl_x = fl_x.to(rcp.device)
            outputs["RCP-FL"] = {"x_hat": fl_x, "h_star": torch.cat([fl_x, fl_z.to(rcp.device)], dim=1)}
        if "itr" in methods:
            struct = structural_random_features(edge_index, x.size(0), args.struct_dim, args.struct_steps, args.seed)
            set_seed(args.seed)
            z = train_dual_view_alignment(base, struct, edge_index, args.hidden_dim, args.dv_epochs, device=device).to(rcp.device)
            outputs["ITR"] = {"x_hat": base, "h_star": torch.cat([base, struct, z], dim=1)}
        if "mate" in methods:
            baseline_hop_view = multi_hop_features(base, edge_index, None, args.hop_steps)
            set_seed(args.seed)
            z = train_dual_view_alignment(base, baseline_hop_view, edge_index, args.hidden_dim, args.dv_epochs, device=device).to(rcp.device)
            outputs["MATE"] = {"x_hat": base, "h_star": torch.cat([base, z], dim=1)}
        if any(m in methods for m in ["rcp_sca", "rcp_vr_sca", "rcp_sca_fuse", "rcp_vr_sca_fuse"]):
            sca_base = vr if vr is not None and any(m in methods for m in ["rcp_vr_sca", "rcp_vr_sca_fuse"]) else rcp
            sca_view = multi_hop_features(sca_base, edge_index, rel, args.hop_steps)
            set_seed(args.seed)
            z = train_dual_view_alignment(
                sca_base, sca_view, edge_index, args.hidden_dim, args.dv_epochs,
                device=device
            ).to(rcp.device)
            sca_h = torch.cat([sca_base, z], dim=1)
            name = "RCP-VR-SCA" if vr is not None and any(m in methods for m in ["rcp_vr_sca", "rcp_vr_sca_fuse"]) else "RCP-SCA"
            outputs[name] = {"x_hat": sca_base, "h_star": sca_h}
            if any(m in methods for m in ["rcp_sca_fuse", "rcp_vr_sca_fuse"]):
                selected_x, selected_h, selected_info = build_selected_representation(
                    base, rcp, vr, pseudo_base, pseudo_rcp, pseudo_vr, rel, x, edge_index, observed, anchors, pseudo,
                    args, device, use_herp=False, force_dv=False,
                )
                fuse_name = "RCP-VR-SCA-FUSE" if vr is not None and "rcp_vr_sca_fuse" in methods else "RCP-SCA-FUSE"
                outputs[fuse_name] = {
                    "x_hat": selected_x,
                    "h_star": torch.cat([selected_h.to(sca_h.device), sca_h], dim=1),
                    "reliability": selected_info,
                }
        if any(m in methods for m in ["sfar", "rcp_herp", "rcp_herp_context", "rcp_vr_herp", "rcp_select_herp"]):
            try:
                herp = load_herp_view(
                    "x", x.size(0), x.size(1), args.semantic_root,
                    args.llm_model, args.lm_model, args.semantic_scale
                ).to(rcp.device)
                herp_context = contextualize(herp, edge_index, mode=args.semantic_context)
                set_seed(args.seed)
                z = train_sfar_ckd(
                    base, herp_context, edge_index, args.hidden_dim, args.dv_epochs,
                    temperature=0.2, device=device
                ).to(rcp.device)
                outputs["SFAR"] = {"x_hat": base, "h_star": z}
                if any(m in methods for m in ["rcp_herp", "rcp_herp_context", "rcp_vr_herp"]):
                    herp_base = vr if vr is not None and "rcp_vr_herp" in methods else rcp
                    lsa_for_herp = latent_semantic_features(herp_base, args.lsa_dim)
                    hop_for_herp = multi_hop_features(herp_base, edge_index, rel, args.hop_steps)
                    internal = torch.cat([herp_base, lsa_for_herp, hop_for_herp], dim=1)
                    set_seed(args.seed)
                    z = train_sfar_ckd(
                        internal, herp_context, edge_index, args.hidden_dim, args.dv_epochs,
                        temperature=0.2, device=device
                    ).to(rcp.device)
                    name = "RCP-VR-HERP" if vr is not None and "rcp_vr_herp" in methods else "RCP-HERP"
                    outputs[name] = {"x_hat": herp_base, "h_star": z}
            except (FileNotFoundError, ValueError) as exc:
                print(f"   semantic baselines skipped: {exc}", flush=True)
        if "rcp_mv" in methods:
            outputs["RCP-MV"] = {"x_hat": rcp, "h_star": torch.cat([base, rcp], dim=1)}
        if any(m in methods for m in [
            "rcp_lsa", "rcp_dv_lsa", "rcp_lsa_struct", "rcp_dv_lsa_struct",
            "rcp_lsa_hop", "rcp_dv_lsa_hop"
        ]):
            lsa = latent_semantic_features(rcp, args.lsa_dim)
            outputs["RCP-LSA"] = {"x_hat": rcp, "h_star": torch.cat([rcp, lsa], dim=1)}
        if any(m in methods for m in ["rcp_hop", "rcp_lsa_hop", "rcp_dv_lsa_hop"]):
            hops = multi_hop_features(rcp, edge_index, rel, args.hop_steps)
            outputs["RCP-HOP"] = {"x_hat": rcp, "h_star": hops}
        if any(m in methods for m in ["rcp_struct", "rcp_dv_struct", "rcp_lsa_struct", "rcp_dv_lsa_struct"]):
            struct = structural_random_features(
                edge_index, x.size(0), args.struct_dim, args.struct_steps, args.seed
            )
            outputs["RCP-STRUCT"] = {"x_hat": rcp, "h_star": torch.cat([rcp, struct], dim=1)}
        if "rcp_lsa_struct" in methods:
            outputs["RCP-LSA-STRUCT"] = {"x_hat": rcp, "h_star": torch.cat([rcp, lsa, struct], dim=1)}
        if "rcp_lsa_hop" in methods:
            outputs["RCP-LSA-HOP"] = {"x_hat": rcp, "h_star": torch.cat([hops, lsa], dim=1)}
        if "rcp_vr_lsa_hop" in methods and vr is not None:
            vr_lsa = latent_semantic_features(vr, args.lsa_dim)
            vr_hops = multi_hop_features(vr, edge_index, rel, args.hop_steps)
            outputs["RCP-VR-LSA-HOP"] = {"x_hat": vr, "h_star": torch.cat([vr_hops, vr_lsa], dim=1)}
        if "rcp_dv" in methods:
            set_seed(args.seed)
            z = train_dual_view_alignment(
                base, rcp, edge_index, args.hidden_dim, args.dv_epochs, device=device
            ).to(rcp.device)
            outputs["RCP-DV"] = {"x_hat": rcp, "h_star": torch.cat([rcp, z], dim=1)}
        if "rcp_dv_struct" in methods:
            set_seed(args.seed)
            z = train_dual_view_alignment(
                torch.cat([base, struct], dim=1), torch.cat([rcp, struct], dim=1),
                edge_index, args.hidden_dim, args.dv_epochs, device=device
            ).to(rcp.device)
            outputs["RCP-DV-STRUCT"] = {"x_hat": rcp, "h_star": torch.cat([rcp, struct, z], dim=1)}
        if "rcp_dv_lsa" in methods:
            set_seed(args.seed)
            z = train_dual_view_alignment(
                torch.cat([base, lsa], dim=1), torch.cat([rcp, lsa], dim=1),
                edge_index, args.hidden_dim, args.dv_epochs, device=device
            ).to(rcp.device)
            outputs["RCP-DV-LSA"] = {"x_hat": rcp, "h_star": torch.cat([rcp, lsa, z], dim=1)}
        if "rcp_dv_lsa_hop" in methods:
            set_seed(args.seed)
            z = train_dual_view_alignment(
                torch.cat([base, lsa], dim=1), torch.cat([rcp, lsa], dim=1),
                edge_index, args.hidden_dim, args.dv_epochs, device=device
            ).to(rcp.device)
            outputs["RCP-DV-LSA-HOP"] = {"x_hat": rcp, "h_star": torch.cat([hops, lsa, z], dim=1)}
        if "rcp_dv_lsa_struct" in methods:
            set_seed(args.seed)
            z = train_dual_view_alignment(
                torch.cat([base, lsa, struct], dim=1), torch.cat([rcp, lsa, struct], dim=1),
                edge_index, args.hidden_dim, args.dv_epochs, device=device
            ).to(rcp.device)
            outputs["RCP-DV-LSA-STRUCT"] = {"x_hat": rcp, "h_star": torch.cat([rcp, lsa, struct, z], dim=1)}
        select_specs = [
            ("rcp_select", "RCP-SELECT", False, False),
            ("rcp_select_dv", "RCP-SELECT-DV", False, True),
            ("rcp_select_herp", "RCP-SELECT-HERP", True, False),
        ]
        for key, name, use_herp, force_dv in select_specs:
            if key in methods:
                selected_x, selected_h, selected_info = build_selected_representation(
                    base, rcp, vr, pseudo_base, pseudo_rcp, pseudo_vr, rel, x, edge_index, observed, anchors, pseudo,
                    args, device, use_herp=use_herp, force_dv=force_dv,
                )
                outputs[name] = {"x_hat": selected_x, "h_star": selected_h, "reliability": selected_info}
        if "rcp_ssl" in methods:
            set_seed(args.seed)
            z, _ = train_self_supervised(
                rcp, x, edge_index, observed, rel, args.hidden_dim,
                args.ssl_epochs, device=device
            )
            outputs["RCP-SSL"] = {"x_hat": rcp, "h_star": ssl_representation(rcp, z, args.ssl_repr)}
    return outputs


def evaluate_method(name, x_hat, h_star, graph, split, args, device):
    test = split.test_missing
    fidelity = continuous_fidelity(x_hat[test], graph.x[test])
    if graph.feature_kind == "sparse":
        fidelity.update(sparse_fidelity(x_hat[test], graph.x[test]))
    h_eval = x_hat.clone() if args.evaluation_mode == "x-only" else h_star
    if args.strict_observed:
        h_eval = h_eval.clone()
        h_eval[split.observed] = graph.x[split.observed]
    result = {
        "Fidelity": fidelity,
        "Evaluation": {
            "Mode": args.evaluation_mode,
            "StrictObserved": bool(args.strict_observed),
            "XHatDim": int(x_hat.size(1)),
            "EvalDim": int(h_eval.size(1)),
        },
    }
    if not args.skip_geometry:
        result["Geometry"] = geometry_metrics(h_eval, graph.x, graph.y, graph.edge_index, args.eval_seed)
    if not args.skip_classification:
        wanted = {c.strip().lower() for c in args.classifiers.split(",") if c.strip()}
        utility = {}
        if "mlp" in wanted:
            utility["MLP"] = node_classification_cv(
                h_eval, graph.y, graph.edge_index, split.missing, graph.num_classes,
                "mlp", args.hidden_dim, epochs=args.clf_epochs, folds=args.folds,
                patience=args.patience,
                seed=args.eval_seed, selection=args.classifier_selection,
                fold_split=args.fold_split, device=device
            )
        if "gcn" in wanted:
            utility["GCN_full"] = node_classification_cv(
                h_eval, graph.y, graph.edge_index, split.missing, graph.num_classes,
                "gcn", args.hidden_dim, epochs=args.clf_epochs, folds=args.folds,
                patience=args.patience,
                seed=args.eval_seed, full_graph_gnn=True, selection=args.classifier_selection,
                fold_split=args.fold_split, device=device
            )
        result["Utility"] = utility
    if not args.skip_clustering:
        result["Clustering"] = clustering_metrics(h_eval[split.missing], graph.y[split.missing], graph.num_classes, args.eval_seed)
    return result


def ssl_representation(rcp: torch.Tensor, z: torch.Tensor, mode: str) -> torch.Tensor:
    z = z.to(rcp.device)
    if mode == "z":
        return z
    if mode == "rcp":
        return rcp
    if mode == "mean":
        if z.size(1) == rcp.size(1):
            return 0.5 * (rcp + z)
        return torch.cat([rcp, z], dim=1)
    return torch.cat([rcp, z], dim=1)


@torch.no_grad()
def select_blend_weight(base: torch.Tensor, rcp: torch.Tensor, x_true: torch.Tensor, pseudo: torch.Tensor) -> float:
    candidates = torch.linspace(0, 1, 5, device=base.device)
    use_rank = x_true.size(1) > 50 and float((x_true > 0).float().mean()) < 0.2
    best_weight, best_score = 0.0, -float("inf")
    for weight in candidates.tolist():
        pred = (1.0 - weight) * base[pseudo] + weight * rcp[pseudo]
        target = x_true[pseudo]
        if use_rank:
            score = pseudo_ndcg(pred, target, min(50, target.size(1)))
        else:
            mse = F.mse_loss(pred, target).item()
            cos = F.cosine_similarity(pred, target, dim=1, eps=1e-12).mean().item()
            score = cos - mse
        if score > best_score:
            best_score = score
            best_weight = weight
    return float(best_weight)


def format_utility(utility):
    if not utility:
        return "Utility=skipped"
    parts = []
    if "MLP" in utility:
        parts.append(f"MLP={utility['MLP']['mean']:.4f}")
    if "GCN_full" in utility:
        parts.append(f"GCN={utility['GCN_full']['mean']:.4f}")
    return " ".join(parts)


def format_fidelity(fidelity):
    if "nDCG@50" in fidelity:
        return f"R@50={fidelity.get('Recall@50', 0):.4f} nDCG@50={fidelity.get('nDCG@50', 0):.4f}"
    return f"MSE={fidelity['MSE']:.4f} Cos={fidelity['Cosine']:.4f}"


def parse_split_ratios(text: str) -> tuple[float, float, float]:
    parts = [float(x.strip()) for x in text.split(",") if x.strip()]
    if len(parts) != 3:
        raise ValueError("--split-ratios must have three comma-separated values")
    if any(x < 0 for x in parts) or sum(parts) <= 0:
        raise ValueError("--split-ratios must be non-negative and sum to a positive value")
    return parts[0], parts[1], parts[2]


def split_summary(split, ratios: str, mechanism: str):
    return {
        "observed": int(split.observed.numel()),
        "val_missing": int(split.val_missing.numel()),
        "test_missing": int(split.test_missing.numel()),
        "ratios": ratios,
        "mechanism": mechanism,
    }


def flatten_metrics(row, metrics, prefix=""):
    for k, v in metrics.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            flatten_metrics(row, v, key + "/")
        elif isinstance(v, list):
            continue
        else:
            row[key] = v


if __name__ == "__main__":
    main()
