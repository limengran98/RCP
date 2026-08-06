from __future__ import annotations

import torch

from .propagation import latent_semantic_features, multi_hop_features
from .selection import view_reliable_representation
from .semantic import contextualize, load_herp_view
from .train import train_dual_view_alignment, train_sfar_ckd
from .utils import set_seed


def build_selected_representation(
    base: torch.Tensor,
    rcp: torch.Tensor,
    vr: torch.Tensor | None,
    pseudo_base: torch.Tensor,
    pseudo_rcp: torch.Tensor,
    pseudo_vr: torch.Tensor | None,
    rel: torch.Tensor,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    observed: torch.Tensor,
    anchors: torch.Tensor,
    pseudo: torch.Tensor,
    args,
    device: torch.device,
    use_herp: bool = False,
    force_dv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Construct final views and score them only through anchor-only twins."""

    def candidate_bank(anchor_state: torch.Tensor, recovery_state: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        lsa = latent_semantic_features(recovery_state, args.lsa_dim)
        hops = multi_hop_features(recovery_state, edge_index, rel, args.hop_steps)
        compact_hops = None
        if getattr(args, "view_admission", "global") == "compact-complete":
            # Propagate in the low-rank semantic space so structural evidence
            # remains bounded even when the raw attribute width is large.
            compact_hops = multi_hop_features(lsa, edge_index, rel, args.hop_steps)
        bank = {
            "AFP": anchor_state,
            "RCP": recovery_state,
            "LSA": torch.cat([recovery_state, lsa], dim=1),
            "HOP": hops,
            "LSA-HOP": torch.cat([hops, lsa], dim=1),
        }
        if not getattr(args, "disable_extra_view_candidates", False):
            residual = recovery_state - anchor_state
            bank.update(
                {
                    "BASE-RCP": torch.cat([anchor_state, recovery_state], dim=1),
                    "RESIDUAL": torch.cat([recovery_state, residual], dim=1),
                    "LSA-HOP-RES": torch.cat([hops, lsa, residual], dim=1),
                }
            )

        if not bool(getattr(args, "disable_corroboration", False)):
            set_seed(args.seed)
            dv = train_dual_view_alignment(
                torch.cat([anchor_state, lsa], dim=1),
                torch.cat([recovery_state, lsa], dim=1),
                edge_index,
                args.hidden_dim,
                args.dv_epochs,
                device=device,
            ).to(recovery_state.device)
            bank["DV-LSA-HOP"] = torch.cat([hops, lsa, dv], dim=1)
            if compact_hops is not None:
                bank["STRUCT-LOWRANK"] = compact_hops
                bank["DV"] = dv

            set_seed(args.seed)
            sca_z = train_dual_view_alignment(
                recovery_state,
                hops,
                edge_index,
                args.hidden_dim,
                args.dv_epochs,
                device=device,
            ).to(recovery_state.device)
            bank["SCA"] = torch.cat([recovery_state, sca_z], dim=1)
            if compact_hops is not None:
                bank["SCA-Z"] = sca_z
        return bank, lsa, hops

    selected_base = vr if vr is not None else rcp
    pseudo_selected_base = pseudo_vr if vr is not None else pseudo_rcp
    if pseudo_selected_base is None:
        raise ValueError("A pseudo candidate bank is required for representation selection.")

    candidates, lsa, hops = candidate_bank(base, selected_base)
    pseudo_candidates, pseudo_lsa, pseudo_hops = candidate_bank(pseudo_base, pseudo_selected_base)

    info_extra: dict[str, object] = {}
    if use_herp:
        try:
            herp = load_herp_view(
                "x", x.size(0), x.size(1), args.semantic_root,
                args.llm_model, args.lm_model, args.semantic_scale
            ).to(selected_base.device)
            herp_context = contextualize(herp, edge_index, mode=args.semantic_context)
            set_seed(args.seed)
            final_herp = train_sfar_ckd(
                torch.cat([selected_base, lsa, hops], dim=1), herp_context, edge_index,
                args.hidden_dim, args.dv_epochs, temperature=0.2, device=device,
            ).to(selected_base.device)
            set_seed(args.seed)
            pseudo_herp = train_sfar_ckd(
                torch.cat([pseudo_selected_base, pseudo_lsa, pseudo_hops], dim=1), herp_context, edge_index,
                args.hidden_dim, args.dv_epochs, temperature=0.2, device=device,
            ).to(selected_base.device)
            candidates["HERP-CKD"] = final_herp
            pseudo_candidates["HERP-CKD"] = pseudo_herp
        except (FileNotFoundError, ValueError) as exc:
            info_extra["HERPSkipped"] = str(exc)

    force_names = ("DV-LSA-HOP", "SCA") if force_dv and not bool(getattr(args, "disable_corroboration", False)) else ()
    h_star, info = view_reliable_representation(
        candidates, pseudo_candidates, x, edge_index, anchors, pseudo, args, force_names=force_names
    )
    info.update(info_extra)
    return selected_base, h_star, info
