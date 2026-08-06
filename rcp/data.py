from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch_geometric.datasets import (
    Actor,
    Amazon,
    AttributedGraphDataset,
    Coauthor,
    Flickr,
    HeterophilousGraphDataset,
    Planetoid,
    Twitch,
    WebKB,
    WikiCS,
    WikipediaNetwork,
)
from torch_geometric.utils import to_networkx, to_undirected
from torch_geometric.utils import degree


@dataclass(frozen=True)
class Split:
    observed: torch.Tensor
    val_missing: torch.Tensor
    test_missing: torch.Tensor

    @property
    def missing(self) -> torch.Tensor:
        return torch.cat([self.val_missing, self.test_missing], dim=0)


@dataclass
class GraphBundle:
    name: str
    x: torch.Tensor
    y: torch.Tensor
    edge_index: torch.Tensor
    num_classes: int
    feature_kind: str


def load_graph(name: str, root: str = "/home/lmr/TAMG/data") -> GraphBundle:
    key = name.lower().replace("-", "_")
    root_path = Path(root)
    if key == "cora":
        ds = Planetoid(str(root_path), "Cora")
    elif key in {"citeseer", "cite"}:
        ds = Planetoid(str(root_path), "Citeseer")
        key = "citeseer"
    elif key in {"amac", "amazon_computers", "computers"}:
        ds = Amazon(str(root_path / "Amazon"), "Computers")
        key = "amac"
    elif key in {"amap", "amazon_photo", "photo"}:
        ds = Amazon(str(root_path / "Amazon"), "Photo")
        key = "amap"
    elif key in {"minesweeper", "amazon_ratings", "roman_empire"}:
        ds = HeterophilousGraphDataset(str(root_path), key)
    elif key in {"questions", "tolokers"}:
        ds = HeterophilousGraphDataset(str(root_path), key)
    elif key in {"pubmed", "pub_med"}:
        # Historical local cache uses ``Pubmed/PubMed`` whereas newer PyG
        # defaults to ``PubMed`` directly under root.  Prefer the cache to
        # prevent an unnecessary network download during reproducible runs.
        pubmed_root = root_path / "Pubmed" if (root_path / "Pubmed" / "PubMed").exists() else root_path
        ds = Planetoid(str(pubmed_root), "PubMed")
        key = "pubmed"
    elif key in {"coauthor_cs", "cs"}:
        ds = Coauthor(str(root_path), "CS")
        key = "coauthor_cs"
    elif key == "actor":
        ds = Actor(str(root_path / "Actor"))
    elif key in {"chameleon", "squirrel"}:
        ds = WikipediaNetwork(str(root_path / "WikipediaNetwork"), key)
    elif key in {"cornell", "texas", "wisconsin"}:
        ds = WebKB(str(root_path / "WebKB"), key.capitalize())
    elif key in {"wikics", "wiki_cs"}:
        # Freeze PyG's graph-direction behaviour across versions.  The
        # loader below also canonicalises all graphs with ``to_undirected``.
        ds = WikiCS(str(root_path / "WikiCS"), is_undirected=True)
        key = "wikics"
    elif key == "flickr":
        ds = Flickr(str(root_path / "Flickr"))
    elif key in {"electric", "air", "tadpole"}:
        path = _gnnmim_data_path(key, root_path)
        data = torch.load(path, map_location="cpu")
        if key == "electric":
            # Match the GNNmim loader: append degree and clustering features.
            deg = degree(data.edge_index[0], data.num_nodes).view(-1, 1)
            try:
                import networkx as nx

                graph_nx = to_networkx(data, to_undirected=True)
                clustering = torch.tensor([nx.clustering(graph_nx, i) for i in range(data.num_nodes)]).view(-1, 1)
                data.x = torch.cat([data.x, deg, clustering], dim=1)
            except Exception:
                data.x = torch.cat([data.x, deg], dim=1)
        x = data.x.float()
        y = data.y.long().view(-1)
        edge_index = to_undirected(data.edge_index.long(), num_nodes=x.size(0))
        return GraphBundle(key, x, y, edge_index, int(y.max().item() + 1), infer_feature_kind(x))
    elif key in {"facebook", "blogcatalog", "attributed_flickr", "ppi"}:
        pyg_name = {"facebook": "Facebook", "blogcatalog": "BlogCatalog", "attributed_flickr": "Flickr", "ppi": "PPI"}[key]
        ds = AttributedGraphDataset(str(root_path / "Attributed"), pyg_name)
        key = "flickr_attr" if key == "attributed_flickr" else key
    elif key.startswith("twitch_"):
        ds = Twitch(str(root_path / "Twitch"), key.split("_", 1)[1].upper())
    elif key in {"twitch", "twitch_en"}:
        ds = Twitch(str(root_path / "Twitch"), "EN")
        key = "twitch_en"
    elif key in {"ogbn_arxiv", "ogbn_products"}:
        try:
            from ogb.nodeproppred import PygNodePropPredDataset
        except ImportError:
            # Reuse an existing PyG-processed OGB cache when the optional OGB
            # package is absent from the experiment environment.
            cache_candidates = [
                root_path / key / "processed" / "geometric_data_processed.pt",
                root_path / key.replace("_", "-") / "processed" / "geometric_data_processed.pt",
                root_path / "ogb" / key / "processed" / "geometric_data_processed.pt",
            ]
            cache = next((item for item in cache_candidates if item.exists()), None)
            if cache is None:
                raise ImportError("Neither ogb nor a local processed OGB cache is available.")
            data, _ = torch.load(cache, map_location="cpu")
            x = data.x.float()
            y = data.y.long().view(-1)
            edge_index = to_undirected(data.edge_index.long(), num_nodes=x.size(0))
            return GraphBundle(key, x, y, edge_index, int(y.max().item() + 1), infer_feature_kind(x))
        ds = PygNodePropPredDataset(name=key.replace("_", "-"), root=str(root_path / "ogb"))
    else:
        raise ValueError(
            "Use one of: cora, citeseer, pubmed, coauthor-cs, amac, amap, "
            "minesweeper, amazon-ratings, roman-empire, questions, tolokers, "
            "actor, chameleon, squirrel, cornell, texas, wisconsin, wikics, "
            "facebook, blogcatalog, flickr, attributed-flickr, ppi, twitch-en, "
            "electric, air, tadpole, ogbn-arxiv, ogbn-products."
        )
    data = ds[0]
    x = data.x.float()
    y = data.y.long().view(-1)
    edge_index = to_undirected(data.edge_index, num_nodes=x.size(0))
    return GraphBundle(key, x, y, edge_index, int(y.max().item() + 1), infer_feature_kind(x))


def _gnnmim_data_path(key: str, root_path: Path) -> Path:
    candidates = [
        root_path / f"{key}.pt",
        root_path / "gnnmim" / f"{key}.pt",
        Path("/home/lmr/TAMG/gnnmim-main/data") / f"{key}.pt",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not find GNNmim dataset file for {key}; checked {candidates}.")


def infer_feature_kind(x: torch.Tensor) -> str:
    values = x.detach()
    binary_like = bool(((values == 0) | (values == 1)).float().mean() > 0.995)
    sparse = float((values != 0).float().mean()) < 0.2
    return "sparse" if binary_like or sparse else "continuous"


def split_40_10_50(y: torch.Tensor, seed: int = 11) -> Split:
    return split_by_ratios(y, seed=seed, observed_ratio=0.4, val_ratio=0.1, test_ratio=0.5)


def split_by_ratios(
    y: torch.Tensor,
    seed: int = 11,
    observed_ratio: float = 0.4,
    val_ratio: float = 0.1,
    test_ratio: float = 0.5,
    stratify: bool = True,
) -> Split:
    total = observed_ratio + val_ratio + test_ratio
    if total <= 0:
        raise ValueError("split ratios must sum to a positive value")
    observed_ratio = observed_ratio / total
    val_ratio = val_ratio / total
    idx = np.arange(y.numel())
    labels = y.cpu().numpy()
    split_labels = labels if stratify else None
    try:
        observed, missing = train_test_split(
            idx, train_size=observed_ratio, random_state=seed, stratify=split_labels
        )
    except ValueError:
        observed, missing = train_test_split(idx, train_size=observed_ratio, random_state=seed)
    val_fraction = val_ratio / max(1e-12, 1.0 - observed_ratio)
    try:
        val_missing, test_missing = train_test_split(
            missing,
            train_size=val_fraction,
            random_state=seed + 1,
            stratify=labels[missing] if stratify else None,
        )
    except ValueError:
        val_missing, test_missing = train_test_split(missing, train_size=val_fraction, random_state=seed)
    return Split(
        torch.from_numpy(observed).long(),
        torch.from_numpy(val_missing).long(),
        torch.from_numpy(test_missing).long(),
    )


def split_with_mechanism(
    y: torch.Tensor,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    seed: int = 11,
    observed_ratio: float = 0.4,
    val_ratio: float = 0.1,
    test_ratio: float = 0.5,
    mechanism: str = "random",
    stratify: bool = True,
) -> Split:
    mechanism = mechanism.lower().replace("_", "-")
    if mechanism == "random":
        return split_by_ratios(y, seed, observed_ratio, val_ratio, test_ratio, stratify=stratify)

    total = observed_ratio + val_ratio + test_ratio
    observed_ratio = observed_ratio / total
    val_ratio = val_ratio / total
    n = y.numel()
    observed_count = max(1, min(n - 2, int(round(n * observed_ratio))))
    val_count = max(1, min(n - observed_count - 1, int(round(n * val_ratio))))
    gen = torch.Generator().manual_seed(seed)
    noise = 1e-6 * torch.rand(n, generator=gen)

    if mechanism == "degree-biased":
        # Low-degree nodes remain observed; high-degree nodes are treated as harder/missing.
        score = degree(edge_index[0].cpu(), num_nodes=n).float() + noise
    elif mechanism == "feature-norm-biased":
        # Low-norm/sparse nodes remain observed; high-norm nodes become missing.
        score = x.float().norm(dim=1).cpu() + noise
    elif mechanism == "class-biased":
        # Keep a small class-balanced observed core, then make selected classes mostly missing.
        labels = y.cpu()
        class_freq = torch.bincount(labels, minlength=int(labels.max()) + 1).float()
        class_score = class_freq[labels]
        score = class_score + noise
    else:
        raise ValueError("mechanism must be random, degree-biased, feature-norm-biased, or class-biased")

    order = torch.argsort(score)
    observed = order[:observed_count].numpy()
    missing = order[observed_count:].numpy()
    labels_np = y.cpu().numpy()
    try:
        val_missing, test_missing = train_test_split(
            missing,
            train_size=val_count,
            random_state=seed + 1,
            stratify=labels_np[missing] if stratify else None,
        )
    except ValueError:
        val_missing, test_missing = train_test_split(missing, train_size=val_count, random_state=seed)
    return Split(torch.from_numpy(observed).long(), torch.from_numpy(val_missing).long(), torch.from_numpy(test_missing).long())


def _legacy_split_40_10_50(y: torch.Tensor, seed: int = 11) -> Split:
    idx = np.arange(y.numel())
    labels = y.cpu().numpy()
    try:
        observed, missing = train_test_split(
            idx, train_size=0.4, random_state=seed, stratify=labels
        )
    except ValueError:
        observed, missing = train_test_split(idx, train_size=0.4, random_state=seed)
    try:
        val_missing, test_missing = train_test_split(
            missing, train_size=1.0 / 6.0, random_state=seed, stratify=labels[missing]
        )
    except ValueError:
        val_missing, test_missing = train_test_split(missing, train_size=1.0 / 6.0, random_state=seed)
    return Split(
        torch.from_numpy(observed).long(),
        torch.from_numpy(val_missing).long(),
        torch.from_numpy(test_missing).long(),
    )


def pseudo_missing_from_observed(
    observed: torch.Tensor,
    y: torch.Tensor | None = None,
    ratio: float = 0.25,
    seed: int = 11,
    stratify: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split observed nodes into anchors and pseudo-missing nodes.

    The default is deliberately label-free.  ``y`` and ``stratify=True`` are
    retained only for legacy exploratory scripts; the paper protocol must call
    this function with ``stratify=False``.
    """
    obs = observed.cpu().numpy()
    if obs.size < 20:
        return observed, observed[:0]
    labels = None
    if stratify and y is not None:
        labels = y[observed].cpu().numpy()
    try:
        anchor, pseudo = train_test_split(
            obs, test_size=ratio, random_state=seed, stratify=labels
        )
    except ValueError:
        anchor, pseudo = train_test_split(obs, test_size=ratio, random_state=seed)
    return torch.from_numpy(anchor).long(), torch.from_numpy(pseudo).long()
