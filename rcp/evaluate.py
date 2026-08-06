from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from .model import GNNClassifier, MLPClassifier
from .utils import set_seed


def fit_source_probe_logits(
    h: torch.Tensor,
    source_labels: torch.Tensor,
    edge_index: torch.Tensor,
    train_nodes: torch.Tensor,
    val_nodes: torch.Tensor,
    num_classes: int,
    classifier: str,
    hidden_dim: int = 256,
    dropout: float = 0.2,
    lr: float = 0.01,
    epochs: int = 300,
    patience: int = 100,
    seed: int = 11,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Fit a probe using source labels only and return label-free logits.

    ``source_labels`` is a redacted, node-aligned vector: labels unavailable to
    the probe must be encoded as ``-1``.  In particular, this function has no
    target-node or target-label argument.  Callers may score the returned logits
    on a held-out source calibration set or, only after all model selection has
    finished, on the target set.
    """
    device = device or torch.device("cpu")
    train_nodes = train_nodes.long().cpu()
    val_nodes = val_nodes.long().cpu()
    if train_nodes.numel() == 0 or val_nodes.numel() == 0:
        raise ValueError("Source train and validation sets must both be non-empty.")
    if torch.isin(train_nodes, val_nodes).any():
        raise ValueError("Source train and validation nodes must be disjoint.")
    if (source_labels[train_nodes] < 0).any() or (source_labels[val_nodes] < 0).any():
        raise ValueError("A source train/validation label is redacted.")

    set_seed(seed)
    x = h.to(device)
    labels = source_labels.to(device)
    train = train_nodes.to(device)
    val = val_nodes.to(device)
    if classifier.lower() == "mlp":
        model = MLPClassifier(h.size(1), hidden_dim, num_classes, dropout).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

        def forward() -> torch.Tensor:
            return model(x)
    elif classifier.lower() in {"gcn", "gnn"}:
        edges = edge_index.to(device)
        model = GNNClassifier(h.size(1), hidden_dim, num_classes, dropout).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)

        def forward() -> torch.Tensor:
            return model(x, edges)
    else:
        raise ValueError("classifier must be 'mlp' or 'gcn'.")

    best_val = float("inf")
    best_state = None
    stale = 0
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        logits = forward()
        loss = F.cross_entropy(logits[train], labels[train])
        loss.backward()
        opt.step()
        model.eval()
        with torch.inference_mode():
            val_loss = float(F.cross_entropy(forward()[val], labels[val]).item())
        if val_loss < best_val - 1e-12:
            best_val = val_loss
            best_state = deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if patience > 0 and stale >= patience:
            break
    if best_state is None:
        raise RuntimeError("Source probe did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        return forward().detach().cpu()


@torch.no_grad()
def classification_metrics_from_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> dict[str, float]:
    """Score aligned logits after training/selection has completed."""
    if logits.size(0) != labels.numel():
        raise ValueError("Logits and labels must contain the same number of rows.")
    pred = logits.argmax(dim=1).cpu().numpy()
    true = labels.cpu().numpy()
    return {
        "accuracy": float(accuracy_score(true, pred)),
        "macro_f1": float(f1_score(true, pred, average="macro", zero_division=0)),
    }


def _safe_train_val(nodes: np.ndarray, labels: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    try:
        return train_test_split(nodes, test_size=0.2, random_state=seed, stratify=labels)
    except ValueError:
        return train_test_split(nodes, test_size=0.2, random_state=seed)


def node_classification_cv(
    h: torch.Tensor,
    y: torch.Tensor,
    edge_index: torch.Tensor,
    target_nodes: torch.Tensor,
    num_classes: int,
    classifier: str,
    hidden_dim: int = 256,
    dropout: float = 0.2,
    lr: float = 0.01,
    epochs: int = 300,
    patience: int = 100,
    folds: int = 5,
    seed: int = 11,
    full_graph_gnn: bool = True,
    selection: str = "val",
    fold_split: str = "stratified",
    device: torch.device | None = None,
) -> dict[str, object]:
    device = device or torch.device("cpu")
    target_np = target_nodes.cpu().numpy()
    labels_np = y[target_nodes].cpu().numpy()
    if fold_split == "kfold":
        splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
        split_iter = splitter.split(target_np)
    else:
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        split_iter = splitter.split(target_np, labels_np)
    scores = []
    for fold, (train_val_pos, test_pos) in enumerate(split_iter):
        set_seed(seed + fold)
        train_val = target_np[train_val_pos]
        test_idx = target_np[test_pos]
        train_idx, val_idx = _safe_train_val(train_val, y[torch.from_numpy(train_val)].numpy(), seed + fold)
        if classifier.lower() == "mlp":
            acc = _run_mlp(h, y, train_idx, val_idx, test_idx, num_classes, hidden_dim, dropout, lr, epochs, patience, selection, device)
        else:
            acc = _run_gnn(
                h, y, edge_index, train_idx, val_idx, test_idx, num_classes,
                hidden_dim, dropout, lr, epochs, patience, full_graph_gnn, selection, device
            )
        scores.append(acc)
    accs = [score["accuracy"] for score in scores]
    macro_f1s = [score["macro_f1"] for score in scores]
    return {
        "mean": float(np.mean(accs)),
        "std": float(np.std(accs)),
        "folds": [float(a) for a in accs],
        "macro_f1_mean": float(np.mean(macro_f1s)),
        "macro_f1_std": float(np.std(macro_f1s)),
        "macro_f1_folds": [float(score) for score in macro_f1s],
    }


def _run_mlp(
    h: torch.Tensor,
    y: torch.Tensor,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    num_classes: int,
    hidden_dim: int,
    dropout: float,
    lr: float,
    epochs: int,
    patience: int,
    selection: str,
    device: torch.device,
) -> dict[str, float]:
    x = h.to(device)
    labels = y.to(device)
    train = torch.from_numpy(train_idx).long().to(device)
    val = torch.from_numpy(val_idx).long().to(device)
    test = torch.from_numpy(test_idx).long().to(device)
    model = MLPClassifier(h.size(1), hidden_dim, num_classes, dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    best_val = -1.0
    best_state = None
    stale = 0
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits[train], labels[train])
        loss.backward()
        opt.step()
        model.eval()
        with torch.inference_mode():
            logits = model(x)
            val_metrics = _classification_metrics(logits, labels, val)
            score = (
                _classification_metrics(logits, labels, test)["accuracy"]
                if selection == "test"
                else val_metrics["accuracy"]
            )
        if score > best_val:
            best_val = score
            best_state = deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if patience > 0 and stale >= patience:
            break
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        return _classification_metrics(model(x), labels, test)


def _run_gnn(
    h: torch.Tensor,
    y: torch.Tensor,
    edge_index: torch.Tensor,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    num_classes: int,
    hidden_dim: int,
    dropout: float,
    lr: float,
    epochs: int,
    patience: int,
    full_graph: bool,
    selection: str,
    device: torch.device,
) -> dict[str, float]:
    x = h.to(device)
    labels = y.to(device)
    edges = edge_index.to(device)
    train = torch.from_numpy(train_idx).long().to(device)
    val = torch.from_numpy(val_idx).long().to(device)
    test = torch.from_numpy(test_idx).long().to(device)
    if not full_graph:
        keep = torch.unique(torch.cat([train, val, test]))
        x = x[keep]
        labels = labels[keep]
        local = torch.full((h.size(0),), -1, dtype=torch.long, device=device)
        local[keep] = torch.arange(keep.numel(), device=device)
        mask = (local[edges[0]] >= 0) & (local[edges[1]] >= 0)
        edges = local[edges[:, mask]]
        train, val, test = local[train], local[val], local[test]
    model = GNNClassifier(x.size(1), hidden_dim, num_classes, dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    best_val = -1.0
    best_state = None
    stale = 0
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        logits = model(x, edges)
        loss = F.cross_entropy(logits[train], labels[train])
        loss.backward()
        opt.step()
        model.eval()
        with torch.inference_mode():
            logits = model(x, edges)
            val_metrics = _classification_metrics(logits, labels, val)
            score = (
                _classification_metrics(logits, labels, test)["accuracy"]
                if selection == "test"
                else val_metrics["accuracy"]
            )
        if score > best_val:
            best_val = score
            best_state = deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if patience > 0 and stale >= patience:
            break
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        return _classification_metrics(model(x, edges), labels, test)


@torch.no_grad()
def _accuracy(model_out: torch.Tensor, labels: torch.Tensor, idx: torch.Tensor) -> float:
    return _accuracy_logits(model_out, labels, idx)


@torch.no_grad()
def _accuracy_logits(logits: torch.Tensor, labels: torch.Tensor, idx: torch.Tensor) -> float:
    return _classification_metrics(logits, labels, idx)["accuracy"]


@torch.no_grad()
def _classification_metrics(logits: torch.Tensor, labels: torch.Tensor, idx: torch.Tensor) -> dict[str, float]:
    pred = logits[idx].argmax(dim=1).cpu().numpy()
    true = labels[idx].cpu().numpy()
    return {
        "accuracy": float(accuracy_score(true, pred)),
        "macro_f1": float(f1_score(true, pred, average="macro", zero_division=0)),
    }
