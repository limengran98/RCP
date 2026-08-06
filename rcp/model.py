from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv


class RCPEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256, dropout: float = 0.2, conv: str = "gcn"):
        super().__init__()
        self.conv = conv
        self.dropout = dropout
        if conv == "sage":
            self.g1 = SAGEConv(in_dim, hidden_dim)
            self.g2 = SAGEConv(hidden_dim, hidden_dim)
        else:
            self.g1 = GCNConv(in_dim, hidden_dim)
            self.g2 = GCNConv(hidden_dim, hidden_dim)
        self.decoder = nn.Linear(hidden_dim, in_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor | None = None):
        if self.conv == "sage":
            h = self.g1(x, edge_index)
        else:
            h = self.g1(x, edge_index, edge_weight=edge_weight)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        if self.conv == "sage":
            z = self.g2(h, edge_index)
        else:
            z = self.g2(h, edge_index, edge_weight=edge_weight)
        z = F.normalize(z, dim=1, eps=1e-12)
        return z, self.decoder(z)


class FeatureDecoderGNN(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 256, dropout: float = 0.2, conv: str = "gcn"):
        super().__init__()
        self.conv = conv
        self.dropout = dropout
        if conv == "sage":
            self.g1 = SAGEConv(in_dim, hidden_dim)
            self.g2 = SAGEConv(hidden_dim, hidden_dim)
        else:
            self.g1 = GCNConv(in_dim, hidden_dim)
            self.g2 = GCNConv(hidden_dim, hidden_dim)
        self.decoder = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor):
        h = self.g1(x, edge_index)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        z = self.g2(h, edge_index)
        z = F.normalize(z, dim=1, eps=1e-12)
        return z, self.decoder(z)


class DualViewAligner(nn.Module):
    def __init__(self, in_a: int, in_b: int, hidden_dim: int = 256, dropout: float = 0.2, conv: str = "gcn"):
        super().__init__()
        self.enc_a = ViewEncoder(in_a, hidden_dim, dropout, conv)
        self.enc_b = ViewEncoder(in_b, hidden_dim, dropout, conv)
        self.pred_a = Predictor(hidden_dim, dropout)
        self.pred_b = Predictor(hidden_dim, dropout)

    def forward(self, xa: torch.Tensor, xb: torch.Tensor, edge_index: torch.Tensor):
        za = self.enc_a(xa, edge_index)
        zb = self.enc_b(xb, edge_index)
        return za, zb, self.pred_a(za), self.pred_b(zb)


class ProjectedDualViewAligner(nn.Module):
    def __init__(self, in_a: int, in_b: int, hidden_dim: int = 256, dropout: float = 0.2, conv: str = "gcn"):
        super().__init__()
        self.enc_a = ProjectedViewEncoder(in_a, hidden_dim, dropout, conv)
        self.enc_b = ProjectedViewEncoder(in_b, hidden_dim, dropout, conv)
        self.pred_a = Predictor(hidden_dim, dropout)
        self.pred_b = Predictor(hidden_dim, dropout)

    def forward(self, xa: torch.Tensor, xb: torch.Tensor, edge_index: torch.Tensor):
        za, qa = self.enc_a(xa, edge_index)
        zb, qb = self.enc_b(xb, edge_index)
        return za, zb, self.pred_a(qa), self.pred_b(qb)


class ViewEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float, conv: str):
        super().__init__()
        self.conv = conv
        self.dropout = dropout
        if conv == "sage":
            self.g1 = SAGEConv(in_dim, hidden_dim)
            self.g2 = SAGEConv(hidden_dim, hidden_dim)
        else:
            self.g1 = GCNConv(in_dim, hidden_dim)
            self.g2 = GCNConv(hidden_dim, hidden_dim)
        self.norm = nn.BatchNorm1d(hidden_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.g1(x, edge_index)
        h = F.prelu(h, torch.ones(1, device=h.device))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.g2(h, edge_index)
        return self.norm(h)


class ProjectedViewEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float, conv: str):
        super().__init__()
        self.encoder = ViewEncoder(in_dim, hidden_dim, dropout, conv)
        self.projector = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x, edge_index)
        return z, self.projector(z)


class Predictor(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.PReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GNNClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float, conv: str = "gcn"):
        super().__init__()
        self.conv = conv
        self.dropout = dropout
        if conv == "sage":
            self.c1 = SAGEConv(in_dim, hidden_dim)
            self.c2 = SAGEConv(hidden_dim, out_dim)
        else:
            self.c1 = GCNConv(in_dim, hidden_dim)
            self.c2 = GCNConv(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor):
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = self.c1(h, edge_index) if self.conv == "sage" else self.c1(h, edge_index)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.c2(h, edge_index) if self.conv == "sage" else self.c2(h, edge_index)
