import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import climate, z


def standard(x):
    return (x - x.mean(dim=0)) * torch.rsqrt(x.var(dim=0, unbiased=False) + 1e-6)


class PLR(nn.Module):
    """Feature-specific periodic frequencies followed by learned linear and ReLU maps."""

    def __init__(self, dim, bands=4, width=8):
        super().__init__()
        self.frequencies = nn.Parameter(torch.randn(dim, bands) * 0.12)
        self.weight = nn.Parameter(torch.empty(dim, 2 * bands, width))
        self.bias = nn.Parameter(torch.zeros(dim, width))
        nn.init.uniform_(
            self.weight, -1 / math.sqrt(2 * bands), 1 / math.sqrt(2 * bands)
        )

    def forward(self, x):
        phase = 2 * math.pi * x[..., None] * self.frequencies
        periodic = torch.cat((phase.cos(), phase.sin()), dim=-1)
        value = torch.einsum("bdf,dfp->bdp", periodic, self.weight) + self.bias
        return value.relu().flatten(1)


class BatchEnsemble(nn.Module):
    def __init__(self, in_dim, out_dim, k):
        super().__init__()
        self.shared = nn.Linear(in_dim, out_dim, bias=False)
        self.r = nn.Parameter(torch.ones(k, in_dim))
        self.s = nn.Parameter(torch.ones(k, out_dim))
        self.bias = nn.Parameter(torch.zeros(k, out_dim))
        with torch.no_grad():
            self.r.normal_(1.0, 0.12)
            self.s.normal_(1.0, 0.12)

    def forward(self, x):
        return self.shared(x * self.r) * self.s + self.bias


class TabM(nn.Module):
    def __init__(self, n, width=96, k=16):
        super().__init__()
        self.embed = PLR(n)
        self.first = BatchEnsemble(n * 8, width, k)
        self.middle = BatchEnsemble(width, width, k)
        self.last = BatchEnsemble(width, width, k)
        self.dropout = nn.Dropout(0.08)
        self.width = width

    def forward(self, x):
        h = self.dropout(self.first(self.embed(x)[:, None, :]).relu())
        h = h + self.dropout(self.middle(h).relu())
        return h + self.last(h).relu()


def rank_loss(heads, y):
    u, z = standard(heads), standard(y)
    loss = 1 - (u * z[:, None]).mean()
    i = torch.randint(len(y), (256,), device=y.device)
    j = torch.randint(len(y), (256,), device=y.device)
    sign = (y[i] - y[j]).sign()[:, None]
    pairs = F.softplus(-sign * (u[i] - u[j])) * (sign != 0)
    return loss + 0.30 * pairs.sum() / ((sign != 0).sum() * heads.shape[1]).clamp_min(1)


def tabm(tr, t, e, y, s, arr, device):
    torch.manual_seed(s)
    rng = np.random.default_rng(s)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    x = torch.tensor(np.asarray(arr(y, "HDspec")), dtype=torch.float32, device=device)
    climate_x = torch.tensor(
        climate(arr(y, "fixed_stage_weather"), e, y), device=device
    )
    labels = torch.tensor(z(tr.yield_mgha, tr), dtype=torch.float32, device=device)
    net = nn.Sequential(TabM(188), nn.Linear(96, 1)).to(device)
    assert sum(v.numel() for v in net.parameters()) == 213553
    optimizer = torch.optim.AdamW(net.parameters(), lr=8e-4, weight_decay=2e-4)
    groups = [i for i in tr.groupby("env_idx").indices.values() if len(i) >= 10]

    def forward(frame):
        v = torch.cat(
            [x[frame.geno_idx.to_numpy()], climate_x[frame.env_idx.to_numpy()]], 1
        )
        return net(v).squeeze(-1)

    for _ in range(28):
        net.train()
        for j in rng.permutation(len(groups))[:144]:
            rows = groups[j]
            ix = rng.choice(rows, min(len(rows), 160), replace=False)
            optimizer.zero_grad(set_to_none=True)
            loss = rank_loss(forward(tr.iloc[ix]), labels[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
    net.eval()
    pred = np.zeros(len(t))
    with torch.no_grad():
        for i in t.groupby("env_idx").indices.values():
            pred[i] = forward(t.iloc[i]).mean(1).cpu().numpy()
    return z(pred, t)
