import copy
import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import z

PHY = "CoupledPhys-ODE"
MTL = "Auxiliary"
EPOCHS = 22
SEEDS = (42, 43, 44)
YEARS = range(2018, 2026)
LIN = "DePhys-ODE"
AUX = [
    "Pollen_DAP_days",
    "Silk_DAP_days",
    "Plant_Height_cm",
    "Ear_Height_cm",
    "Grain_Moisture",
]


def extra(y, tr, e, arr):
    w = arr(y, "weather").copy()
    assert w.shape == (len(e), 140, 15)
    v = tr[AUX].values.astype(float)
    for j, (lo, hi) in enumerate([(35, 130), (35, 130), (30, 500), (5, 350), (1, 80)]):
        v[(v[:, j] < lo) | (v[:, j] > hi), j] = np.nan
    mask = np.isfinite(v)
    assert mask.sum(0).min() > 100
    aux = (v - np.nanmean(v, 0)) / np.nanstd(v, 0).clip(1e-5)
    cum = w[:, :, 7].clip(0, 35).cumsum(1)
    # DAP zero is the planting day in the daily array.
    dates = np.nan_to_num(v[:, :2], nan=0).round().astype(int)
    flower = cum[tr.env_idx.values[:, None], dates]
    flower[~mask[:, :2]] = np.nan
    h = e.year.values < y
    cut = w.copy()
    days = arr(y, "daily_day")
    obs = arr(y, "observed")
    for i in np.where(~h)[0]:
        for j in np.where(days[i] > (243 if y % 4 == 0 else 242))[0]:
            b = w[h & obs[:, j, 3].astype(bool), j, 3]
            cut[i, j, 3] = np.median(b) if len(b) else np.median(w[h, j, 3])
    assert np.array_equal(w[h], cut[h])
    return aux, flower, w, cut


def tensor(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def tower(p, w, d, drop):
    return nn.Sequential(
        nn.Linear(p, w), nn.LayerNorm(w), nn.GELU(), nn.Dropout(drop), nn.Linear(w, d)
    )


class Model(nn.Module):
    def __init__(self, m, p, d):
        super().__init__()
        self.m = m
        self.phi = tower(33, 32, 16, 0.0)
        self.missing = nn.Parameter(torch.zeros(16))
        self.gen = tower(p + 48 + 2, 128, 64, 0.35)
        self.main = tower(64, 32, 1, 0.3)
        self.scale = nn.Parameter(torch.tensor(0.35))
        if m == PHY:
            self.ode = nn.Linear(64, 9)
            nn.init.normal_(self.ode.weight, std=0.012)
            nn.init.zeros_(self.ode.bias)
            self.register_buffer(
                "lo",
                torch.tensor([2.0, 420.0, 0.0, 300.0, 40.0, 0.05, 0.05, 0.05, 0.3]),
            )
            self.register_buffer(
                "width",
                torch.tensor([20.0, 840.0, 100.0, 580.0, 125.0, 2.0, 1.8, 1.6, 1.6]),
            )

        else:
            self.U = nn.Linear(64, 6)
            self.V = tower(d, 32, 6, 0.2)
            if m == MTL:
                with torch.random.fork_rng(devices=[]):
                    self.aux = tower(64 + d, 48, 5, 0.0)

    def physical(self, h, w):
        params = self.lo + self.width * self.ode(h).sigmoid()
        yp, anth, gap, delta, width, ah, av, an, rue = params.split(1, 1)
        silk = anth + gap
        cum = w[:, :, 7].clamp(0, 35).cumsum(1)
        stage = torch.sigmoid((cum - anth + width) / 28) - torch.sigmoid(
            (cum - silk - width) / 28
        )
        damage = (
            (ah * w[:, :, 9].clamp(0, 15) / 6 + av * F.relu(w[:, :, 11] - 1.5) / 1.5)
            * stage
            / 14
            + an * w[:, :, 10].clamp(0, 12) / 700
        ).cumsum(1)
        canopy = torch.sigmoid((cum - 0.35 * anth) / 95) * torch.sigmoid(
            (silk + delta - cum) / 65
        )
        light = w[:, :, 3].clamp(0, 45) / 25.0
        assimilation = (light * canopy * torch.exp(-damage.clamp(0, 30))).sum(
            1, keepdim=True
        ) / 85
        out = (
            yp
            * (-torch.expm1(-rue * assimilation))
            * torch.sigmoid((cum[:, -1:] - silk - delta) / 110)
        )
        return out.flatten() / 3.0, dict(
            params=params, threshold=torch.cat([anth, silk], 1)
        )

    def encode(self, x, p):
        a, b = torch.where(p[:, :, -1:] > 0, self.phi(p), self.missing).unbind(1)
        return torch.cat([x, (a + b) / 2, (a - b).abs(), a * b], 1)

    def forward(self, x, p, f, i, j, e, w):
        ix, inv = torch.unique(i, return_inverse=True)
        h = self.gen(torch.cat([self.encode(x[ix], p[ix])[inv], f], 1))
        main = self.main(h).flatten()
        aux = None
        if self.m == PHY:
            delta, meta = self.physical(h, w[j])
            aux = meta["threshold"] / 180.0
        else:
            u = F.normalize(self.U(h), dim=1)
            v = F.normalize(self.V(e), dim=1)
            delta = (u * v[j]).sum(1) * 6**0.5
            if self.training and self.m == MTL:
                aux = self.aux(torch.cat([h, e[j]], 1))
        return main, self.scale.clamp(0, 1) * delta, aux


def masked(pred, target):
    valid = [
        F.smooth_l1_loss(a[b.isfinite()], b[b.isfinite()])
        for a, b in zip(pred.T, target.T)
        if b.isfinite().any()
    ]
    # No label in this batch means zero auxiliary gradient. Keep the yield task.
    return torch.stack(valid).mean() if valid else pred.new_zeros(())


class Decoupled(Model):
    def __init__(self, m, p, d):
        super().__init__(PHY, p, d)
        self.version = m
        # The main effect sees fixed covariates, never h or a learned phi.
        self.main = nn.Linear(p + 3 * 33 + 2, 1, bias=False)
        nn.init.zeros_(self.main.weight)

    def forward(self, x, p, f, i, j, e, w):
        ix, inv = torch.unique(i, return_inverse=True)
        h = self.gen(torch.cat([self.encode(x[ix], p[ix])[inv], f], 1))
        pp = p[ix]
        a, b = torch.where(pp[:, :, -1:] > 0, pp, torch.zeros_like(pp)).unbind(1)
        fixed = torch.cat([x[ix], (a + b) / 2, (a - b).abs(), a * b], 1)
        main = self.main(torch.cat([fixed[inv], f], 1)).flatten()

        phys, meta = self.physical(h, w[j])
        return main, self.scale.clamp(0, 1) * phys, meta["threshold"] / 180.0


class SymModel(nn.Module):
    def __init__(self, m, p, d):
        super().__init__()
        self.sym = m.startswith("Sym")
        self.moe = "MoE" in m
        self.phi = tower(33, 32, 16, 0.0)
        self.missing = nn.Parameter(torch.zeros(16))
        self.gen = tower(p + 48 + 2, 128, 64, 0.35)
        self.main = tower(64, 32, 1, 0.3)
        if self.moe:
            self.experts = nn.ModuleList([tower(64, 24, 1, 0.2) for _ in range(4)])
            assert len({id(x[-1].weight) for x in self.experts}) == 4
            self.gate = tower(d, 16, 4, 0.05)
        else:
            r = 16 if m.endswith("16") else 8
            self.U = nn.Linear(64, r)
            self.V = tower(d, 32, r, 0.2)
        self.scale = nn.Parameter(torch.tensor(0.35))

    def encode(self, x, p):
        a, b = torch.where(p[:, :, -1:] > 0, self.phi(p), self.missing).unbind(1)
        terms = [(a + b) / 2, (a - b).abs(), a * b] if self.sym else [a, b, a * b]
        return torch.cat([x, *terms], 1)

    def context(self, e):
        if self.moe:
            return (self.gate(e) / 0.75).softmax(1)
        return F.normalize(self.V(e), dim=1)

    def forward(self, x, p, f, i, j, e, override=None):
        ix, inv = torch.unique(i, return_inverse=True)
        h = self.gen(torch.cat([self.encode(x[ix], p[ix])[inv], f], 1))
        main = self.main(h).flatten()
        w = self.context(e) if override is None else override
        if self.moe:
            u = torch.cat([head(h) for head in self.experts], 1)
            dev = (u * w[j]).sum(1)
        else:
            u = F.normalize(self.U(h), dim=1)
            dev = (u * w[j]).sum(1) * u.shape[1] ** 0.5
        return main, self.scale.clamp(0.05, 1.0) * dev, w, u


class DecoupledSymAMMI(nn.Module):
    def __init__(self, x_dim, p_dim, f_dim, e_dim, rank=8):
        super().__init__()
        self.rank = rank
        self.phi = tower(p_dim, 32, 16, 0.0)
        self.missing = nn.Parameter(torch.zeros(16))
        self.gen = tower(x_dim + 48 + f_dim, 128, 64, 0.35)
        # Use symmetric covariates and frequency features for the linear main effect.
        self.main = nn.Linear(x_dim + 3 * p_dim + f_dim, 1, bias=False)
        nn.init.zeros_(self.main.weight)
        self.scale = nn.Parameter(torch.tensor(0.35))
        self.U = nn.Linear(64, rank)
        self.V = tower(e_dim, 32, rank, 0.2)

    def encode(self, x, p):
        a, b = torch.where(p[:, :, -1:] > 0, self.phi(p), self.missing).unbind(1)
        return torch.cat([x, (a + b) / 2.0, (a - b).abs(), a * b], 1)

    def forward(self, x, p, f, i, j, e):
        ix, inv = torch.unique(i, return_inverse=True)
        h = self.gen(torch.cat([self.encode(x[ix], p[ix])[inv], f], 1))
        pp = p[ix]
        a, b = torch.where(pp[:, :, -1:] > 0, pp, torch.zeros_like(pp)).unbind(1)
        fixed = torch.cat([x[ix], (a + b) / 2.0, (a - b).abs(), a * b], 1)
        main = self.main(torch.cat([fixed[inv], f], 1)).flatten()
        u = F.normalize(self.U(h), dim=1, eps=1e-6)
        v = F.normalize(self.V(e), dim=1, eps=1e-6)
        ammi = (u * v[j]).sum(1) * (self.rank**0.5)
        return main, self.scale.clamp(0.0, 1.0) * ammi


def physical(y, seed, bundle, arr):
    m = LIN
    if y not in YEARS or m != LIN or seed not in SEEDS:
        raise ValueError("scope")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, t, g, e, d = bundle
    aux, flower, w, cut = map(tensor, extra(y, tr, e, arr))
    E = tensor(d["E"])
    x, p, f = map(tensor, [d["X"], d["P"], d["freq"]])
    h = np.flatnonzero(e.year.values < y)
    q = np.flatnonzero(e.year.values == y)
    a, b = [
        torch.from_numpy(v.values.astype("int64")) for v in (tr.geno_idx, tr.env_idx)
    ]
    qa, qb = [
        torch.from_numpy(v.values.astype("int64")) for v in (t.geno_idx, t.env_idx)
    ]
    Y = tensor(z(tr.yield_mgha, tr))
    groups = list(tr.groupby("env_idx").indices.values())
    assert sum(map(len, groups)) == len(tr)
    net = Decoupled(m, x.shape[1], E.shape[1])
    ema = copy.deepcopy(net).eval()

    with torch.no_grad():
        assert torch.allclose(ema.encode(x, p), ema.encode(x, p.flip(1)), atol=1e-6)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0018, weight_decay=0.04)
    curves = []
    for epoch in range(1, EPOCHS + 1):
        lr = (
            0.0018
            * min(1, (epoch / 5) ** 2)
            * (0.1 + 0.9 * (1 + np.cos(np.pi * max(epoch - 5, 0) / (EPOCHS - 5))) / 2)
        )
        opt.param_groups[0]["lr"] = lr
        losses = []
        train_r = []
        net.train()
        order = rng.permutation(len(groups))
        for start in range(0, len(order), 12):
            batch = [groups[j] for j in order[start : start + 12]]
            idx = np.concatenate(batch)
            main, dev, auxpred = net(x, p, f[idx], a[idx], b[idx], E[h], w[h])
            assert np.array_equal(h, np.arange(len(h)))
            pred = main + dev
            vals = []
            for v, target in zip(
                pred.split(list(map(len, batch))), Y[idx].split(list(map(len, batch)))
            ):
                r = F.cosine_similarity(
                    v - v.mean(), target - target.mean(), dim=0, eps=1e-6
                )
                ix = torch.randperm(len(v))
                pair = F.softplus(-(v - v[ix]) * torch.sign(target - target[ix])).mean()
                loss = 1 - r + 0.05 * pair + 0.075 * F.mse_loss(v, target)
                vals.append(loss)
                train_r.append(r.item())
            total = torch.stack(vals).mean()

            total = (
                total
                + 0.20 * masked(auxpred, flower[idx] / 180.0)
                + 0.50 * net.main.weight.square().sum()
            )
            assert torch.isfinite(total)
            losses.append(float(total.detach()))
            opt.zero_grad()
            total.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                net.scale.clamp_(0.0, 1.0)
        with torch.no_grad():
            for avg, param in zip(ema.parameters(), net.parameters()):
                avg.lerp_(param, 1.0 if epoch <= EPOCHS // 2 else 0.25)
            curves.append(
                [
                    epoch,
                    len(order),
                    float(np.mean(losses)),
                    float(np.mean(train_r)),
                    float(ema.scale),
                ]
            )
    assert len(curves) == 22 and np.array_equal(h, np.arange(len(h)))
    with torch.no_grad():
        mg, dev, fl = ema(x, p, f[len(tr) :], qa, qb, E, w)
        perm = np.random.default_rng(9100 + y).permutation(q)
        rot = np.roll(perm, 1)
        sh = w.clone()
        sh[perm] = w[rot]
        _, ds, _ = ema(x, p, f[len(tr) :], qa, qb, E, sh)
        raw = z((mg + dev).numpy(), t)
    return dict(
        raw=raw, shuffle=z((mg + ds).numpy(), t), main=mg.numpy(), dev=dev.numpy()
    )


def symmetric(y, seed, bundle, arr):
    m = "SymAMMI"

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, t, g, e, d = bundle
    assert np.array_equal(d["hist"], np.arange(2014, y))
    x, p, f = map(tensor, [d["X"], d["P"], d["freq"]])
    E = tensor(d["E"])
    h = np.flatnonzero(e.year.values < y)
    a, b = [
        torch.from_numpy(v.values.astype("int64")) for v in (tr.geno_idx, tr.env_idx)
    ]
    qa, qb = [
        torch.from_numpy(v.values.astype("int64")) for v in (t.geno_idx, t.env_idx)
    ]
    Y = tensor(z(tr.yield_mgha, tr))
    groups = list(tr.groupby("env_idx").indices.values())
    assert sum(map(len, groups)) == len(tr)
    net = SymModel(m, x.shape[1], E.shape[1])
    ema = copy.deepcopy(net).eval()
    if net.sym:
        with torch.no_grad():
            assert torch.allclose(ema.encode(x, p), ema.encode(x, p.flip(1)), atol=1e-6)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0018, weight_decay=0.04)
    for epoch in range(1, 24 + 1):
        lr = (
            0.0018
            * min(1, (epoch / 5) ** 2)
            * (0.1 + 0.9 * (1 + np.cos(np.pi * max(epoch - 5, 0) / (24 - 5))) / 2)
        )
        opt.param_groups[0]["lr"] = lr
        losses = []
        train_r = []
        net.train()
        order = rng.permutation(len(groups))
        for start in range(0, len(order), 12):
            batch = [groups[j] for j in order[start : start + 12]]
            idx = np.concatenate(batch)
            main, dev, w, u = net(x, p, f[idx], a[idx], b[idx], E[h])
            assert np.array_equal(h, np.arange(len(h)))
            pred = main + dev
            vals = []
            for v, target in zip(
                pred.split(list(map(len, batch))), Y[idx].split(list(map(len, batch)))
            ):
                r = F.cosine_similarity(
                    v - v.mean(), target - target.mean(), dim=0, eps=1e-6
                )
                ix = torch.randperm(len(v))
                pair = F.softplus(-(v - v[ix]) * torch.sign(target - target[ix])).mean()
                loss = 1 - r + 0.05 * pair + 0.075 * F.mse_loss(v, target)
                vals.append(loss)
                train_r.append(r.item())
                losses.append(loss.item())
            total = torch.stack(vals).mean()
            if net.moe:
                total = total + 0.04 * ((w.mean(0) - 0.25) ** 2).sum()
            opt.zero_grad()
            total.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            for avg, param in zip(ema.parameters(), net.parameters()):
                avg.lerp_(param, 1.0 if epoch <= 24 // 2 else 0.25)
            main, dev, w, u = ema(x, p, f[len(tr) :], qa, qb, E)

    return dict(raw=(main + dev).numpy())


def coupled(y, seed, bundle, arr):
    m = PHY
    assert m == PHY and seed in SEEDS
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, t, g, e, d = bundle
    aux, flower, w, cut = map(tensor, extra(y, tr, e, arr))
    E = tensor(d["E"])
    x, p, f = map(tensor, [d["X"], d["P"], d["freq"]])
    h = np.flatnonzero(e.year.values < y)
    a, b = [
        torch.from_numpy(v.values.astype("int64")) for v in (tr.geno_idx, tr.env_idx)
    ]
    qa, qb = [
        torch.from_numpy(v.values.astype("int64")) for v in (t.geno_idx, t.env_idx)
    ]
    Y = tensor(z(tr.yield_mgha, tr))
    groups = list(tr.groupby("env_idx").indices.values())
    assert sum(map(len, groups)) == len(tr)
    net = Model(m, x.shape[1], E.shape[1])
    ema = copy.deepcopy(net).eval()

    with torch.no_grad():
        assert torch.allclose(ema.encode(x, p), ema.encode(x, p.flip(1)), atol=1e-6)
    init = hashlib.sha256(
        b"".join(
            v.detach().numpy().tobytes()
            for k, v in net.named_parameters()
            if not k.startswith("aux.")
        )
    ).hexdigest()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0018, weight_decay=0.04)
    curves = []
    preds = []
    for epoch in range(1, EPOCHS + 1):
        lr = (
            0.0018
            * min(1, (epoch / 5) ** 2)
            * (0.1 + 0.9 * (1 + np.cos(np.pi * max(epoch - 5, 0) / (EPOCHS - 5))) / 2)
        )
        opt.param_groups[0]["lr"] = lr
        losses = []
        train_r = []
        net.train()
        order = rng.permutation(len(groups))
        for start in range(0, len(order), 12):
            batch = [groups[j] for j in order[start : start + 12]]
            idx = np.concatenate(batch)
            main, dev, auxpred = net(x, p, f[idx], a[idx], b[idx], E[h], w[h])
            assert np.array_equal(h, np.arange(len(h)))
            pred = main + dev
            vals = []
            for v, target in zip(
                pred.split(list(map(len, batch))), Y[idx].split(list(map(len, batch)))
            ):
                r = F.cosine_similarity(
                    v - v.mean(), target - target.mean(), dim=0, eps=1e-6
                )
                ix = torch.randperm(len(v))
                pair = F.softplus(-(v - v[ix]) * torch.sign(target - target[ix])).mean()
                loss = 1 - r + 0.05 * pair + 0.075 * F.mse_loss(v, target)
                vals.append(loss)
                train_r.append(r.item())
            total = torch.stack(vals).mean()

            if m == MTL:
                total = total + 0.20 * masked(auxpred, aux[idx])
            if m == PHY:
                total = total + 0.20 * masked(auxpred, flower[idx] / 180.0)
            losses.append(float(total.detach()))
            opt.zero_grad()
            total.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                net.scale.clamp_(0.0, 1.0)
        with torch.no_grad():
            for avg, param in zip(ema.parameters(), net.parameters()):
                avg.lerp_(param, 1.0 if epoch <= EPOCHS // 2 else 0.25)

            def predict(env, wx):
                main, dev, _ = ema(x, p, f[len(tr) :], qa, qb, env, wx)
                return z((main + dev).numpy(), t), main, dev

            v, main, dev = predict(E, w)
            preds.append(v)
            rec = dict(
                section="epoch",
                year=y,
                model=m,
                seed=seed,
                epoch=epoch,
                lr=lr,
                train_r=np.mean(train_r),
                train_loss=np.mean(losses),
                scale=ema.scale.item(),
                main_var=main.var().item(),
                interaction_var=dev.var().item(),
                history_start=2014,
                history_end=y - 1,
                n_train=len(tr),
                init=init,
            )
            curves.append(rec)
    return dict(raw=v)


def linear_sym(y, seed, bundle, arr):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    tr, t, g, e, d = bundle
    assert EPOCHS == 22 and set(tr.year) == set(range(2014, y)) and t.year.eq(y).all()
    assert d["freq"].shape == (len(tr) + len(t), 2)
    E = tensor(d["E"])
    x, p, f = map(tensor, [d["X"], d["P"], d["freq"]])
    h = np.flatnonzero(e.year.values < y)
    q = np.flatnonzero(e.year.values == y)
    assert np.array_equal(h, np.arange(len(h)))
    assert e.year.values[h].max() == y - 1 and (e.year.values[q] == y).all()

    a, b = [
        torch.from_numpy(v.values.astype("int64")) for v in (tr.geno_idx, tr.env_idx)
    ]
    qa, qb = [
        torch.from_numpy(v.values.astype("int64")) for v in (t.geno_idx, t.env_idx)
    ]
    Y = tensor(z(tr.yield_mgha, tr))
    groups = list(tr.groupby("env_idx").indices.values())
    assert sum(map(len, groups)) == len(tr)

    net = DecoupledSymAMMI(x.shape[1], p.shape[-1], f.shape[1], E.shape[1], rank=8)
    ema = copy.deepcopy(net).eval()

    # Swapping the parents must preserve both the encoding and the predictions.
    with torch.no_grad():
        assert torch.allclose(ema.encode(x, p), ema.encode(x, p.flip(1)), atol=1e-6)
        m1, d1 = ema(x, p, f[: len(tr)], a, b, E[h])
        m2, d2 = ema(x, p.flip(1), f[: len(tr)], a, b, E[h])
        assert torch.allclose(m1, m2, atol=1e-6) and torch.allclose(d1, d2, atol=1e-6)

    opt = torch.optim.AdamW(net.parameters(), lr=0.0018, weight_decay=0.04)
    curves = []
    for epoch in range(1, EPOCHS + 1):
        lr = (
            0.0018
            * min(1.0, (epoch / 5.0) ** 2)
            * (
                0.1
                + 0.9 * (1.0 + np.cos(np.pi * max(epoch - 5, 0) / (EPOCHS - 5))) / 2.0
            )
        )
        opt.param_groups[0]["lr"] = lr
        losses, train_r = [], []
        net.train()
        order = rng.permutation(len(groups))
        for start in range(0, len(order), 12):
            batch = [groups[k] for k in order[start : start + 12]]
            idx = np.concatenate(batch)
            main, dev = net(x, p, f[idx], a[idx], b[idx], E[h])
            pred = main + dev
            vals = []
            for v, target in zip(
                pred.split(list(map(len, batch))),
                Y[idx].split(list(map(len, batch))),
            ):
                r = F.cosine_similarity(
                    v - v.mean(), target - target.mean(), dim=0, eps=1e-6
                )
                ix = torch.randperm(len(v))
                pair = F.softplus(-(v - v[ix]) * torch.sign(target - target[ix])).mean()
                vals.append(1.0 - r + 0.05 * pair + 0.075 * F.mse_loss(v, target))
                train_r.append(r.item())
            total = torch.stack(vals).mean() + 0.50 * net.main.weight.square().sum()
            assert torch.isfinite(total)
            losses.append(float(total.detach()))
            opt.zero_grad()
            total.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                net.scale.clamp_(0.0, 1.0)

        with torch.no_grad():
            alpha = 1.0 if epoch <= EPOCHS // 2 else 0.25
            for avg, param in zip(ema.parameters(), net.parameters()):
                avg.lerp_(param, alpha)
            curves.append(
                [
                    epoch,
                    len(order),
                    float(np.mean(losses)),
                    float(np.mean(train_r)),
                    float(ema.scale),
                ]
            )

    assert len(curves) == EPOCHS
    with torch.no_grad():
        mg, dev = ema(x, p, f[len(tr) :], qa, qb, E)
        # Repeat with trained weights: at initialization main is identically zero.
        m_rev, d_rev = ema(x, p.flip(1), f[len(tr) :], qa, qb, E)
        torch.testing.assert_close(mg, m_rev, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(dev, d_rev, atol=1e-6, rtol=1e-6)
        # Permute environment features within the target year.
        perm = np.random.default_rng(9100 + y).permutation(q)
        rot = np.roll(perm, 1)
        assert len(q) > 1 and (perm != rot).all()
        E_sh = E.clone()
        E_sh[perm] = E[rot]
        assert torch.equal(E_sh[h], E[h])
        _, ds = ema(x, p, f[len(tr) :], qa, qb, E_sh)

        raw = z((mg + dev).numpy(), t)
        shuf = z((mg + ds).numpy(), t)

    return dict(
        n_train=len(tr),
        raw=raw,
        shuffle=shuf,
        main=mg.numpy(),
        dev=dev.numpy(),
        curve=np.asarray(curves, dtype=np.float64),
    )
