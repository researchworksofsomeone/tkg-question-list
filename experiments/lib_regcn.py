# ------------------------------------------------------------------------------------------------- strong neural cell
# A recurrent relational graph forecaster in plain PyTorch (no DGL), following the RE-GCN design (Li et al., SIGIR 2021):
# entity states evolve over the last k snapshots with a composition R-GCN and a time gate, relation states with a GRU,
# and a ConvTransE decoder scores every entity. Used here as the neural cell, never as our contribution.
import time
import numpy as np


def _torch():
    import torch
    return torch


class RecurrentGraphForecaster:
    def __init__(self, NE, NR2, dim=200, k=3, layers=2, channels=50, dropout=0.2, device="cpu", seed=0):
        torch = _torch()
        nn = torch.nn
        torch.manual_seed(seed)
        self.rs = np.random.RandomState(seed)   # its own generator for the order of training steps (seeded, saved)
        self.NE, self.NR2, self.dim, self.k, self.L, self.device = NE, NR2, dim, k, layers, device

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.E0 = nn.Parameter(torch.empty(NE, dim)); nn.init.xavier_normal_(s.E0)
                s.R0 = nn.Parameter(torch.empty(NR2, dim)); nn.init.xavier_normal_(s.R0)
                s.Wn = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(layers)])
                s.Ws = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(layers)])
                s.Wg = nn.Linear(dim, dim)
                s.rgru = nn.GRUCell(2 * dim, dim)
                s.bn0, s.bn1, s.bn2 = nn.BatchNorm1d(2), nn.BatchNorm1d(channels), nn.BatchNorm1d(dim)
                s.conv = nn.Conv1d(2, channels, 3, padding=1)
                s.fc = nn.Linear(channels * dim, dim)
                s.drop = nn.Dropout(dropout)
        self.net = Net().to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)

    # snapshots: dict t -> int64 array (n, 3) of (s, r, o) with inverse relations included
    def evolve(self, snaps, t):
        torch = _torch()
        F = torch.nn.functional
        n = self.net
        H = F.normalize(n.E0)
        R = n.R0
        for tau in range(max(0, t - self.k), t):
            g = snaps.get(tau)
            if g is None or not len(g):
                continue
            g = torch.as_tensor(g, device=self.device)
            s, r, o = g[:, 0], g[:, 1], g[:, 2]
            # relation evolution: mean state of entities touching r
            agg = torch.zeros(self.NR2, self.dim, device=self.device).index_add_(0, r, H[s])
            cnt = torch.zeros(self.NR2, device=self.device).index_add_(0, r, torch.ones_like(r, dtype=H.dtype)).clamp(min=1)
            R = F.normalize(n.rgru(torch.cat([n.R0, agg / cnt[:, None]], 1), R))
            deg = torch.zeros(self.NE, device=self.device).index_add_(0, o, torch.ones_like(o, dtype=H.dtype)).clamp(min=1)
            X = H
            for l in range(self.L):
                msg = n.Wn[l](X[s] + R[r])
                X2 = torch.zeros_like(X).index_add_(0, o, msg) / deg[:, None] + n.Ws[l](X)
                X = F.rrelu(X2) if l < self.L - 1 else X2
                X = n.drop(X)
            X = F.normalize(X)
            U = torch.sigmoid(n.Wg(H))
            H = U * X + (1 - U) * H
        return H, R

    def decode(self, H, R, s, r):
        torch = _torch()
        n = self.net
        x = torch.stack([H[s], R[r]], 1)                  # (b, 2, d)
        x = n.drop(n.bn0(x))
        x = torch.relu(n.bn1(n.conv(x)))
        x = n.drop(x).flatten(1)
        x = torch.relu(n.bn2(n.fc(x)))
        return x @ H.T

    def fit(self, snaps, t_lo, t_hi, epochs, log, batch=4096, ck=None, name="graph"):
        """Train on target steps t_lo <= t < t_hi (each step uses only snapshots before it).
        With a PhaseCkpt `ck`: a finished fit is loaded instead of rerun, and an unfinished one resumes from its last
        epoch-end save (weights, Adam state, epoch and every random state), so the result is the same as without a stop."""
        torch = _torch()
        steps = [t for t in range(t_lo, t_hi) if t in snaps and len(snaps[t])]
        t0 = time.time()
        ep0 = 0
        if ck is not None:
            done = ck.load(name + "_done")
            if done is not None:
                self.net.load_state_dict(done["net"]); self.opt.load_state_dict(done["opt"]); set_rng_state(done["rng"]); self.rs.set_state(done["rs"])
                log(f"    graph forecaster: {name} already finished, loaded from the bucket")
                return
            st = ck.load(name)
            if st is not None:
                self.net.load_state_dict(st["net"]); self.opt.load_state_dict(st["opt"]); set_rng_state(st["rng"]); self.rs.set_state(st["rs"])
                ep0 = st["epoch"]
                log(f"    graph forecaster: {name} resumed after epoch {ep0}/{epochs}")
        for ep in range(ep0, epochs):
            self.net.train()
            tot = 0.0
            for t in self.rs.permutation(steps):
                H, R = self.evolve(snaps, t)
                g = torch.as_tensor(snaps[t], device=self.device)
                for i in range(0, len(g), batch):
                    b = g[i:i + batch]
                    loss = torch.nn.functional.cross_entropy(self.decode(H, R, b[:, 0], b[:, 1]), b[:, 2])
                    self.opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                    self.opt.step()
                    tot += float(loss.detach())
                    if i + batch < len(g):
                        H, R = self.evolve(snaps, t)
            if ep % 5 == 0 or ep == epochs - 1:
                log(f"    graph forecaster epoch {ep + 1}/{epochs}: loss {tot / max(len(steps), 1):.3f} ({time.time() - t0:.0f}s)")
            if ck is not None and ep + 1 < epochs and ck.due(name):
                ck.save(name, dict(net=self.net.state_dict(), opt=self.opt.state_dict(), epoch=ep + 1, rng=rng_state(), rs=self.rs.get_state()))
        if ck is not None:
            ck.save(name + "_done", dict(net=self.net.state_dict(), opt=self.opt.state_dict(), rng=rng_state(),
                                         rs=self.rs.get_state()))

    def scores_at(self, snaps, t, s, r):
        """Softmax scores over all entities for questions (s, r) at step t, from snapshots before t."""
        torch = _torch()
        self.net.eval()
        with torch.no_grad():
            H, R = self.evolve(snaps, t)
            out = torch.softmax(self.decode(H, R, torch.as_tensor(s, device=self.device),
                                            torch.as_tensor(r, device=self.device)), 1)
        return out.float().cpu().numpy()


def snapshots(facts):
    """facts (n, 4) with inverse relations -> dict t -> (m, 3)."""
    o = np.argsort(facts[:, 3], kind="stable")
    f = facts[o]
    cut = np.flatnonzero(np.diff(f[:, 3])) + 1
    return {int(p[0, 3]): p[:, :3].copy() for p in np.split(f, cut)}
