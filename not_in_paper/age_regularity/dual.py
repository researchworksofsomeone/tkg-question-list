"""Dual-horizon cells (#109). Base features read only the last `horizon` days of history (as the plain benchmark
sees ~1 year), so they keep their calibration; new long-horizon features read the whole extended history.
Feature set is a superset of the plain run's, so a ranker on it can represent anything the plain ranker can."""
import numpy as np
LONG = ["lh_rep_same", "lh_rep_any", "lh_log_dt_same", "lh_log_dt_any", "lh_hist_len", "lh_old_only"]

def install(ev, horizon=365, long_cap=20000):
    base = ev.EventCells
    ev.FEATURES[:] = [f for f in ev.FEATURES if not f.startswith("lh_")] + LONG
    F = ev.FEATURES
    ix = {f: i for i, f in enumerate(F)}

    class DualCells(base):
        def hist_long(self, s, t):
            h = self.A[self.starts[s]:self.starts[s + 1]]
            h = h[:np.searchsorted(h[:, 3], t)]
            return h[-long_cap:]

        def hist(self, s, t):
            h = self.A[self.starts[s]:self.starts[s + 1]]
            h = h[np.searchsorted(h[:, 3], t - horizon):np.searchsorted(h[:, 3], t)]
            return h[-self.cap:] if self.cap else h

        def features(self, s, rh, t, gvec=None):
            NE = self.NE
            sel0, F0 = base.features(self, s, rh, t, gvec)
            L = self.hist_long(s, t)
            if not len(L):
                return sel0, F0
            dt = t - L[:, 3]
            same = L[:, 1] == rh
            rs = np.bincount(L[same, 2], minlength=NE)
            ra = np.bincount(L[:, 2], minlength=NE)
            extra = np.setdiff1d(np.nonzero(ra)[0], sel0)
            if len(extra):     # old-era witnesses not yet among the candidates: score them with the base cells too
                sel_full, F_full = sel0, F0
                f = np.zeros((NE, len(F)), np.float32)
                f[sel_full] = F_full
                # base features for the extra candidates (zeros except abstract cells, which we recompute)
                cg = self.cellG.get((rh, self.grp[s]), {}) or {}
                cr = self.cellR.get((rh, self.role[s]), {})
                f[extra, ix["name_cell_group"]] = [cg.get((self.grp[e], self.role[e]), 0) for e in extra]
                f[extra, ix["name_cell_role"]] = [cr.get(self.role[e], 0) for e in extra]
                f[extra, ix["same_group"]] = self.grp[extra] == self.grp[s]
                f[extra, ix["same_role"]] = self.role[extra] == self.role[s]
                f[extra, ix["is_self"]] = extra == s
                w = self.C[self.tst[max(0, t - self.W)]:self.tst[t]]
                f[extra, ix["pop_rel"]] = np.bincount(w[w[:, 1] == rh][:, 2], minlength=NE)[extra]
                f[extra, ix["pop_any"]] = np.bincount(w[:, 2], minlength=NE)[extra]
                f[extra, ix["hist_len"]] = F_full[0, ix["hist_len"]] if len(F_full) else 0
                sel = np.union1d(sel_full, extra)
                Fm = f[sel]
            else:
                sel, Fm = sel0, F0
            ls = np.full(NE, 1e4); np.minimum.at(ls, L[same, 2], dt[same])
            la = np.full(NE, 1e4); np.minimum.at(la, L[:, 2], dt)
            Fm[:, ix["lh_rep_same"]] = rs[sel]
            Fm[:, ix["lh_rep_any"]] = ra[sel]
            Fm[:, ix["lh_log_dt_same"]] = np.log1p(ls[sel])
            Fm[:, ix["lh_log_dt_any"]] = np.log1p(la[sel])
            Fm[:, ix["lh_hist_len"]] = len(L)
            Fm[:, ix["lh_old_only"]] = (ra[sel] > 0) & (Fm[:, ix["rep_any"]] == 0)
            return sel, Fm

        def slice_of(self, s, rh, o, t):      # witness level in the long-history sense (reporting only)
            h = self.hist_long(s, t)
            if not len(h):
                return "no_history"
            if ((h[:, 2] == o) & (h[:, 1] == rh)).any():
                return "seen_triple"
            if (h[:, 2] == o).any():
                return "seen_pair_other_rel"
            return "unseen_pair"

    ev.EventCells = DualCells
    return DualCells
