# Closure learner for event sequences (business processes, system logs). No domain knowledge: events are labels.
import numpy as np
from collections import Counter, defaultdict
END = -1


def quotients(K=5):
    """The family of abstractions of a history: each is a hypothesis about what the next event depends on."""
    Q = {"full": lambda h: tuple(h)}
    for k in range(1, K + 1):
        Q[f"last{k}"] = (lambda k: lambda h: (len(h) < k,) + tuple(h[-k:]))(k)
    Q["set+last"] = lambda h: (frozenset(h), h[-1] if h else None)
    Q["bag3+last"] = lambda h: (tuple(sorted(h[-3:])), h[-1] if h else None)
    Q["len+last"] = lambda h: (min(len(h), 30), h[-1] if h else None)
    return Q


class SeqClosure:
    def __init__(self, K=5):
        self.Q = quotients(K)
        self.K = K

    def fit(self, seqs):
        self.tab = {q: defaultdict(Counter) for q in self.Q}
        self.div = {q: defaultdict(set) for q in self.Q}
        for s in seqs:
            for t in range(len(s) + 1):
                h, y = s[:t], (s[t] if t < len(s) else END)
                full = tuple(h)
                for q, f in self.Q.items():
                    k = f(h)
                    self.tab[q][k][y] += 1
                    if q != "full":
                        self.div[q][k].add(full)
        self.labels = sorted({y for c in self.tab["full"].values() for y in c})
        return self

    def cells(self, h):
        out = []
        for q, f in self.Q.items():
            c = self.tab[q].get(f(h))
            if c:
                n = sum(c.values())
                y, m = c.most_common(1)[0]
                d = len(self.div[q].get(f(h), ())) if q != "full" else 1
                out.append(dict(q=q, y=y, alive=len(c) == 1, n=n, d=d, purity=(m + 1) / (n + len(self.labels)), outs=set(c)))
        return out

    def predict(self, h):
        """(prediction, source). Memory -> alive cells (vote by diversity, Law C) -> most reliable dead cell."""
        cs = self.cells(h)
        if not cs:
            return None, "none"
        mem = [c for c in cs if c["q"] == "full"]
        if mem and mem[0]["alive"]:
            return mem[0]["y"], "memory"
        alive = [c for c in cs if c["alive"] and c["q"] != "full"]
        if alive:
            sc = Counter()
            for c in alive:
                sc[c["y"]] += c["d"]
            return sc.most_common(1)[0][0], "alive"
        if mem:
            return mem[0]["y"], "memory-majority"
        best = max(cs, key=lambda c: c["purity"])
        return best["y"], "dead-cell"

    def backoff(self, h):
        """Baseline: classic back-off n-gram (longest seen suffix, majority next)."""
        for k in range(self.K, 0, -1):
            c = self.tab[f"last{k}"].get(self.Q[f"last{k}"](h))
            if c:
                return c.most_common(1)[0][0]
        return None

    def allowed(self, h, window):
        """Next events inside the closure: witnessed for the longest witnessed suffix (up to the window), or the outcome
        of any alive cell."""
        h = h[-window:] if window else h
        ok = set()
        for k in range(min(self.K, len(h)), 0, -1):
            c = self.tab[f"last{k}"].get(self.Q[f"last{k}"](h))
            if c:
                ok |= set(c)
                break
        for c in self.cells(h):
            if c["alive"]:
                ok.add(c["y"])
        return ok
