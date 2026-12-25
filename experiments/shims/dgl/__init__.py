"""Minimal plain-PyTorch stand-in for the few DGL graph operations the FreqDiff/DiffuTKG/NADEx code uses
(DGLGraph, ndata/edata, apply_edges, update_all with a sum reducer, in_degrees). DGL has no wheels for recent PyTorch."""
import torch
from . import function  # noqa: F401


class _Frame(dict):
    def update(self, *a, **k):
        dict.update(self, *a, **k)


class _Batch:
    def __init__(self, data, src=None, dst=None):
        self.data, self.src, self.dst = data, src, dst


class _View(dict):
    def __init__(self, frame, idx):
        super().__init__()
        self._f, self._i = frame, idx

    def __getitem__(self, k):
        return self._f[k][self._i]


class DGLGraph:
    def __init__(self):
        self._n = 0
        self._src = torch.zeros(0, dtype=torch.long)
        self._dst = torch.zeros(0, dtype=torch.long)
        self.ndata, self.edata = _Frame(), _Frame()

    def add_nodes(self, n):
        self._n += int(n)

    def add_edges(self, src, dst):
        self._src = torch.cat([self._src, torch.as_tensor(src, dtype=torch.long).view(-1)])
        self._dst = torch.cat([self._dst, torch.as_tensor(dst, dtype=torch.long).view(-1)])

    def number_of_nodes(self):
        return self._n

    num_nodes = number_of_nodes

    def number_of_edges(self):
        return len(self._src)

    def in_degrees(self, v=None):
        d = torch.bincount(self._dst, minlength=self._n).to(self._dst.device)
        if v is None:
            return d
        return d[torch.as_tensor(list(v) if isinstance(v, range) else v, dtype=torch.long, device=d.device)]

    def apply_edges(self, func):
        out = func(_Batch(self.edata, _View(self.ndata, self._src), _View(self.ndata, self._dst)))
        self.edata.update(out)

    def update_all(self, message_func, reduce_func, apply_node_func=None):
        msgs = message_func(_Batch(self.edata, _View(self.ndata, self._src), _View(self.ndata, self._dst)))
        m = msgs[reduce_func.msg]
        agg = torch.zeros((self._n,) + tuple(m.shape[1:]), dtype=m.dtype, device=m.device).index_add_(0, self._dst.to(m.device), m)
        self.ndata[reduce_func.out] = agg
        if apply_node_func is not None:
            self.ndata.update(apply_node_func(_Batch(self.ndata)))

    def to(self, device, *a, **k):
        self._src, self._dst = self._src.to(device), self._dst.to(device)
        for fr in (self.ndata, self.edata):
            for key, v in list(fr.items()):
                if torch.is_tensor(v):
                    fr[key] = v.to(device)
        return self

    @property
    def device(self):
        return self._src.device


def graph(data, num_nodes=None, **k):
    g = DGLGraph()
    s, d = data
    g.add_nodes(num_nodes if num_nodes is not None else int(max(max(s), max(d))) + 1)
    g.add_edges(s, d)
    return g
