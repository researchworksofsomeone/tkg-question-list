import torch


def scatter_sum(src, index, dim=-1, out=None, dim_size=None):
    dim = dim if dim >= 0 else src.dim() + dim
    index = index.long()
    if index.dim() < src.dim():
        shape = [1] * src.dim(); shape[dim] = -1
        index = index.view(shape).expand_as(src)
    size = list(src.shape)
    size[dim] = int(index.max()) + 1 if dim_size is None else dim_size
    res = torch.zeros(size, dtype=src.dtype, device=src.device)
    return res.scatter_add_(dim, index, src)


scatter_add = scatter_sum
