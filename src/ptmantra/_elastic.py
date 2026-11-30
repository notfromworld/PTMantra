import torch
from torch import nn
from ._sampling import interpolate_1d


class ElasticBlock(nn.Module):
    def __init__(self, flexible=False, limit=2):
        super().__init__()
        self.limit=limit
        self.offset_hidden = nn.Sequential(nn.Linear(132, 64), nn.GELU())
        self.offset = nn.Linear(64, 5)
        self.kernels = nn.Parameter(torch.empty(5, 64, 64))
        nn.init.xavier_uniform_(self.kernels.reshape(320, 64))
        self.gate = nn.Linear(132, 64)
        self.norm = nn.LayerNorm(64)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        if flexible:self.raw_limit=nn.Parameter(torch.tensor(-1.38629436112))

    def forward(self, h, query, position, mask, return_aux=False, penalty_mask=None):
        # Shape [B,N,T,64], with independent sampling domains N=1 or18.
        b, n, length, _ = h.shape
        joint = torch.cat((h, query[:, None, None].expand(-1, n, length, -1), position), -1)
        limit=1+5*self.raw_limit.sigmoid() if hasattr(self,"raw_limit") else self.limit
        offsets = limit * self.offset(self.offset_hidden(joint)).tanh()
        coords = (torch.arange(length, device=h.device)[None, None, :, None]
                  + torch.arange(-2, 3, device=h.device)[None, None, None] + offsets)
        sampled = interpolate_1d(h, mask, coords)
        message = torch.einsum('bntrd,rdf->bntf', sampled, self.kernels)
        y = self.norm(h + self.gate(joint).sigmoid() * message) * mask[..., None]
        pm=mask if penalty_mask is None else penalty_mask
        penalty = (offsets.square() * pm[..., None]).sum() / (pm.sum() * 5).clamp_min(1)
        aux = {'offsets': offsets} if return_aux else {}
        return y, penalty, aux
