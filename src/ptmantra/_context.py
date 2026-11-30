"""Arbitrary-length local/global contexts, preserving separate flank scans."""
import math
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.nn import functional as F


def flank_layout(tokens, mask, position, local):
    if local:
        left, right = slice(0, 30), slice(31, 61)
    else:
        split = tokens.shape[1] // 2
        if tokens.shape[1] % 2:
            raise ValueError('Global chunks must have equal flank lengths')
        left, right = slice(0, split), slice(split, 2 * split)
    # Both scans run from far to near target. Left is N->C; right is C->N.
    return (torch.stack((tokens[:, left], tokens[:, right].flip(1)), 1),
            torch.stack((mask[:, left], mask[:, right].flip(1)), 1),
            torch.stack((position[:, left], position[:, right].flip(1)), 1))


def competitive_step(a, b, ua, ub, ga, gb, ka, kb):
    return ((1 - ga) * a + ga * ua / (1 + ka * b),
            (1 - gb) * b + gb * ub / (1 + kb * a))


class CompetitiveContext(nn.Module):
    def __init__(self, input_dropout=0., inhibition=True):
        super().__init__()
        self.input_dropout = input_dropout
        self.inhibition_enabled = inhibition
        self.a = nn.Linear(132, 192)
        self.b = nn.Linear(132, 192)
        self.compress = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.LayerNorm(64))
        for layer in (self.a, self.b):
            with torch.no_grad():
                layer.bias[64:128].fill_(math.log(.1 / .9))
                layer.bias[128:].fill_(math.log(math.expm1(.1)))
                layer.weight[128:].zero_()
        if not inhibition:
            for name in ('a', 'b'):
                original = getattr(self, name)
                reduced = nn.Linear(132, 128)
                with torch.no_grad():
                    reduced.weight.copy_(original.weight[:128])
                    reduced.bias.copy_(original.bias[:128])
                setattr(self, name, reduced)

    def forward(self, tokens, query, position, mask, local, return_aux=False):
        x, valid, pos = flank_layout(tokens, mask, position, local)
        b, _, length, _ = x.shape
        if self.training and self.input_dropout:
            # One channel mask per sample/flank, shared across sequence steps.
            keep = x.new_empty(b, 2, 1, 64).bernoulli_(1 - self.input_dropout) / (1 - self.input_dropout)
            x = x * keep
        joint = torch.cat((x, query[:, None, None].expand(-1, 2, length, -1), pos), -1)
        if self.inhibition_enabled:
            ua, ga, ka = self.a(joint).chunk(3, -1)
            ub, gb, kb = self.b(joint).chunk(3, -1)
            ka, kb = F.softplus(ka), F.softplus(kb)
        else:
            ua, ga = self.a(joint).chunk(2, -1)
            ub, gb = self.b(joint).chunk(2, -1)
            ka, kb = torch.zeros_like(ua), torch.zeros_like(ub)
        ua, ub, ga, gb = ua.sigmoid(), ub.sigmoid(), ga.sigmoid(), gb.sigmoid()
        a = x.new_zeros(b, 2, 64)
        other = torch.zeros_like(a)
        states = []
        for k in range(length):
            na, nb = competitive_step(a, other, ua[:, :, k], ub[:, :, k], ga[:, :, k], gb[:, :, k], ka[:, :, k], kb[:, :, k])
            a = torch.where(valid[:, :, k, None], na, a)
            other = torch.where(valid[:, :, k, None], nb, other)
            if return_aux:
                states.append(torch.stack((a, other), 3))
        z = self.compress(torch.cat((a, other), -1)) * valid.any(-1)[..., None]
        aux = {'memory': torch.stack(states, 2), 'gates': torch.stack((ga, gb), -1),
               'inhibition': torch.stack((ka, kb), -1), 'valid': valid} if return_aux else {}
        return z[:, 0], z[:, 1], aux


class MaskedGRU(nn.Module):
    """Same far-to-near flank ordering; invalid slots cannot update the state."""
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(132, 83, batch_first=True)
        self.project = nn.Sequential(nn.Linear(83, 64), nn.GELU(), nn.LayerNorm(64))

    def forward(self, tokens, query, position, mask, local, return_aux=False):
        x, valid, pos = flank_layout(tokens, mask, position, local)
        b, _, length, _ = x.shape
        joint = torch.cat((x, query[:, None, None].expand(-1, 2, length, -1), pos), -1).reshape(b*2, length, 132)
        valid = valid.reshape(b*2, length)
        # Stable compaction preserves order while handling leading and internal padding.
        order = torch.argsort(valid.to(torch.int8), descending=True, stable=True, dim=1)
        joint = joint.gather(1, order[..., None].expand(-1, -1, 132))
        counts = valid.sum(1)
        packed = pack_padded_sequence(joint, counts.clamp_min(1).cpu(), batch_first=True, enforce_sorted=False)
        _, state = self.gru(packed)
        z = self.project(state[0].float())*counts.gt(0)[:, None]
        z = z.reshape(b, 2, 64)
        return z[:, 0], z[:, 1], {}
