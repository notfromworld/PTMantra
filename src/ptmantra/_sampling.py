"""Copied tested interpolation from nonvanilla601; see docs/provenance.md."""
import math
import torch

def interpolate_1d(h, mask, coordinates):
    """h [...,T,D], coordinates [...,T,K]. No sampling across chunks.

    Invalid endpoints have zero weight; surviving weights are renormalized.
    Integer coordinates reproduce the valid token exactly. Gather clamps only
    its safe array index, never the coordinate or its validity predicate.
    """
    length, width = h.shape[-2:]
    count = math.prod(h.shape[:-2])
    flat, valid = h.reshape(count, length, width), mask.reshape(count, length)
    coords = coordinates.reshape(count, -1)
    lo = coords.floor()
    hi = lo + 1
    wl, wh = hi - coords, coords - lo
    values = []
    weights = []
    for index, weight in ((lo, wl), (hi, wh)):
        safe = index.long().clamp(0, length - 1)
        ok = (index >= 0) & (index < length) & valid.gather(1, safe)
        weight = weight * ok
        token = flat.gather(1, safe[..., None].expand(-1, -1, width))
        values.append(torch.where(ok[..., None], token, 0) * weight[..., None])
        weights.append(weight)
    result = (values[0] + values[1]) / (weights[0] + weights[1]).clamp_min(1e-8)[..., None]
    return result.reshape(*coordinates.shape, width)
