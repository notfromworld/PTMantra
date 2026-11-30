import json
from pathlib import Path

import numpy as np
import torch


AA = 'ACDEFGHIKLMNPQRSTVWY'
HYDROPATHY = dict(zip(AA, (1.8, 2.5, -3.5, -3.5, 2.8, -.4, -3.2, 4.5, -3.9, 3.8,
                          1.9, -3.5, -1.6, -3.5, -4.5, -.8, -.7, 4.2, -.9, -1.3)))
FEATURE_NAMES = list(AA) + ['hydropathy', 'basic', 'cysteine', 'CHOC760102', 'BIGC670101', 'BIOV880101']
LOOKUP = np.zeros((256, 26), np.float32)
for i, aa in enumerate(AA):
    LOOKUP[ord(aa), i] = 1
    LOOKUP[ord(aa), 20:23] = HYDROPATHY[aa], aa in 'KRH', aa == 'C'
SCALES = json.loads(Path(__file__).with_name('residue_scales.json').read_text())
assert SCALES['accessions'] == FEATURE_NAMES[23:] and SCALES['alphabet'] == AA
for i, aa in enumerate(AA):
    LOOKUP[ord(aa), 23:] = np.asarray(SCALES['normalized_values'], np.float32)[:, i]
LOCAL_OFFSETS = np.arange(-30, 31)
DIVISOR = np.r_[np.full(20, np.sqrt(20)), np.ones(6)].astype(np.float32)


def site_batch(sequence, sites, halo, device, window_radius=None):
    features = LOOKUP[np.frombuffer(sequence.encode('ascii'), dtype=np.uint8)]
    targets = np.asarray(sites, dtype=np.int64)

    def extract(offsets, present):
        absolute = targets.reshape((-1,) + (1,) * (offsets.ndim - 1)) + offsets
        valid = (absolute >= 0) & (absolute < len(sequence)) & present
        values = features[np.where(valid, absolute, 0)]
        return values, valid

    if window_radius is None:
        left = (np.maximum(0, targets - 30) + 14) // 15
        right = (np.maximum(0, len(sequence) - targets - 31) + 14) // 15
        local_mask = True
    else:
        left = right = np.zeros_like(targets)
        local_mask = np.abs(LOCAL_OFFSETS) <= window_radius

    side = max(1, int(left.max()), int(right.max()))
    chunks = np.arange(-side, side)
    offsets = (chunks * 15 + np.where(chunks < 0, -30, 31))[:, None]
    offsets = offsets + np.arange(-halo, 15 + halo)
    present = (chunks[None, :] >= -left[:, None]) & (chunks[None, :] < right[:, None])

    local, valid_local = extract(LOCAL_OFFSETS[None, :], local_mask)
    outer, valid_outer = extract(offsets[None, :, :], present[:, :, None])
    coords = np.where(present[:, :, None], offsets, 0).astype(np.float32)
    return tuple(torch.as_tensor(x, device=device) for x in
                 (local, valid_local, outer, valid_outer, coords))
