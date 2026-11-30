"""Execution-only packing for the original A3; no new parameters or model layers."""
from types import MethodType

import torch


def optimize(model, compile_encoder=True, retained_residue_budget=500000):
    """Keep the original forward, ordering, chunk boundaries and loss reduction.

    Empty chunks have exactly zero tokens and offset penalty. Gather valid chunks
    as independent singleton chunk domains and scatter their outputs back into
    the original layout before the unchanged competitive-memory scan.
    """
    original_encode = model.encode_chunk_block
    encoder = torch.compile(original_encode, dynamic=True) if compile_encoder else original_encode
    original_forward = model.forward
    keys = tuple(model.state_dict())

    def encode(this, x, mask, pos, q, return_aux=False):
        # Interpretation exports retain the original dense auxiliary shapes.
        if return_aux:
            return original_encode(x, mask, pos, q, True)
        b, n = mask.shape[:2]
        indices = mask.any(-1).reshape(-1).nonzero().flatten()
        if indices.numel() == 0:
            # Preserve zero gradients (rather than None) for the same parameters,
            # including AdamW weight-decay semantics for all-local proteins.
            z, penalty, aux = encoder(x[:1, :1], mask[:1, :1], pos[:1, :1], q[:1])
            return z.expand(b, n, -1), penalty, aux
        owners = torch.div(indices, n, rounding_mode='floor')
        px = x.reshape(-1, x.shape[-2], x.shape[-1]).index_select(0, indices)[:, None]
        pm = mask.reshape(-1, mask.shape[-1]).index_select(0, indices)[:, None]
        pp = pos.reshape(-1, pos.shape[-2], pos.shape[-1]).index_select(0, indices)[:, None]
        pq = q.index_select(0, owners)
        z, penalty, aux = encoder(px, pm, pp, pq)
        dense = z.new_zeros((b * n, 64)).index_copy(0, indices, z[:, 0])
        return dense.reshape(b, n, 64), penalty, aux

    def forward(this, x_local, mask_local, x_outer, mask_outer, outer_coordinates,
                return_aux=False, position_mode='adaptive'):
        # Count real residues, not padding. Large batches still recompute rather
        # than truncate context or change the effective sample batch size.
        if this.training and not return_aux:
            this.use_checkpoint = (mask_outer._valid_residues if hasattr(mask_outer, '_valid_residues') else int(mask_outer.sum())) > retained_residue_budget
            this.checkpoint_policy = 'always'
        return original_forward(x_local, mask_local, x_outer, mask_outer,
                                outer_coordinates, return_aux, position_mode)

    model.encode_chunk_block = MethodType(encode, model)
    model.forward = MethodType(forward, model)
    assert tuple(model.state_dict()) == keys
    return model

