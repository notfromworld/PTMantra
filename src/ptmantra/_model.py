import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ._context import CompetitiveContext, MaskedGRU
from ._elastic import ElasticBlock
from ._features import DIVISOR
from ._layers import initialized, masked_mean, masked_softmax
from ._position import AdaptivePosition, PositionalModulation, local_offsets


POSITION_MODE = 'adaptive'
CONFIGS = {
    'd1_s4': {'depth': 1, 'offset_limit': 4, 'halo': 6},
}
EXPECTED_PARAMETERS = {'d1_s4': 314068}


def residual_gate():
    net = nn.Sequential(nn.Linear(192, 64), nn.GELU(), nn.Linear(64, 64))
    nn.init.zeros_(net[-1].weight)
    nn.init.constant_(net[-1].bias, -2.)
    return net


class StandaloneSNO(nn.Module):
    def __init__(self, architecture='A3', normalizers=None, seed=43, variant='d1_s4'):
        super().__init__()
        if architecture != 'A3':
            raise ValueError(architecture)
        self.architecture, self.seed = architecture, seed
        self.variant=variant;self.config=CONFIGS[variant];self.halo=self.config['halo']
        if variant not in EXPECTED_PARAMETERS:raise ValueError(variant)
        self.local_coordinates_encoder = AdaptivePosition()
        self.global_coordinates_encoder = AdaptivePosition()
        self.register_buffer('local_coordinates', local_offsets())
        self.register_buffer('divisor', torch.tensor(DIVISOR))
        for domain in ('local', 'outer'):
            for attr in ('mean', 'scale'):
                default = torch.zeros(26) if attr == 'mean' else torch.ones(26)
                value = default if normalizers is None else torch.as_tensor(normalizers[domain + '_' + attr]).clone()
                if value.shape != (26,) or not torch.isfinite(value).all() or (attr == 'scale' and (value <= 0).any()):
                    raise ValueError('Invalid normalizer')
                self.register_buffer(domain + '_' + attr, value.float())
        stem = lambda: nn.Sequential(nn.Linear(26, 64), nn.LayerNorm(64))
        project = lambda n: nn.Sequential(nn.Linear(n, 64), nn.GELU(), nn.LayerNorm(64))
        self.local_embed = initialized(stem, seed + 101)
        self.global_embed = initialized(stem, seed + 102)
        def property_encoder():
            net=nn.Sequential(nn.Linear(3,16),nn.GELU(),nn.Linear(16,64))
            nn.init.zeros_(net[-1].weight);nn.init.zeros_(net[-1].bias)
            return net
        self.local_property = initialized(property_encoder,seed+301)
        self.global_property = initialized(property_encoder,seed+302)
        self.local_property_gate=nn.Parameter(torch.tensor(-2.))
        self.global_property_gate=nn.Parameter(torch.tensor(-2.))
        self.local_position = initialized(PositionalModulation, seed + 103)
        self.global_position = initialized(PositionalModulation, seed + 104)
        self.seed_query = initialized(lambda: project(128), seed + 105)
        self.local_elastic = nn.ModuleList([initialized(lambda:ElasticBlock(flexible=variant=="flex"), seed + 110 + i) for i in range(2)])
        self.global_elastic = initialized(lambda:ElasticBlock(limit=self.config['offset_limit']), seed + 112)
        self.global_extra=nn.ModuleList([initialized(lambda:ElasticBlock(limit=self.config['offset_limit']),seed+113+i) for i in range(self.config['depth']-1)])
        self.local_fuse = initialized(lambda: project(192), seed + 120)
        self.global_fuse = initialized(lambda: project(192), seed + 121)
        self.head = initialized(lambda: nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Dropout(.1), nn.Linear(64, 1)), seed + 122)
        factory = CompetitiveContext
        self.local_context = initialized(factory, seed + 130)
        self.global_context = initialized(factory, seed + 131)
        self.chunk_block = 32
        self.use_checkpoint = True
        self.checkpoint_policy = 'selective'
        self.checkpoint_residue_budget = 600000
        self.checkpoint_context = False
        if architecture in ('A2', 'A4'):
            self.retrieval = initialized(lambda: nn.MultiheadAttention(64, 4, batch_first=True), seed + 200)
            self.retrieval_project = initialized(lambda: nn.Linear(64, 64), seed + 201)
            self.retrieval_gate = initialized(lambda: residual_gate(), seed + 202)
        if architecture in ('A3', 'A4'):
            self.pool_query = initialized(lambda: nn.Linear(64, 64), seed + 210)
            self.pool_key = initialized(lambda: nn.Linear(64, 64), seed + 211)
            self.pool_gate = initialized(lambda: residual_gate(), seed + 212)

        if sum(p.numel() for p in self.parameters()) != EXPECTED_PARAMETERS[variant]:
            raise RuntimeError('Parameter count mismatch')

    def normalize(self, x, mask, domain):
        # Mask BEFORE arithmetic, preventing invalid NaN/extreme values leaking.
        clean = torch.where(mask[..., None], x, 0)
        value = (clean.float() - getattr(self, domain + '_mean')) / getattr(self, domain + '_scale') / self.divisor
        return value * mask[..., None]

    def summarize(self, h, q, pos, mask, local, return_aux):
        return (self.local_context if local else self.global_context)(h, q, pos, mask, local, return_aux)

    @property
    def train_position_mode(self):
        return POSITION_MODE

    def encode_chunk_block(self, x, mask, pos, q, return_aux=False):
        core_valid=pos[...,4].bool();pos=pos[...,:4]
        normalized=self.normalize(x, mask, 'outer')
        h = (self.global_embed(normalized) + self.global_property_gate.sigmoid()*self.global_property(normalized[...,23:26])*mask[...,None]).float()
        with torch.autocast(device_type=h.device.type, enabled=False):
            h = self.global_position(h, pos, mask)
            core = slice(self.halo,self.halo+15)
            h, penalty, aux = self.global_elastic(h, q, pos, mask, return_aux, penalty_mask=core_valid)
            block_penalties=[penalty];blocks=[aux]
            for layer in self.global_extra:
                h,term,details=layer(h,q,pos,mask,return_aux,penalty_mask=core_valid)
                block_penalties.append(term);blocks.append(details)
            penalty=torch.stack(block_penalties).mean()
            if return_aux:aux={'blocks':blocks}
            h=h[:,:,core];mask=core_valid[:,:,core]
            mean = masked_mean(h, mask, 2)
            if self.architecture in ('A3', 'A4'):
                scores = (self.pool_query(q)[:, None, None] * self.pool_key(h)).sum(-1) / 8.
                weights = masked_softmax(scores, mask)
                attention = (weights[..., None] * h).sum(2)
                gate = self.pool_gate(torch.cat((q[:, None].expand_as(mean), mean, attention), -1)).sigmoid()
                tokens = (mean + gate * (attention - mean)) * mask.any(-1)[..., None]
                if return_aux: aux.update(pool_weights=weights, pool_gate=gate)
            else:
                tokens = mean
        return tokens, penalty, aux

    def forward(self, x_local, mask_local, x_outer, mask_outer, outer_coordinates,
                return_aux=False, position_mode=POSITION_MODE):
        if position_mode != POSITION_MODE:
            raise ValueError('Adaptive A3 requires adaptive position mode for both training and prediction')
        b = len(x_local)
        if x_local.shape != (b, 61, 26) or x_outer.shape[-2:] != (15+2*self.halo, 26):
            raise ValueError('Expected local61 and outer15+two halos')
        if x_outer.shape[:3] != mask_outer.shape or mask_outer.shape != outer_coordinates.shape:
            raise ValueError('Global mask/coordinate mismatch')
        if x_outer.shape[1] % 2 or not mask_local[:, 30].all():
            raise ValueError('Invalid flank layout or target')
        ml, mo = mask_local.bool(), mask_outer.bool()
        local_pos = self.local_coordinates_encoder(self.local_coordinates[None].expand(b, -1), ml)
        core = slice(self.halo,self.halo+15)
        core_mask=torch.zeros_like(mo)
        core_mask[:,:,core]=mo[:,:,core] & (outer_coordinates[:,:,core].abs()>30)
        # Halo residues retain their true coordinates; normalize by full valid context.
        global_pos = self.global_coordinates_encoder(outer_coordinates, mo)
        packed_pos=torch.cat((global_pos,core_mask[...,None].float()),-1)
        normalized=self.normalize(x_local, ml, 'local')
        hl = (self.local_embed(normalized) + self.local_property_gate.sigmoid()*self.local_property(normalized[...,23:26])*ml[...,None]).float()
        with torch.autocast(device_type=hl.device.type, enabled=False):
            hl = self.local_position(hl, local_pos, ml)
            q0 = self.seed_query(torch.cat((hl[:, 30], masked_mean(hl, ml, 1)), -1))
            penalties, elastic_aux = [], []
            for layer in self.local_elastic:
                h, penalty, aux = layer(hl[:, None], q0, local_pos[:, None], ml[:, None], return_aux)
                hl = h[:, 0]
                penalties.append(penalty)
                elastic_aux.append(aux)
            zl, zr, local_aux = self.local_context(hl, q0, local_pos, ml, True, return_aux)
            q = self.local_fuse(torch.cat((hl[:, 30], zl, zr), -1))
        # Checkpoint independent chunk blocks; never crop biological context.
        checkpoint_chunks = self.use_checkpoint and (self.checkpoint_policy == 'always' or mask_outer.numel() > self.checkpoint_residue_budget)
        chunks, global_aux_blocks = [], []
        global_penalty = q.sum() * 0
        for start in range(0, x_outer.shape[1], self.chunk_block):
            x, m, p = x_outer[:, start:start+self.chunk_block], mo[:, start:start+self.chunk_block], packed_pos[:, start:start+self.chunk_block]
            if self.training and checkpoint_chunks and not return_aux:
                z, penalty, aux = checkpoint(self.encode_chunk_block, x, m, p, q, use_reentrant=False)
            else:
                z, penalty, aux = self.encode_chunk_block(x, m, p, q, return_aux)
            chunks.append(z)
            global_penalty = global_penalty + penalty * core_mask[:, start:start+self.chunk_block].sum()
            if return_aux: global_aux_blocks.append(aux)
        penalties.append(global_penalty / core_mask.sum().clamp_min(1))
        with torch.autocast(device_type=hl.device.type, enabled=False):
            tokens = torch.cat(chunks, 1)
            chunk_pos, chunk_mask = masked_mean(global_pos, core_mask, 2), core_mask.any(-1)
            if self.training and self.use_checkpoint and self.checkpoint_context and not return_aux:
                gl, gr, context_aux = checkpoint(self.global_context, tokens, q, chunk_pos, chunk_mask, False, False, use_reentrant=False)
            else:
                gl, gr, context_aux = self.global_context(tokens, q, chunk_pos, chunk_mask, False, return_aux)
            has_global = chunk_mask.any(-1)[:, None]
            memory = self.global_fuse(torch.cat((q, gl, gr), -1)) * has_global
            global_state = memory
            retrieval_aux = {}
            if self.architecture in ('A2', 'A4'):
                # MHA cannot softmax an all-masked row: unmask one zero dummy, then zero its output.
                safe_mask = chunk_mask.clone()
                safe_mask[:, 0] |= ~has_global[:, 0]
                retrieval, weights = self.retrieval(q[:, None], tokens, tokens,
                    key_padding_mask=~safe_mask, need_weights=return_aux, average_attn_weights=False)
                retrieval = retrieval[:, 0] * has_global
                gate = self.retrieval_gate(torch.cat((q, memory, retrieval), -1)).sigmoid()
                global_state = (memory + gate * self.retrieval_project(retrieval)) * has_global
                if return_aux: retrieval_aux = {'weights': weights * has_global[:, None, None], 'gate': gate}
            logit = self.head(torch.cat((q, global_state), -1)).squeeze(-1)
            regularization = .001 * torch.stack(penalties).mean()
        result = {'logit': logit, 'regularization': regularization}
        if return_aux:
            result.update(local_state=q, global_state=global_state, global_memory=memory,
                          local_position=local_pos, global_position=global_pos, chunk_tokens=tokens,
                          chunk_mask=chunk_mask, local_context=local_aux, global_context=context_aux,
                          local_elastic=elastic_aux, global_elastic=global_aux_blocks, retrieval=retrieval_aux)
        return result


def load_model(path, variant, device):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    expected_variant = 'gru' if variant == 'gru' else 'full'
    if saved['version'] != 'haloptm-mechanisms-v1' or saved['study_variant'] != expected_variant:
        raise ValueError(f'Unexpected checkpoint format in {path.name}')
    model = StandaloneSNO(seed=saved['seed'], variant='d1_s4')
    if variant == 'gru':
        model.local_context = initialized(MaskedGRU, saved['seed'] + 130)
        model.global_context = initialized(MaskedGRU, saved['seed'] + 131)
    model.load_state_dict(saved['state_dict'], strict=True)
    return model.to(device).eval()
