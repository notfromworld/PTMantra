"""Frozen site inference with the original biochemical inputs and fold geometry."""
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
import torch

from ._features import site_batch
from ._model import load_model
from ._runtime import optimize

SEEDS = (43, 44, 45)
TYPES = tuple(sorted((
    'phosphorylation', 'acetylation', 'ubiquitination', 'hydroxylation',
    'gamma_carboxyglutamic_acid', 'lys_methylation', 'malonylation', 'arg_methylation',
    'crotonylation', 'succinylation', 'glutathionylation', 'sumoylation', 's_nitrosylation',
    'glutarylation', 'citrullination', 'o_linked_glycosylation', 'n_linked_glycosylation',
    'sulfhydration',
)))
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / 'models'


def sequence_text(sequence):
    sequence = ''.join(sequence.split()).removesuffix('*').upper()
    if not re.fullmatch('[A-Z]+', sequence):
        raise ValueError('Provide a nonempty amino-acid sequence using letters A–Z')
    return sequence


def normalise_ptm(name):
    key = re.sub(r'[^a-z0-9]+', '_', name.strip().lower()).strip('_')
    return {
        'arginine_methylation': 'arg_methylation', 'lysine_methylation': 'lys_methylation',
        's_sulfhydration': 'sulfhydration', 's_glutathionylation': 'glutathionylation',
        'gamma_carboxylation': 'gamma_carboxyglutamic_acid', 'oglcnac': 'o_glcnac',
        'o_glcnacylation': 'o_glcnac', 'phosphorylation_serine_threonine': 'phosphorylation',
    }.get(key, key)


@dataclass(frozen=True)
class SiteScore:
    position: int
    residue: str
    probability: float


class Registry:
    def __init__(self, model_dir=DEFAULT_MODEL_DIR, device='auto', batch_size=128):
        self.root = Path(model_dir)
        self.specs = json.loads((self.root/'registry.json').read_text())['predictors']
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if device=='auto' else torch.device(device)
        if self.device.type not in ('cpu','cuda') or self.device.type=='cuda' and not torch.cuda.is_available():
            raise ValueError(f'Unavailable inference device {self.device}')
        if not isinstance(batch_size,int) or batch_size < 1:
            raise ValueError('Batch size must be a positive integer')
        self.batch_size = batch_size
        self._active = None
        self._models = []

    def clear(self):
        self._models = []
        self._active = None

    def _open(self, name, fold):
        spec = self.specs.get(name)
        if spec is None:
            raise ValueError(f'Unknown PTM {name!r}. Use list-models to see supported PTMs.')
        checkpoints = spec['folds'].get(str(fold))
        if checkpoints is None:
            raise ValueError(f'{spec["name"]} uses fixed checkpoints and has no fold {fold}')
        if self._active != (name, fold):
            self.clear()
            self._models = [optimize(load_model(self.root / c['file'], 'gru', self.device),
                                     compile_encoder=False) for c in checkpoints]
            self._active = name, fold
        return self._models

    def fits(self, name, sequence, position):
        return 1 <= position <= len(sequence) and sequence[position-1] in self.specs[name]['residues']

    @torch.inference_mode()
    def _extract(self, name, seq, positions, fold, features):
        models = self._open(name, fold)
        batch_size = max(1,min(self.batch_size,12000//max(1,len(seq)//8)))
        for start in range(0,len(positions),batch_size):
            batch = positions[start:start+batch_size]
            encoded=site_batch(seq,np.asarray(batch)-1,models[0].halo,self.device)
            probabilities, contexts=[],[]
            for model in models:
                states=[]
                hook = (model.head.register_forward_pre_hook(lambda _, args: states.append(args[0]))
                        if features else None)
                try:
                    probabilities.append(model(*encoded)['logit'].float().sigmoid())
                finally:
                    if hook is not None:
                        hook.remove()
                if features:
                    contexts.append(states[0].float())
            scores = torch.stack(probabilities,dim=1).cpu().numpy()
            if not np.isfinite(scores).all():
                raise ValueError(f'Nonfinite site prediction for {name}')
            if features:
                state = torch.stack(contexts, dim=1).cpu().numpy()
                if not np.isfinite(state).all():
                    raise ValueError(f'Nonfinite site representation for {name}')
                yield from zip(scores,state,strict=True)
            else:
                for position, score in zip(batch,scores,strict=True):
                    yield SiteScore(position,seq[position-1],float(score.mean(dtype=np.float64)))

    def scan(self, name, sequence, positions=None, fold=1):
        name = normalise_ptm(name)
        sequence = sequence_text(sequence)
        if name not in self.specs:
            raise ValueError(f'Unknown PTM {name!r}. Use list-models to see supported PTMs.')
        eligible = self.specs[name]['residues']
        if positions is None:
            positions = [i for i, residue in enumerate(sequence,1) if residue in eligible]
        else:
            positions = list(positions)
            if not all(self.fits(name,sequence,p) for p in positions):
                raise ValueError(f'{name} requires one-based coordinates with residues {eligible}')
        return list(self._extract(name,sequence,positions,fold,features=False)) if positions else []

    def endpoint_features(self, name, seq, positions):
        if not all(self.fits(name,seq,p) for p in positions):
            raise ValueError(f'Ineligible endpoint for {name}')
        return self._extract(name,seq,positions,1,features=True)
