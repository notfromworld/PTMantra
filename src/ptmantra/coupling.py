"""The frozen manuscript PTMantra-Coupling classifier."""
from collections import defaultdict
from dataclasses import dataclass
import json

import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.feature_extraction import DictVectorizer

from ._pair_features import Baseline, States
from ._pairwise import Projection
from .predict import normalise_ptm, sequence_text

SUPPORTED = frozenset({
    'acetylation','arg_methylation','lys_methylation','phosphorylation','sumoylation','ubiquitination'
})


@dataclass(frozen=True)
class Endpoint:
    ptm: str
    sequence: str
    position: int


@dataclass(frozen=True)
class Site:
    ptm: str
    residue: str
    sequence: str
    position: int
    reason: str = ''

    @property
    def predictor_site(self):
        return Endpoint(self.ptm,self.sequence,self.position) if not self.reason else None


@dataclass(frozen=True)
class Pair:
    left: Site
    right: Site

    @property
    def distance(self):
        return abs(self.left.position-self.right.position)

    @property
    def types(self):
        return self.left.ptm,self.right.ptm


class Coupling:
    def __init__(self, registry):
        self.registry = registry
        with np.load(registry.root/'coupling.npz',allow_pickle=False) as z:
            meta=json.loads(str(z['metadata']))
            self.threshold=float(meta['threshold'])
            self.columns=z['columns']
            self.coefficients=z['weights']
            self.intercept=float(z['intercept'])
            self.base=Baseline.__new__(Baseline)
            self.base.mean,self.base.scale=z['base_mean'],z['base_scale']
            self.base.types=DictVectorizer()
            self.base.types.feature_names_=meta['categories']
            self.base.types.vocabulary_={key:i for i,key in enumerate(meta['categories'])}
            self.states=States.__new__(States)
            self.states.mode='PCA'
            self.states.width=meta['pca_width']
            self.states.region=slice(*meta['region'])
            self.states.transforms={}
            for type_name, seed_index, key in meta['projections']:
                self.states.transforms[type_name,seed_index]=(
                    Projection(*(z[f'{key}_{attr}'] for attr in ('columns','center','scale','basis')))
                    if key else None
                )

    def score_features(self,pairs,raw):
        matrix=self.base.matrix(pairs,raw)
        batch,tensor=self.states.batch(matrix,pairs,raw,unrestricted=True)
        full=sparse.hstack([batch.linear(),tensor],format='csr')
        return expit(full[:,self.columns]@self.coefficients + self.intercept)

    def _site(self,name,seq,p):
        if not 1<=p<=len(seq):
            raise ValueError(f'Position {p} lies outside the sequence (1–{len(seq)})')
        residue=seq[p-1]
        name=normalise_ptm(name)
        if name=='methylation':
            name={'K':'lys_methylation','R':'arg_methylation'}.get(residue,name)
        if name not in self.registry.specs and name!='methylation':
            raise ValueError(f'Unknown PTM {name!r}')
        available=name in SUPPORTED and self.registry.fits(name,seq,p)
        return Site(name,residue,seq,p,'' if available else 'encoder unavailable for this endpoint')

    def score(self,requests):
        """Accept (sequence, PTM1, position1, PTM2, position2), returning order-preserving scores."""
        pairs=[]
        for sequence,name1,p1,name2,p2 in requests:
            seq=sequence_text(sequence)
            left=self._site(name1,seq,p1)
            right=self._site(name2,seq,p2)
            if left==right:
                raise ValueError('A pair requires two distinct modification sites or PTMs')
            pairs.append(Pair(left,right))
        if not pairs:
            return []
        pending=defaultdict(set)
        for pair in pairs:
            for site in (pair.left,pair.right):
                if site.predictor_site is not None:
                    pending[site.ptm,site.sequence].add(site.predictor_site)
        raw={}
        for (name,sequence),sites in sorted(pending.items()):
            ordered=sorted(sites,key=lambda site:site.position)
            features=self.registry.endpoint_features(name,sequence,[s.position for s in ordered])
            raw.update(zip(ordered,features,strict=True))
        return list(zip(pairs,self.score_features(pairs,raw),strict=True))
