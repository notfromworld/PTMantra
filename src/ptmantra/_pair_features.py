"""Symmetric pair features and fallback encoding from the study implementation."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.special import logit
from sklearn.feature_extraction import DictVectorizer

from .predict import SEEDS, TYPES
from ._pairwise import BLOCK, EPSILON, COMPONENTS, TYPE, Projection, activity_matrix, interaction

SLICES = {'Complete': slice(0, 128)}

@dataclass
class Batch:
    base: sparse.csr_matrix
    states: sparse.csr_matrix
    available: sparse.csr_matrix
    left: np.ndarray
    right: np.ndarray

    def linear(self):
        return sparse.hstack([self.base, self.additive()], format='csr')

    def additive(self):
        return sparse.hstack([self.states[self.left] + self.states[self.right],
                              self.available[self.left] + self.available[self.right]], format='csr')


def sites_in(pairs):
    return sorted({s for p in pairs for s in (p.left, p.right)},
                  key=lambda s: (s.ptm, s.sequence, s.position, s.residue, s.reason))


def base_values(pairs, raw):
    probabilities = {s: logit(np.clip(np.mean(raw[s][0], dtype=np.float64), EPSILON, 1 - EPSILON)) for s in raw}
    numeric = np.full((len(pairs), 4), np.nan)
    categories = []
    for i, p in enumerate(pairs):
        ends = (p.left, p.right)
        scores = [probabilities[s.predictor_site] for s in ends if s.predictor_site in probabilities]
        numeric[i, 0] = np.log1p(p.distance)
        if scores:
            numeric[i, 1] = sum(scores)
        if len(scores) == 2:
            a, b = scores
            numeric[i, 2:] = abs(a - b), a * b
        missing = sorted(f'{s.ptm}/{s.residue}' for s in ends if s.predictor_site is None)
        categories.append({'ptm_pair': '|'.join(sorted(p.types)), 'available': str(len(scores)),
                           **({'fallback_types': '|'.join(missing)} if missing else {})})
    return numeric, categories


def blocks(typed, values, type_count=len(TYPES)):
    rows, cols = np.nonzero(values)
    width = values.shape[1]
    return sparse.csr_matrix((values[rows, cols], (rows, width * typed[rows] + cols)),
                             shape=(len(values), width * type_count))


class Baseline:
    def __init__(self, pairs, raw):
        inputs, types = base_values(pairs, raw)
        self.mean = np.nanmean(inputs, axis=0)
        scale = np.nanstd(inputs, axis=0)
        self.scale = np.where(scale > 0, scale, 1.0)
        self.types = DictVectorizer().fit(types)

    def matrix(self, pairs, raw):
        inputs, types = base_values(pairs, raw)
        # A zero here is the train-centred value after masking, with separate availability indicators.
        numeric = np.where(np.isfinite(inputs), (inputs - self.mean) / self.scale, 0)
        return sparse.hstack([sparse.csr_matrix(numeric), self.types.transform(types)], format='csr')


class States:
    def __init__(self, mode, pairs, raw, predictor_types=None, compact_interactions=False):
        self.mode = mode
        self.region = SLICES.get(mode, SLICES['Complete'])
        self.width = COMPONENTS if mode == 'PCA' else self.region.stop - self.region.start
        if predictor_types is not None:
            self.type_codes = {name: i for i, name in enumerate(predictor_types)}
        self.fit_sites = {s.predictor_site for s in sites_in(pairs) if not s.reason}
        by_type = defaultdict(list)
        for site in sorted(self.fit_sites):
            by_type[site.ptm].append(raw[site][1][:, self.region])
        self.transforms = {}
        for ptm, values in by_type.items():
            states = np.stack(values, axis=1)
            for k, vals in enumerate(states):
                method = Projection
                self.transforms[ptm, k] = method.fit(vals) if len(vals) >= 2 else None
        if compact_interactions and mode == 'PCA':
            represented = {ptm for (ptm, _), transform in self.transforms.items()
                           if transform is not None and transform.basis.size}
            combinations = set()
            for pair in pairs:
                ends = (pair.left.predictor_site, pair.right.predictor_site)
                if all(site is not None and site.ptm in represented for site in ends):
                    combinations.add(tuple(sorted(self.type_codes[site.ptm] for site in ends)))
            # Preserve the old upper-triangle order among surviving coordinates.
            basis = np.eye(BLOCK)[:1]
            dimension = BLOCK * len(self.type_codes)
            columns = {key: interaction(*key, basis, basis, dimension=dimension)[0]
                       for key in combinations}
            ordered = np.sort(np.concatenate(list(columns.values()))) if columns else np.empty(0, dtype=int)
            self.interaction_columns = {key: np.searchsorted(ordered, cols) for key, cols in columns.items()}
            self.interaction_width = len(ordered)

    def batch(self, base, pairs, raw, unrestricted=False):
        sites = sites_in(pairs)
        lookup = {s: i for i, s in enumerate(sites)}
        types = getattr(self, 'type_codes', TYPE)
        kind = np.asarray([types[s.predictor_site.ptm] if s.predictor_site else 0 for s in sites])
        values = np.zeros((len(sites), len(SEEDS), self.width))
        available = np.zeros((len(sites), len(SEEDS)))
        for i, s in enumerate(sites):
            if s.reason:
                continue
            h = raw[s.predictor_site][1][:, self.region]
            for k, member in enumerate(h):
                transform = self.transforms.get((s.predictor_site.ptm, k))
                if transform is not None:
                    z = transform.transform(member)
                    values[i, k, :len(z)] = z
                    available[i, k] = 1
        values = values.reshape(len(sites), -1)
        values /= np.maximum(1, np.linalg.norm(values, axis=1, keepdims=True))
        left, right = (np.array([lookup[getattr(p, side)] for p in pairs]) for side in ('left', 'right'))
        batch = Batch(base, blocks(kind, values, len(types)), blocks(kind, available, len(types)), left, right)
        tensor = None
        if unrestricted:
            assert values.shape[1] == BLOCK
            dimension = BLOCK * len(types)
            compact = getattr(self, 'interaction_columns', None)
            width = dimension * (dimension + 1) // 2 if compact is None else self.interaction_width
            groups = defaultdict(list)
            for i, (l, r) in enumerate(zip(left, right, strict=True)):
                key = tuple(sorted((kind[l], kind[r])))
                if (compact is None or key in compact) and available[l].any() and available[r].any():
                    groups[kind[l], kind[r]].append(i)
            rows, cols, data = [], [], []
            for (a, b), subset in groups.items():
                col, val = interaction(a, b, values[left[subset]], values[right[subset]], dimension=dimension)
                if compact is not None:
                    col = compact[tuple(sorted((a, b)))]
                rows.append(np.broadcast_to(np.asarray(subset)[:, None], val.shape))
                cols.append(np.broadcast_to(col, val.shape))
                data.append(val)
            tensor = (activity_matrix(len(pairs), width,
                                      [v.ravel() for v in rows], [v.ravel() for v in cols],
                                      [v.ravel() for v in data]) if rows else
                      sparse.csr_matrix((len(pairs), width)))
        return batch, tensor
