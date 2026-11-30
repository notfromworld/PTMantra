"""Pairwise projections and sparse features from the study implementation."""
from dataclasses import dataclass
from math import sqrt
import numpy as np
from scipy import sparse

from .predict import SEEDS, TYPES

COMPONENTS = 8
BLOCK = len(SEEDS) * COMPONENTS
DIM = len(TYPES) * BLOCK
TYPE = {ptm: i for i, ptm in enumerate(TYPES)}
EPSILON = 1e-6

@dataclass
class Projection:
    columns: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    basis: np.ndarray

    @classmethod
    def fit(cls, values):
        if len(values) < 2:
            return None
        values = np.asarray(values, dtype=np.float64)
        center, scale = values.mean(axis=0), values.std(axis=0)
        tolerance = np.finfo(np.float32).eps * np.maximum(1, np.max(np.abs(values), axis=0))
        keep = scale > tolerance
        if not np.any(keep):
            return None
        values = (values[:, keep] - center[keep]) / scale[keep]
        _, singular, basis = np.linalg.svd(values, full_matrices=False)
        rank = np.count_nonzero(singular > singular[0] * max(values.shape) * np.finfo(np.float64).eps)
        width = min(COMPONENTS, rank, len(values) - 1)
        basis = basis[:width]
        # Fix the otherwise arbitrary sign of each singular vector.
        basis *= np.where(basis[np.arange(width), np.abs(basis).argmax(axis=1)] < 0, -1, 1)[:, None]
        return cls(keep, center[keep], scale[keep], basis)

    def transform(self, value):
        return self.basis @ ((value[self.columns] - self.center) / self.scale)


def triangle_index(i, j, dimension=DIM):
    return i * dimension - i * (i - 1) // 2 + j - i


def interaction(left, right, x, y, block=BLOCK, dimension=DIM):
    """Return active column indices and values for one homogeneous type group."""
    if left > right:
        left, right, x, y = right, left, y, x
    if left == right:
        i, j = np.triu_indices(block)
        values = (x[:, i] * y[:, j] + y[:, i] * x[:, j]) * np.where(i == j, 0.5, 1 / sqrt(2))
    else:
        i, j = np.indices((block, block)).reshape(2, -1)
        values = (x[:, i] * y[:, j]) / sqrt(2)
    return triangle_index(i + block * left, j + block * right, dimension), values


def activity_matrix(row_count, width, rows, columns, values):
    result = sparse.coo_matrix((np.concatenate(values).ravel(),
                              (np.concatenate(rows).ravel(), np.concatenate(columns).ravel())),
                               shape=(row_count, width)).tocsr()
    result.eliminate_zeros()
    return result

