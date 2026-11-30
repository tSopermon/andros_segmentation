"""Per-class loss weights computed from training pixel counts."""
import numpy as np


def compute_class_weights(train_counts, mode='inverse', clip=None):
    counts = np.maximum(train_counts.astype(np.float64), 1.0)
    if mode == 'median':
        w = np.median(counts) / counts
    elif mode == 'sqrt':
        w = 1.0 / np.sqrt(counts)
    elif mode == 'log':
        w = 1.0 / np.log1p(counts)
    else: # inverse
        w = 1.0 / counts
    w = w / w.mean()
    if clip is not None:
        w = np.clip(w, a_min=None, a_max=clip)
    return w
