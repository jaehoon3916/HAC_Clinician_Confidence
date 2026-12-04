import numpy as np


def holm(p_values):
    p = np.asarray(p_values, dtype=float)
    flat = p.ravel()
    adjusted = np.empty_like(flat)
    running = 0.0
    for rank, index in enumerate(np.argsort(flat, kind="stable")):
        running = max(running, min(1.0, (len(flat) - rank) * flat[index]))
        adjusted[index] = running
    return adjusted.reshape(p.shape)


def p_collab(valid_acceptance, valid_argumentation):
    return np.sqrt(valid_acceptance * valid_argumentation)
