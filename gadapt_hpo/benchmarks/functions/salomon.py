import numpy as np


def salomon_func(x):
    """
    Salomon function.

    f(x) = 1 - cos(2 pi ||x||) + 0.1 ||x||

    Multimodal and non-separable: its local minima are concentric spheres around the optimum, so no change of a single variable
    leaves a ring.

    Domain: x_i in [-100, 100]
    Global minimum: f(x) = 0 at x_i = 0
    """
    r = float(np.linalg.norm(np.asarray(x, dtype=float)))
    return float(1.0 - np.cos(2.0 * np.pi * r) + 0.1 * r)
