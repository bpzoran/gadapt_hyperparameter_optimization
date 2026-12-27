import numpy as np


def brown_func(x):
    """
    Brown function.

    f(x) = sum_{i<n} (x_i^2)^(x_{i+1}^2 + 1) + (x_{i+1}^2)^(x_i^2 + 1)

    Unimodal and non-separable: each pair of neighbouring variables sets the other one's exponent.

    Domain: x_i in [-1, 4]
    Global minimum: f(x) = 0 at x_i = 0
    """
    x2 = np.asarray(x, dtype=float) ** 2
    return float(np.sum(x2[:-1] ** (x2[1:] + 1) + x2[1:] ** (x2[:-1] + 1)))
