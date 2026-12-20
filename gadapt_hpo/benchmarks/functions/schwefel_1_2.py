import numpy as np


def schwefel_1_2_func(x):
    """
    Schwefel's problem 1.2 (rotated hyper-ellipsoid).

    f(x) = sum_i ( sum_{j<=i} x_j )^2

    Unimodal and strongly non-separable: every variable interacts with all the variables before it, and the problem is
    ill-conditioned (the condition number grows roughly with n^2).

    Domain: x_i in [-100, 100]
    Global minimum: f(x) = 0 at x_i = 0
    """
    x = np.asarray(x, dtype=float)
    return float(np.sum(np.cumsum(x) ** 2))
