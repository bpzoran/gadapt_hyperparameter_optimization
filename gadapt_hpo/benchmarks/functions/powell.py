import numpy as np


def powell_func(x):
    """
    Powell singular function (the number of variables is a multiple of 4).

    f(x) = sum_k (x_{4k-3} + 10 x_{4k-2})^2 + 5 (x_{4k-1} - x_{4k})^2 + (x_{4k-2} - 2 x_{4k-1})^4 + 10 (x_{4k-3} - x_{4k})^4

    Unimodal, non-separable within each block of four variables, and singular at the optimum (its Hessian is singular there), so
    the progress near the optimum is slow.

    Domain: x_i in [-4, 5]
    Global minimum: f(x) = 0 at x_i = 0
    """
    x = np.asarray(x, dtype=float)
    if x.size % 4:
        raise ValueError("The number of variables of the Powell function must be a multiple of 4.")
    a, b, c, d = x[0::4], x[1::4], x[2::4], x[3::4]
    return float(np.sum((a + 10 * b) ** 2 + 5 * (c - d) ** 2 + (b - 2 * c) ** 4 + 10 * (a - d) ** 4))
