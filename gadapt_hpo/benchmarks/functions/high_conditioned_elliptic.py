import numpy as np


def high_conditioned_elliptic_func(x):
    """
    High-conditioned elliptic function (as in the CEC benchmark suites).

    f(x) = sum_i (10^6)^((i-1)/(n-1)) * x_i^2

    Unimodal and separable (a weighted sum of squares), but ill-conditioned: the scale of the axes grows from 1 to 10^6, so the
    condition number is 10^6. Rotating it makes it non-separable.

    Domain: x_i in [-100, 100]
    Global minimum: f(x) = 0 at x_i = 0
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    weights = 10.0 ** (6.0 * np.arange(n) / (n - 1)) if n > 1 else np.ones(n)
    return float(np.sum(weights * x ** 2))
