import numpy as np


def zakharov_func(x):
    """
    Zakharov function.

    f(x) = sum_i x_i^2 + (sum_i 0.5 i x_i)^2 + (sum_i 0.5 i x_i)^4,  i = 1..n

    Unimodal and non-separable: the second and third terms couple all the variables, with weights that grow with i.

    Domain: x_i in [-5, 10]
    Global minimum: f(x) = 0 at x_i = 0
    """
    x = np.asarray(x, dtype=float)
    s = float(np.sum(0.5 * np.arange(1, x.size + 1) * x))
    return float(np.sum(x ** 2) + s ** 2 + s ** 4)
