import numpy as np


def schwefel_2_21_func(x):
    """
    Schwefel's problem 2.21.

    f(x) = max_i |x_i|

    Unimodal and non-separable: only the largest coordinate counts, so a change of any other variable does not change the cost.

    Domain: x_i in [-100, 100]
    Global minimum: f(x) = 0 at x_i = 0
    """
    return float(np.max(np.abs(np.asarray(x, dtype=float))))
