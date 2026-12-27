import numpy as np


def happy_cat_func(x):
    """
    Happy Cat function (Beyer and Finck 2012, alpha = 1/8, as in CEC 2014).

    f(x) = |sum_i x_i^2 - n|^(1/4) + (0.5 sum_i x_i^2 + sum_i x_i) / n + 0.5

    Multimodal and non-separable: the minimum lies in a narrow groove around the sphere ||x||^2 = n, which algorithms tend to reach and
    then follow slowly.

    Domain: x_i in [-2, 2]
    Global minimum: f(x) = 0 at x_i = -1
    """
    x = np.asarray(x, dtype=float)
    n, s2 = x.size, float(np.sum(x ** 2))
    return float(abs(s2 - n) ** 0.25 + (0.5 * s2 + float(np.sum(x))) / n + 0.5)
