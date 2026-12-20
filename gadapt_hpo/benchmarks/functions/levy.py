import numpy as np


def levy_func(x):
    """
    Levy function.

    w_i = 1 + (x_i - 1) / 4
    f(x) = sin^2(pi w_1) + sum_{i<n} (w_i - 1)^2 [1 + 10 sin^2(pi w_i + 1)] + (w_n - 1)^2 [1 + sin^2(2 pi w_n)]

    Multimodal and separable: every term depends on one variable only (the first and the last variable have their own terms).
    The global minimum is not at the centre of the search box.

    Domain: x_i in [-10, 10]
    Global minimum: f(x) = 0 at x_i = 1
    """
    x = np.asarray(x, dtype=float)
    w = 1.0 + (x - 1.0) / 4.0
    first = np.sin(np.pi * w[0]) ** 2
    middle = np.sum((w[:-1] - 1.0) ** 2 * (1.0 + 10.0 * np.sin(np.pi * w[:-1] + 1.0) ** 2))
    last = (w[-1] - 1.0) ** 2 * (1.0 + np.sin(2.0 * np.pi * w[-1]) ** 2)
    return float(first + middle + last)
