import numpy as np


def expanded_schaffer_f6_func(x):
    """
    Expanded Schaffer F6 (as in the CEC benchmark suites).

    f(x) = sum_i g(x_i, x_{i+1}),  with x_{n+1} = x_1 (the sum is cyclic)
    g(a, b) = 0.5 + (sin^2(sqrt(a^2 + b^2)) - 0.5) / (1 + 0.001 (a^2 + b^2))^2

    Multimodal (rugged, ring-shaped local minima) and non-separable: neighbouring variables are coupled, and the function
    cannot be split into one-variable problems.

    Domain: x_i in [-100, 100]
    Global minimum: f(x) = 0 at x_i = 0
    """
    x = np.asarray(x, dtype=float)
    s = x ** 2 + np.roll(x, -1) ** 2
    return float(np.sum(0.5 + (np.sin(np.sqrt(s)) ** 2 - 0.5) / (1.0 + 0.001 * s) ** 2))
