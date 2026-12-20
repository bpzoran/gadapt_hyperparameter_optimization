"""
Shifted and/or rotated variants of the scalable benchmark functions, built as in the gadapt_experiments project:

    f_T(x) = f( R (x - o) + x_base* )

o is the new location of the optimum (inside the search box), R an orthogonal rotation (identity when not rotated) and x_base* the
optimum of the original function per variable, so that f_T(o) = f(x_base*) and the optimum value does not change.

The instances (o and R) are generated from deterministic seeds, so a study can be repeated. They use their own seed salt: they are
NOT the instances published with the gadapt_experiments project, which stay unseen by the optimization.
"""
from __future__ import annotations

import zlib
from typing import Callable, Sequence

import numpy as np

# the shift lies in the central 60% of the bounds of each variable
SHIFT_MARGIN = 0.2
SEED_SALT = "gadapt-hpo"


class TransformedFunction:
    """f_T(x) = f(R (x - o) + x_base*). A module-level class, so that it can be pickled."""

    def __init__(self, base_function: Callable, shift: np.ndarray, rotation: np.ndarray, x_base: float):
        self.base_function = base_function
        self.shift = np.asarray(shift, dtype=float)
        self.rotation = np.asarray(rotation, dtype=float)
        self.x_base = float(x_base)

    def __call__(self, x):
        return self.base_function(self.rotation @ (np.asarray(x, dtype=float) - self.shift) + self.x_base)


def instance_seed(function_key: str, number_of_variables: int, instance: int) -> int:
    """Deterministic seed of an instance (zlib.crc32, not hash(), which is randomised per process)."""
    return zlib.crc32(f"{SEED_SALT}-{function_key}-{number_of_variables}-{instance}".encode())


def random_rotation(rng: np.random.Generator, n: int) -> np.ndarray:
    """A random orthogonal matrix with determinant +1."""
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def make_transformed_function(function: Callable, function_key: str, function_transform: str, bounds: Sequence[tuple[float, float]],
                              x_base: float, instance: int = 0) -> TransformedFunction:
    """The variant `function_transform` ("shifted", "rotated" or "shifted_rotated") of `function` for the given bounds and instance."""
    n = len(bounds)
    lows = np.array([b[0] for b in bounds], dtype=float)
    highs = np.array([b[1] for b in bounds], dtype=float)
    rng = np.random.default_rng(instance_seed(function_key, n, instance))
    u = rng.random(n)
    random_shift = lows + (SHIFT_MARGIN + (1.0 - 2.0 * SHIFT_MARGIN) * u) * (highs - lows)
    rotation = random_rotation(rng, n)
    if function_transform == "shifted":
        shift, rotation = random_shift, np.eye(n)
    elif function_transform == "rotated":
        shift = np.full(n, x_base)  # the landscape is rotated around the original optimum
        if np.any(shift < lows) or np.any(shift > highs):
            raise ValueError(f"The optimum {x_base} of {function_key} is outside the bounds, so it cannot be rotated around")
    elif function_transform == "shifted_rotated":
        shift = random_shift
    else:
        raise ValueError(f"unknown function transform {function_transform}")
    return TransformedFunction(function, shift, rotation, x_base)
