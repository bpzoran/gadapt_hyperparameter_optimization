"""
The BBOB functions of the COCO platform (package coco-experiment, module cocoex) as benchmark problems, with the keys "bbob_f1" ...
"bbob_f24". They are used only when a study names them (--functions bbob_f6 ...); they are not among the default functions.

The functions are evaluated as cocoex gives them: the cost is the raw BBOB value, whose optimum f_opt differs per instance (the optimum is
NOT subtracted, because an algorithm may react to the scale of the costs, e.g. to their diversity). The gap is taken with the optimum of
the instance of the run (Problem.optimum_of). Every instance has its own shift and rotations, so `function_transform` does not apply.

The instances of a study start at FIRST_INSTANCE: run r uses the BBOB instance 101 + r % instances. The instances 1-15, which BBOB
experiments report (bbob_experiment.py of gadapt_experiments), stay unseen by the optimization.
"""
from __future__ import annotations

FIRST_INSTANCE = 101
DIMENSIONS = (2, 3, 5, 10, 20, 40)
BOUNDS = (-5.0, 5.0)

NAMES = {1: "Sphere", 2: "Ellipsoidal", 3: "Rastrigin", 4: "Bueche-Rastrigin", 5: "Linear Slope", 6: "Attractive Sector",
         7: "Step Ellipsoidal", 8: "Rosenbrock", 9: "Rosenbrock rotated", 10: "Ellipsoidal rotated", 11: "Discus", 12: "Bent Cigar",
         13: "Sharp Ridge", 14: "Different Powers", 15: "Rastrigin rotated", 16: "Weierstrass", 17: "Schaffers F7",
         18: "Schaffers F7 ill-conditioned", 19: "Composite Griewank-Rosenbrock", 20: "Schwefel", 21: "Gallagher 101 peaks",
         22: "Gallagher 21 peaks", 23: "Katsuura", 24: "Lunacek bi-Rastrigin"}
# The functions with a rotation: every pair of variables interacts. f1-f5 are separable; f8 Rosenbrock and f20 Schwefel are not
# separable but not rotated either (only neighbouring variables interact). Checked numerically in tests/test_project.py.
ROTATED = (6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24)


class BbobFunction:
    """One BBOB problem (function, number of variables, BBOB instance number) as a cost function. Not copied: a COCO problem cannot be,
    and GAdapt deep-copies its options."""

    def __init__(self, function: int, number_of_variables: int, bbob_instance: int):
        import cocoex  # imported here: only the studies on BBOB need the package

        if number_of_variables not in DIMENSIONS:
            raise ValueError(f"the BBOB functions have {', '.join(map(str, DIMENSIONS))} variables, not {number_of_variables}")
        self._suite = cocoex.Suite("bbob", f"instances: {bbob_instance}",  # kept: it owns the problem
                                   f"dimensions: {number_of_variables} function_indices: {function}")
        self._problem = self._suite.get_problem(0)
        if self._problem.id_triple != (function, number_of_variables, bbob_instance):
            raise RuntimeError(f"cocoex returned {self._problem.id}")
        # cocoex has no public accessor of the optimum; it is used only to report gaps, no algorithm sees it
        self.optimum = float(self._problem._best_value)

    def __call__(self, x) -> float:
        import numpy as np

        return float(self._problem(np.asarray(x, dtype=float)))

    def __deepcopy__(self, memo):
        return self


def make_bbob_function(function: int, number_of_variables: int, instance: int) -> BbobFunction:
    """The cost function of the 0-based instance number of a study."""
    return BbobFunction(function, number_of_variables, FIRST_INSTANCE + instance)
