"""Settings of an optimization: the benchmark problems, the budget and the way a configuration is scored."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

BUDGET_MODES = ("evaluations_per_variable", "fixed_evaluations")
FUNCTION_TRANSFORMS = ("none", "shifted", "rotated", "shifted_rotated")
SCORINGS = ("gap", "target", "area")
STRATEGY_NAMES = ("gadapt", "cmaes", "scipy_de", "pygad_random", "pygad_adaptive")

MAX_DIMENSION = 50


@dataclass(frozen=True)
class Settings:
    """
    Everything that defines the objective function of the optimization. Two studies are comparable (and a study can be resumed)
    only if their settings are equal, so the settings are saved with the study.
    """
    # termination of every GAdapt run: B = evaluations_per_variable x number of variables, or B = max_evaluations
    budget_mode: str = "evaluations_per_variable"
    evaluations_per_variable: int = 800
    max_evaluations: int = 20000
    # numbers of variables of the scalable functions (Sphere, Rosenbrock, Rastrigin, Ackley, Griewank, Styblinski-Tang), at most 50;
    # the other functions have a fixed number of variables
    dimensions: tuple[int, ...] = (10, 30, 50)
    # None: all the benchmark functions, otherwise their keys
    functions: tuple[str, ...] | None = None
    # transformation of the scalable functions that have a known optimum. "shifted" (the default) keeps the optimum away from the
    # centre of the search box, where GAdapt's blending crossover would otherwise favour it
    function_transform: str = "shifted"
    # GAdapt runs per problem (function, number of variables) for every configuration; run r uses the shift number r % instances
    runs_per_problem: int = 3
    instances: int = 3
    # a configuration is scored on new seeds in every trial ("per_trial"), or always on the same ones ("fixed")
    seeds: str = "per_trial"
    seed: int = 0
    # the strategy whose hyperparameters are optimized: GAdapt with diversity mutation, CMA-ES (population size and sigma), SciPy DE, or
    # PyGAD with random or with adaptive mutation
    strategy: str = "gadapt"
    # "gap" (default): a run scores log10 of its final gap, floored at 1e-8, so every run that reaches 1e-8 scores the same. "target":
    # fixed-target scoring as in BBOB/CEC; a run that reaches the gap 1e-8 after t of its B evaluations scores log10(1e-8 x t / B), so
    # reaching the target faster scores lower (solved in 10 % of the budget: -9), and a run that does not reach it scores its final gap.
    # "area": as "target", but a run that reaches 1e-8 scores log10(1e-8 x A), A the area under its convergence curve (the log10 of the
    # best gap so far, clipped to [1e-8, 1e2], over the fraction of the budget, scaled to [0, 1]): the mean fraction of the budget the run
    # needed to reach the targets from 1e2 down to 1e-8. A run that drops straight from above 1e2 to 1e-8 at t scores as with "target".
    scoring: str = "gap"

    def __post_init__(self):
        if self.budget_mode not in BUDGET_MODES:
            raise ValueError(f"budget_mode must be one of {', '.join(BUDGET_MODES)}")
        if self.function_transform not in FUNCTION_TRANSFORMS:
            raise ValueError(f"function_transform must be one of {', '.join(FUNCTION_TRANSFORMS)}")
        if self.strategy not in STRATEGY_NAMES:
            raise ValueError(f"strategy must be one of {', '.join(STRATEGY_NAMES)}")
        if self.scoring not in SCORINGS:
            raise ValueError(f"scoring must be one of {', '.join(SCORINGS)}")
        if self.seeds not in ("per_trial", "fixed"):
            raise ValueError("seeds must be per_trial or fixed")
        if self.evaluations_per_variable < 1 or self.max_evaluations < 1:
            raise ValueError("the evaluation budget must be positive")
        if self.runs_per_problem < 1 or self.instances < 1:
            raise ValueError("runs_per_problem and instances must be positive")
        if not self.dimensions or any(d < 2 or d > MAX_DIMENSION for d in self.dimensions):
            raise ValueError(f"dimensions must be between 2 and {MAX_DIMENSION}")

    def budget(self, number_of_variables: int) -> int:
        """The budget B of cost-function evaluations of a run on a problem with the given number of variables."""
        if self.budget_mode == "evaluations_per_variable":
            return self.evaluations_per_variable * number_of_variables
        return self.max_evaluations

    def to_dict(self) -> dict:
        data = asdict(self)
        data["dimensions"] = list(self.dimensions)
        data["functions"] = list(self.functions) if self.functions is not None else None
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "Settings":
        data = dict(data)
        data["dimensions"] = tuple(data["dimensions"])
        if data.get("functions") is not None:
            data["functions"] = tuple(data["functions"])
        return cls(**data)
