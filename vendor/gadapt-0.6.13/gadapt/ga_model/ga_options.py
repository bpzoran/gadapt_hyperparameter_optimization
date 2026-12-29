"""
Genetic algorithm options
"""

from typing import List, Optional

from gadapt.ga_model.decision_variable import DecisionVariable


class GAOptions:
    def __init__(self, ga) -> None:
        """
        Genetic algorithm options class
        Args:
            ga: Genetic algorithm class, containing data to initialize options
        """
        super().__init__()
        self._population_size = ga.population_size
        self._keep_elitism_percentage = ga.keep_elitism_percentage
        self._number_of_crossover_parents = ga.number_of_crossover_parents
        self._cost_function = ga.cost_function
        self._cost_diversity_coefficient_function = None
        self._immigration_number = ga.immigration_number
        self._crossover_probability = ga.crossover_probability
        self._crossover_min_probability = ga.crossover_min_probability
        self._crossover_max_probability = ga.crossover_max_probability
        self._crossover_blx_alpha = ga.crossover_blx_alpha
        self._parent_pool = ga.parent_pool
        self._adaptive_step_random_probability = ga.adaptive_step_random_probability
        self._adaptive_step_min_success_rate = ga.adaptive_step_min_success_rate
        self._adaptive_step_diversity_lookback = ga.adaptive_step_diversity_lookback
        self._learned_coordinates_probability = ga.learned_coordinates_probability
        self._directional_diversity_probability = ga.directional_diversity_probability
        self._population_mutation_rate_cost_decades = ga.population_mutation_rate_cost_decades
        self._population_mutation_rate_diversity_lookback = ga.population_mutation_rate_diversity_lookback
        self._set_number_of_mutation_candidate_solutions(ga)
        self._max_attempt_no = ga.max_attempt_no
        self._requested_cost = ga.requested_cost
        if ga.ensure_unique_individuals is None:
            # grid values are likely to repeat, continuous values practically never
            self._ensure_unique_individuals = len(ga._decision_variables) > 0 and all(
                g.is_discrete for g in ga._decision_variables
            )
        else:
            self._ensure_unique_individuals = ga.ensure_unique_individuals
        self._normal_distribution_mutation_min_std_dev = ga.normal_distribution_mutation_min_std_dev
        self._normal_distribution_mutation_max_std_dev = ga.normal_distribution_mutation_max_std_dev
        self._normal_distribution_mutation_min_std_dev_decay_generations = ga.normal_distribution_mutation_min_std_dev_decay_generations
        self._mutation_focus_generations = ga.mutation_focus_generations
        self._mutation_focus_exploration_probability = ga.mutation_focus_exploration_probability
        self._saturation_to_reset = ga.saturation_to_reset
        self._stagnation_generations_function = None
        self._recent_cost_diversity_coefficient_function = None
        self._logging = ga.logging
        self._decision_variables = ga._decision_variables
        self._set_number_of_mutation_decision_variables(ga)
        self._must_mutate_for_same_parents = ga.must_mutate_for_same_parents
        self._same_parents_tolerance = ga.same_parents_tolerance
        self._timeout = ga.timeout
        self._max_evaluations = ga.max_evaluations

    def _set_number_of_mutation_candidate_solutions(self, ga):
        if (
            (ga.number_of_mutation_candidate_solutions is not None)
            and isinstance(ga.number_of_mutation_candidate_solutions, int)
            and ga.number_of_mutation_candidate_solutions >= 0
        ):
            self._number_of_mutation_candidate_solutions = ga.number_of_mutation_candidate_solutions
        elif (
            (ga.percentage_of_mutation_candidate_solutions is not None)
            and isinstance(ga.percentage_of_mutation_candidate_solutions, float)
            and 0.0 <= ga.percentage_of_mutation_candidate_solutions <= 100
        ):
            nomc = round(
                (self.population_size / 2)
                * (ga.percentage_of_mutation_candidate_solutions / 100)
            )
            while (
                nomc
                >= round(self.population_size * (self.keep_elitism_percentage / 100))
                - self.immigration_number
            ):
                nomc -= 1
            if nomc < 0:
                raise Exception(
                    "Invalid percentage of mutation candidate solutions and immigration number"
                )
            self._number_of_mutation_candidate_solutions = nomc
        else:
            self._number_of_mutation_candidate_solutions = ga.number_of_mutation_candidate_solutions

    def _set_number_of_mutation_decision_variables(self, ga):
        if (
            (ga.number_of_mutation_decision_variables is not None)
            and isinstance(ga.number_of_mutation_decision_variables, int)
            and ga.number_of_mutation_decision_variables >= 0
        ):
            self._number_of_mutation_decision_variables = ga.number_of_mutation_decision_variables
        elif (
            (ga.percentage_of_mutation_decision_variables is not None)
            and isinstance(ga.percentage_of_mutation_decision_variables, float)
            and 0.0 <= ga.percentage_of_mutation_decision_variables <= 100
        ):
            self._number_of_mutation_decision_variables = round(
                float(len(self._decision_variables)) * (ga.percentage_of_mutation_decision_variables / 100)
            )
        else:
            self._number_of_mutation_decision_variables = ga.number_of_mutation_decision_variables

    @property
    def requested_cost(self) -> float:
        """
        Determines the requested value which causes the exit from the genetic algorithm
        """
        return self._requested_cost

    @requested_cost.setter
    def requested_cost(self, value: float):
        self._requested_cost = value

    @property
    def ensure_unique_individuals(self) -> bool:
        return self._ensure_unique_individuals

    @ensure_unique_individuals.setter
    def ensure_unique_individuals(self, value: bool):
        self._ensure_unique_individuals = value

    @property
    def normal_distribution_mutation_min_std_dev(self) -> float:
        return self._normal_distribution_mutation_min_std_dev

    @normal_distribution_mutation_min_std_dev.setter
    def normal_distribution_mutation_min_std_dev(self, value: float):
        self._normal_distribution_mutation_min_std_dev = value

    @property
    def normal_distribution_mutation_min_std_dev_decay_generations(self):
        return self._normal_distribution_mutation_min_std_dev_decay_generations

    @normal_distribution_mutation_min_std_dev_decay_generations.setter
    def normal_distribution_mutation_min_std_dev_decay_generations(self, value):
        self._normal_distribution_mutation_min_std_dev_decay_generations = value

    @property
    def mutation_focus_generations(self):
        return self._mutation_focus_generations

    @mutation_focus_generations.setter
    def mutation_focus_generations(self, value):
        self._mutation_focus_generations = value

    @property
    def mutation_focus_exploration_probability(self):
        return self._mutation_focus_exploration_probability

    @mutation_focus_exploration_probability.setter
    def mutation_focus_exploration_probability(self, value):
        self._mutation_focus_exploration_probability = value

    @property
    def saturation_to_reset(self):
        return self._saturation_to_reset

    @saturation_to_reset.setter
    def saturation_to_reset(self, value):
        self._saturation_to_reset = value

    @property
    def stagnation_generations_function(self):
        return self._stagnation_generations_function

    @stagnation_generations_function.setter
    def stagnation_generations_function(self, value):
        self._stagnation_generations_function = value

    def get_stagnation_generations_function(self):
        return self.stagnation_generations_function

    @property
    def recent_cost_diversity_coefficient_function(self):
        return self._recent_cost_diversity_coefficient_function

    @recent_cost_diversity_coefficient_function.setter
    def recent_cost_diversity_coefficient_function(self, value):
        self._recent_cost_diversity_coefficient_function = value

    def get_recent_cost_diversity_coefficient_function(self):
        return self.recent_cost_diversity_coefficient_function

    @property
    def normal_distribution_mutation_max_std_dev(self) -> float:
        return self._normal_distribution_mutation_max_std_dev

    @normal_distribution_mutation_max_std_dev.setter
    def normal_distribution_mutation_max_std_dev(self, value: float):
        self._normal_distribution_mutation_max_std_dev = value

    @property
    def max_attempt_no(self) -> int:
        """
        Determines the number of generations in which there is no\
            improvement in the average/minimal cost.
        """
        return self._max_attempt_no

    @max_attempt_no.setter
    def max_attempt_no(self, value: int):
        self._max_attempt_no = value

    @property
    def immigration_number(self) -> int:
        """
        Number of immigration candidate solutions
        """
        return self._immigration_number

    @immigration_number.setter
    def immigration_number(self, value: int):
        self._immigration_number = value

    @property
    def crossover_probability(self) -> float:
        return self._crossover_probability

    @crossover_probability.setter
    def crossover_probability(self, value: float):
        self._crossover_probability = value

    @property
    def crossover_min_probability(self) -> float:
        return self._crossover_min_probability

    @crossover_min_probability.setter
    def crossover_min_probability(self, value: float):
        self._crossover_min_probability = value

    @property
    def crossover_max_probability(self) -> float:
        return self._crossover_max_probability

    @crossover_max_probability.setter
    def crossover_max_probability(self, value: float):
        self._crossover_max_probability = value

    @property
    def adaptive_step_random_probability(self) -> float:
        return self._adaptive_step_random_probability

    @adaptive_step_random_probability.setter
    def adaptive_step_random_probability(self, value: float):
        self._adaptive_step_random_probability = value

    @property
    def adaptive_step_min_success_rate(self) -> Optional[float]:
        return self._adaptive_step_min_success_rate

    @adaptive_step_min_success_rate.setter
    def adaptive_step_min_success_rate(self, value: Optional[float]):
        self._adaptive_step_min_success_rate = value

    @property
    def adaptive_step_diversity_lookback(self) -> Optional[int]:
        return self._adaptive_step_diversity_lookback

    @adaptive_step_diversity_lookback.setter
    def adaptive_step_diversity_lookback(self, value: Optional[int]):
        self._adaptive_step_diversity_lookback = value

    @property
    def population_mutation_rate_cost_decades(self) -> Optional[float]:
        return self._population_mutation_rate_cost_decades

    @population_mutation_rate_cost_decades.setter
    def population_mutation_rate_cost_decades(self, value: Optional[float]):
        self._population_mutation_rate_cost_decades = value

    @property
    def population_mutation_rate_diversity_lookback(self) -> Optional[int]:
        return self._population_mutation_rate_diversity_lookback

    @population_mutation_rate_diversity_lookback.setter
    def population_mutation_rate_diversity_lookback(self, value: Optional[int]):
        self._population_mutation_rate_diversity_lookback = value

    @property
    def learned_coordinates_probability(self) -> float:
        return self._learned_coordinates_probability

    @learned_coordinates_probability.setter
    def learned_coordinates_probability(self, value: float):
        self._learned_coordinates_probability = value

    @property
    def directional_diversity_probability(self) -> float:
        return self._directional_diversity_probability

    @directional_diversity_probability.setter
    def directional_diversity_probability(self, value: float):
        self._directional_diversity_probability = value

    @property
    def parent_pool(self) -> str:
        return self._parent_pool

    @parent_pool.setter
    def parent_pool(self, value: str):
        self._parent_pool = value

    @property
    def crossover_blx_alpha(self) -> float:
        return self._crossover_blx_alpha

    @crossover_blx_alpha.setter
    def crossover_blx_alpha(self, value: float):
        self._crossover_blx_alpha = value

    @property
    def number_of_mutation_candidate_solutions(self) -> int:
        """
        The number of mutation candidate solutions in the population.
        """
        return self._number_of_mutation_candidate_solutions

    @number_of_mutation_candidate_solutions.setter
    def number_of_mutation_candidate_solutions(self, value: int):
        self._number_of_mutation_candidate_solutions = value

    @property
    def number_of_mutation_decision_variables(self) -> int:
        """
        The number of mutated decision variables in each candidate solution.
        """
        return self._number_of_mutation_decision_variables

    @number_of_mutation_decision_variables.setter
    def number_of_mutation_decision_variables(self, value: int):
        self._number_of_mutation_decision_variables = value

    @property
    def cost_function(self):
        """
        Custom function for the cost calculation (fitness)
        """
        return self._cost_function

    @property
    def cost_diversity_coefficient_function(self):
        return self._cost_diversity_coefficient_function

    @cost_diversity_coefficient_function.setter
    def cost_diversity_coefficient_function(self, value):
        self._cost_diversity_coefficient_function = value

    @cost_function.setter
    def cost_function(self, value):
        self._cost_function = value

    def get_cost_diversity_coefficient_function(self):
        return self.cost_diversity_coefficient_function

    @property
    def population_size(self) -> int:
        """
        Number of candidate solutions in the population.
        """
        return self._population_size

    @population_size.setter
    def population_size(self, value: int):
        self._population_size = value

    @property
    def keep_elitism_percentage(self) -> int:
        """
        Percentage number of candidate solutions to be kept in the population by the cost value
        """
        return self._keep_elitism_percentage

    @keep_elitism_percentage.setter
    def keep_elitism_percentage(self, value: int):
        self._keep_elitism_percentage = value

    @property
    def number_of_crossover_parents(self) -> int:
        """
        Number of parents to be included in the mating pool
        """
        if self._number_of_crossover_parents > 1:
            return self._number_of_crossover_parents
        return self.keep_number

    @number_of_crossover_parents.setter
    def number_of_crossover_parents(self, value: int):
        self._number_of_crossover_parents = value

    @property
    def decision_variables(self) -> List[DecisionVariable]:
        """
        Collection of decision variables
        """
        return self._decision_variables

    @property
    def _abandon_number(self) -> int:
        return self._get_abandon_number()

    def _get_abandon_number(self) -> int:
        return round(self.population_size * (1 - self.keep_elitism_percentage / 100))

    @property
    def keep_number(self) -> int:
        return self.population_size - self._abandon_number

    @property
    def logging(self) -> bool:
        """
        If True, the log file will be created in the\
            current working directory.
        """
        return self._logging

    @logging.setter
    def logging(self, value: bool):
        self._logging = value

    @property
    def must_mutate_for_same_parents(self) -> bool:
        """
        Indicates if completely the same parents must influence\
            mutation for their children.
        """
        return self._must_mutate_for_same_parents

    @must_mutate_for_same_parents.setter
    def must_mutate_for_same_parents(self, value: bool):
        self._must_mutate_for_same_parents = value

    @property
    def same_parents_tolerance(self) -> float:
        """
        The highest parent structural diversity of parents that count as the same.
        """
        return self._same_parents_tolerance

    @same_parents_tolerance.setter
    def same_parents_tolerance(self, value: float):
        self._same_parents_tolerance = value

    @property
    def timeout(self) -> int:
        """
        A number of seconds after which the genetic algorithm optimisation will\
            exit, regardless of whether exit_check criteria is reached.
        """
        return self._timeout

    @timeout.setter
    def timeout(self, value: int):
        self._timeout = value

    @property
    def max_evaluations(self) -> int:
        """
        The maximal number of cost function evaluations. A value <= 0 means no limit.
        """
        return self._max_evaluations

    @max_evaluations.setter
    def max_evaluations(self, value: int):
        self._max_evaluations = value
