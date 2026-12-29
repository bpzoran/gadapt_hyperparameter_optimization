"""
The main genetic algorithm module
"""

import inspect
import sys
import warnings
from typing import List, Optional, Callable

import gadapt.ga_model.definitions as definitions
import gadapt.utils.ga_utils as ga_utils
from gadapt.adapters.validation.common_options_validator import CommonOptionsValidator
from gadapt.execution.ga_executor import GAExecutor
from gadapt.factory.ga_base_factory import BaseGAFactory
from gadapt.factory.ga_factory import GAFactory
from gadapt.ga_model.decision_variable import DecisionVariable
from gadapt.ga_model.ga_options import GAOptions
from gadapt.ga_model.ga_results import GAResults
import copy

# Parameter names used before allele/gene/chromosome/cross diversity were renamed to
# variable value/decision variable/candidate solution/variable columnar diversity.
# They are still accepted by the GA constructor and as GA properties, but emit a
# DeprecationWarning.
DEPRECATED_PARAMETER_NAMES = {
    "number_of_mutation_chromosomes": "number_of_mutation_candidate_solutions",
    "percentage_of_mutation_chromosomes": "percentage_of_mutation_candidate_solutions",
    "parent_diversity_mutation_chromosome_sampling": "parent_diversity_mutation_candidate_solution_sampling",
    "chromosome_mutation": "candidate_solution_mutation",
    "gene_mutation": "decision_variable_mutation",
    "number_of_mutation_genes": "number_of_mutation_decision_variables",
    "percentage_of_mutation_genes": "percentage_of_mutation_decision_variables",
    "cross_diversity_mutation_gene_sampling": "variable_columnar_diversity_mutation_decision_variable_sampling",
    "cross_diversity_mutation_decision_variable_sampling": "variable_columnar_diversity_mutation_decision_variable_sampling",
}

# Option values (the comma-separated tokens of the mutation and crossover parameters)
# that were renamed. They are still accepted, but replaced by the new value with a DeprecationWarning.
DEPRECATED_OPTION_VALUES = {
    "cross_diversity": definitions.VARIABLE_COLUMNAR_DIVERSITY,
}


# Defaults of the parameters which say how many to mutate (rate) and which ones (selection)
DEFAULT_POPULATION_MUTATION_RATE = definitions.PARAM_SEPARATOR.join(
    [definitions.COST_DIVERSITY, definitions.VARIABLE_COLUMNAR_DIVERSITY]
)
DEFAULT_POPULATION_MUTATION_SELECTION = definitions.PARENT_DIVERSITY
DEFAULT_CANDIDATE_SOLUTION_MUTATION_RATE = definitions.PARAM_SEPARATOR.join(
    [definitions.VARIABLE_COLUMNAR_DIVERSITY, definitions.RANDOM]
)
DEFAULT_CANDIDATE_SOLUTION_MUTATION_SELECTION = definitions.PARAM_SEPARATOR.join(
    [definitions.VARIABLE_COLUMNAR_DIVERSITY, definitions.RANDOM]
)
DEFAULT_CROSSOVER_PROBABILITY_METHOD = definitions.FIXED


def _resolve_option(value, deprecated_value, allowed_tokens, deprecated_fallback: str, default: str):
    """
    The effective value of a rate or selection parameter: the value of the parameter itself if it is set,
    otherwise the tokens of the deprecated combined parameter which belong to it (or deprecated_fallback
    if there are none), otherwise the default.
    """
    if value is not None:
        return value
    if deprecated_value is None:
        return default
    if not isinstance(deprecated_value, str):
        return deprecated_value  # rejected by the validation
    tokens = [token.strip() for token in deprecated_value.split(definitions.PARAM_SEPARATOR)]
    return definitions.PARAM_SEPARATOR.join(t for t in tokens if t in allowed_tokens) or deprecated_fallback


def _warn_deprecated(message: str) -> None:
    # Point the warning at the first frame outside this module (the user's code),
    # whether it was reached through the constructor, a setter or an alias property.
    level, frame = 2, sys._getframe(1)
    while frame is not None and frame.f_globals.get("__name__") == __name__:
        frame, level = frame.f_back, level + 1
    warnings.warn(message, DeprecationWarning, stacklevel=level)


def _warn_deprecated_name(old_name: str) -> None:
    _warn_deprecated(f"'{old_name}' is deprecated, use '{DEPRECATED_PARAMETER_NAMES[old_name]}' instead")


def _migrate_deprecated_values(value, parameter_name: str):
    """
    Replaces deprecated tokens in a comma-separated option string with their current names.
    """
    if not isinstance(value, str):
        return value
    tokens = value.split(definitions.PARAM_SEPARATOR)
    for i, token in enumerate(tokens):
        new_token = DEPRECATED_OPTION_VALUES.get(token)
        if new_token is not None:
            _warn_deprecated(
                f"The value '{token}' of '{parameter_name}' is deprecated, use '{new_token}' instead"
            )
            tokens[i] = new_token
    return definitions.PARAM_SEPARATOR.join(tokens)


def _prepare_optional_option(value, parameter_name: str):
    """
    Prepares the value of an option which may be left unset (None).
    """
    if value is None:
        return None
    if isinstance(value, str):
        value = ga_utils.prepare_string(value)
    return _migrate_deprecated_values(value, parameter_name)


class GA:
    """
    The main genetic algorithm class
    """

    def __init__(
        self,
        cost_function=None,
        population_size=32,
        keep_elitism_percentage=50,
        number_of_crossover_parents=-1,
        exit_check=definitions.AVG_COST,
        exit_function: Callable = None,
        requested_cost=sys.float_info.max,
        number_of_generations=-1,
        max_attempt_no=2,
        parent_selection=definitions.ROULETTE_WHEEL,
        crossover=definitions.BLENDING,
        population_mutation: Optional[str] = None,
        number_of_mutation_candidate_solutions=-1,
        percentage_of_mutation_candidate_solutions=50.0,
        parent_diversity_mutation_candidate_solution_sampling=definitions.ROULETTE_WHEEL,
        must_mutate_for_same_parents=True,
        candidate_solution_mutation: Optional[str] = None,
        decision_variable_mutation=f"{definitions.VARIABLE_COLUMNAR_DIVERSITY}{definitions.PARAM_SEPARATOR}{definitions.RANDOM}",
        number_of_mutation_decision_variables=-1,
        percentage_of_mutation_decision_variables=20.0,
        variable_columnar_diversity_mutation_decision_variable_sampling=definitions.ROULETTE_WHEEL,
        crossover_probability=0.5,
        crossover_min_probability=0.5,
        crossover_max_probability=1.0,
        crossover_blx_alpha=0.5,
        immigration_number=0,
        ensure_unique_individuals: Optional[bool] = None,
        normal_distribution_mutation_max_std_dev: float = 0.6,
        normal_distribution_mutation_min_std_dev: float = 0.001,
        logging=False,
        timeout=600,
        factory: Optional[BaseGAFactory] = None,
        normal_distribution_mutation_min_std_dev_decay_generations: Optional[float] = None,
        mutation_focus_generations: Optional[float] = None,
        mutation_focus_exploration_probability: float = 0.1,
        max_evaluations=-1,
        saturation_to_reset: Optional[int] = None,
        population_mutation_rate: Optional[str] = None,
        population_mutation_selection: Optional[str] = None,
        candidate_solution_mutation_rate: Optional[str] = None,
        candidate_solution_mutation_selection: Optional[str] = None,
        crossover_probability_method: Optional[str] = None,
        parent_pool: str = definitions.SURVIVORS,
        adaptive_step_random_probability: float = 0.25,
        adaptive_step_min_success_rate: Optional[float] = None,
        adaptive_step_diversity_lookback: Optional[int] = None,
        learned_coordinates_probability: float = 0.0,
        population_mutation_rate_cost_decades: Optional[float] = None,
        population_mutation_rate_diversity_lookback: Optional[int] = None,
        same_parents_tolerance: float = 5e-9,
        directional_diversity_probability: float = 0.0,
        **deprecated_kwargs,
    ) -> None:
        """
        The constructor of the GA class accepts all parameters required to
        create an instance of the GA class. It validates such parameters.

        Args:
            cost_function: Custom function for the cost calculation (fitness).
            The optimisation
            goal is minimising the output of the cost function.
                cost_function must be the function with one argument - a dictionary of
                values, where the key is an index (the ordinal of adding parameters)
                and the key is the parameter's value to be optimised.

                When adding parameters, there should be as
                many parameters as the function uses. The
                cost_function is the only mandatory parameter.

            population_size: Number of candidate solutions in the population.

            exit_check: A criteria for the exit for the genetic algorithm

            exit_function: A function that forces GA exit if returns True

            requested_cost: This parameter only takes place when exit_check
            has value “requested”. It determines the requested value
            which causes the exit from the genetic algorithm

            number_of_generations: This parameter only takes place when exit_check
            has value “generations”. It determines the number of generations
            after which the genetic algorithm exits

            max_attempt_no: This parameter only takes place when exit_check
            has value “avg_cost” or “min_cost”. It determines the number of
            generations in which there is no improvement in the average/minimal cost.

            parent_selection: The sampling algorithm in parent selection.

            population_mutation: Deprecated, use population_mutation_rate and
            population_mutation_selection.

            population_mutation_rate: How the number of mutated candidate solutions is
            determined: "cost_diversity", "variable_columnar_diversity", "random" and/or
            "strict" (default "cost_diversity,variable_columnar_diversity").

            population_mutation_selection: How the candidate solutions to be mutated are
            selected: "parent_diversity" (default), "same_parents" and/or "random".

            number_of_mutation_candidate_solutions: The number of
            mutation candidate solutions in the population.

                In case it's value is equal to or higher than 0,
                it overrides percentage_of_mutation_candidate_solutions.

                This value is the upper bound - the actual
                number of mutated candidate solutions
                can vary from 1 to number_of_mutation_candidate_solutions.

                It must not be higher than the number of kept candidate solutions minus
                immigration_number, except with population_mutation_rate_diversity_lookback.

            percentage_of_mutation_candidate_solutions: The percentage of mutated candidate solutions
            in the population.
                This value is applied to half of the population_size value and rounded
                to an integer value, giving the number of mutation candidate solutions.

                For example, if population_size has a value of 32, a
                percentage_of_mutation_candidate_solutions of 10 gives 2 mutation
                candidate solutions, and 50 gives 8.

                The result is also kept lower than the number of kept candidate
                solutions (see keep_elitism_percentage) minus immigration_number,
                so with the default keep_elitism_percentage of 50 and no immigration,
                100 gives 15, not 16.

                The calculated value is an upper bound - how the actual number is
                determined is set by population_mutation_rate (see also
                must_mutate_for_same_parents, which can exceed it).

                percentage_of_mutation_candidate_solutions only applies if
                number_of_mutation_candidate_solutions does not have a valid
                integer value equal to or higher than 0.

            parent_diversity_mutation_candidate_solution_sampling: The
            sampling algorithm for mutating candidate solutions when population_mutation_selection
            contains value “parent_diversity”.
                It only applies when population_mutation_selection has value
                “parent_diversity”. It determines the way how candidate solutions are to
                be selected based on the diversity of their parents.

            must_mutate_for_same_parents: Indicates if completely the same
            parents must influence mutation for their children.
                In other words, each child will be mutated if it has
                parents with a diversity value of 0, or nearly 0 (at most
                same_parents_tolerance). It applies when population_mutation_selection
                contains "parent_diversity" or "same_parents".

                If must_mutate_for_same_parents has the value True, the
                number of mutated candidate solutions can outreach value
                determined by number_of_mutation_candidate_solutions or
                percentage_of_mutation_candidate_solutions

            same_parents_tolerance: The highest difference of parents that count as the same
            (default 5e-9): the mean difference of their values, relative to the range of each
            decision variable. A number from 0 (only identical parents) to 1. It applies to the
            "same_parents" selection and to must_mutate_for_same_parents.

            candidate_solution_mutation: Deprecated, use candidate_solution_mutation_rate and
            candidate_solution_mutation_selection.

            candidate_solution_mutation_rate: How the number of mutated decision variables in a
            candidate solution is determined: "random", "variable_columnar_diversity", "strict"
            and/or "adaptive_step" (default "variable_columnar_diversity,random").

            candidate_solution_mutation_selection: How the decision variables to be mutated are
            selected: "variable_columnar_diversity", "random" and/or "adaptive_step" (default
            "variable_columnar_diversity,random").

            crossover: The crossover algorithm: "blending" (default), "blx", "uniform" or "arithmetic".

            crossover_probability_method: How the crossover probability is determined: "fixed"
            (default), "cost_diversity" and/or "variable_columnar_diversity".

            parent_pool: The candidate solutions the parents are selected from: "survivors"
            (default), the candidate solutions that were kept (see keep_elitism_percentage), or
            "evaluated", all candidate solutions of the generation, including the offspring that were
            not kept.

            adaptive_step_random_probability: The probability that the "adaptive_step" decision
            variable mutation draws a value anywhere in the range instead of taking a step
            (default 0.25).

            adaptive_step_min_success_rate: Opt-in (default None = off). The target success rate of
            the "adaptive_step" mutation when the costs of the population have converged; it rises
            linearly with the relative cost diversity to 0.2 (the fixed target when off). A number
            greater than 0 and at most 0.2.

            adaptive_step_diversity_lookback: Opt-in (default None = off). With
            adaptive_step_min_success_rate set, the cost diversity that sets the target is relative
            to the one this many generations ago instead of the first population. An integer of 1
            or more.

            population_mutation_rate_cost_decades: Opt-in (default None = off). With "cost_diversity"
            in population_mutation_rate, the number of mutated candidate solutions rises with the
            decades (powers of 10) by which the cost diversity has fallen since the first population,
            and reaches its upper bound after this many. A number greater than 0.

            population_mutation_rate_diversity_lookback: Opt-in (default None = off). The cost and the
            columnar diversity that set the number of mutated candidate solutions are relative to the
            ones this many generations ago instead of the first population. An integer of 1 or more.
            number_of_mutation_candidate_solutions may then be higher than the number of offspring.
            It cannot be used together with population_mutation_rate_cost_decades.

            directional_diversity_probability: Opt-in (default 0 = off, at most 1). The probability
            that a candidate solution chosen for mutation gets its values from the directional
            diversity of the population, instead of the usual crossover result and mutation of
            decision variables: the weighted centre of the better half of the kept candidate
            solutions, plus a random combination of the deviations of all kept ones from their mean,
            multiplied by a learned scale. So the offspring are spread like the population, in
            every direction and not only along the single decision variables. Meant
            for cost functions whose decision variables depend on each other, and for populations
            clearly larger than the number of decision variables. If learned_coordinates_probability
            is set, too, it applies to the remaining candidate solutions.

            learned_coordinates_probability: Opt-in (default 0 = off, at most 1). The probability
            that a candidate solution chosen for mutation gets its values from the
            learned-coordinate operator, instead of the usual crossover result and mutation of
            decision variables. The operator learns the covariance of the successful steps and does
            the crossover and the mutation along its principal axes, so it can change several
            decision variables together. Meant for cost functions whose decision variables depend
            on each other. Based on CMA-ES (Hansen & Ostermeier 2001) and the success-based update
            of the (1+1)-CMA-ES, Adaptive Encoding (Hansen 2008) and eigenvector-based crossover
            (Guo & Yang 2015). It needs at least 2 decision variables, all of them continuous.

            decision_variable_mutation: The type of assigning values to decision variables in the mutation

            number_of_mutation_decision_variables: The number of mutated decision variables in each candidate solution.
                In case it's value is equal to or higher than 0, it overrides
                percentage_of_mutation_decision_variables.

                This value is the upper bound - the number of mutated decision variables
                can vary from 1 to number_of_mutation_decision_variables.

            percentage_of_mutation_decision_variables: The percentage of
            mutated decision variables in each candidate solution.
                It applies to the candidate solution size
                (number of decision variables in each candidate solution), and
                the calculated value rounds to an integer value.

                The calculated value is the upper bound - the actual number of
                mutated decision variables can vary from 1 to the calculated value.

                percentage_of_mutation_decision_variables only applies if
                number_of_mutation_decision_variables does not have a valid
                integer value equal to or higher than 0.

            variable_columnar_diversity_mutation_decision_variable_sampling: The sampling algorithm for
            mutating candidate solutions when candidate_solution_mutation_selection has value
            “variable_columnar_diversity”.
                It only applies when candidate_solution_mutation_selection has value
                “variable_columnar_diversity” . It determines the way how decision variables
                are to be selected based on the variable-columnar-diversity.
            ensure_unique_individuals: If this parameter has a True value, the genetic algorithm will ensure that all individuals in the population are unique. This means that no two individuals will have the same set of decision variables, promoting diversity within the population and potentially leading to better optimization results.
                If it is None (default), uniqueness is ensured when all variables have a step (values are taken from a grid, so duplicates are likely), and it is not ensured when any variable is continuous (no step), since identical individuals are then practically impossible.
            immigration_number: Refers to the “Random Immigrants”
            concepts. This strategy introduces a certain number of
            individuals into the population during the evolution process.
                These new individuals are generated randomly
                and injected into the population.

            logging: If this parameter has a True value, the log file
            will be created in the current working directory.
            The log file contains the flow of genetic algorithm execution,
            along with values of candidate solutions, decision variables and cost
            functions in each generation

            timeout: A number of seconds after which the genetic algorithm
            optimisation will exit, regardless of whether
            exit_check criteria is reached. It defaults to 600 seconds and
            it also stops runs limited by max_evaluations, so long runs need
            a larger timeout.

            max_evaluations: The maximal number of cost function evaluations.
            A value <= 0 (default -1) means no limit. The budget is exact: the
            cost function is never called more times than this, and the GA exits
            when the budget is used up or when the exit_check criterion is met,
            whichever comes first. exit_check "evaluations" exits only when the
            budget is used up. It must not be lower than population_size, because
            the initial population alone would exceed it. When it is set, the
            two probe calls of the cost function made before the optimisation
            (at the lower and upper bounds) are skipped, since they would not be
            counted in the budget.

            factory: Factory for creating object

            normal_distribution_mutation_min_std_dev: The lower bound of the standard
                deviation (relative to the range of the decision variable) of the normal
                distribution mutation. A lower bound is what limits the fine adjustments at the
                end of the optimization. For continuous variables, 1e-4 is often better than the
                default. For discrete variables (with a step), it should not be below one step
                divided by the range of the variable.

            normal_distribution_mutation_max_std_dev: The upper bound of the standard
                deviation (relative to the range of the decision variable) of the normal
                distribution mutation.

            normal_distribution_mutation_min_std_dev_decay_generations: None (default)
                or a number of generations. If it is None, the lower bound of the standard
                deviation is constant. Otherwise, the lower bound is divided by 10 for every
                such number of consecutive generations in which the minimal cost does not improve
                (down to 1e-9), and it is restored when the minimal cost improves. Fine
                adjustments are then tried exactly when the progress stalls. For discrete
                variables, the lower bound never goes below one step. A good starting point is
                2.5, together with normal_distribution_mutation_min_std_dev of 1e-4.

            mutation_focus_generations: None (default) or a number of generations. If it is None,
                the mutation does not depend on the stagnation of the minimal cost. Otherwise, for
                every such number of consecutive generations in which the minimal cost does not improve,
                the number of mutated decision variables in a candidate solution is halved (at least one
                is mutated), and the random decision variable mutator (a new value anywhere in the range)
                is chosen half as often. It is restored when the minimal cost improves. A converged
                population is then refined by a few small changes, instead of many large ones.

            mutation_focus_exploration_probability: The probability (0 to 1, default 0.1) that a
                candidate solution is mutated without the focus (mutation_focus_generations), so the
                randomness is kept. Used only if mutation_focus_generations is set.

            crossover_blx_alpha: The extension of the interval of the parental values in the
                "blx" crossover, as a fraction of the distance between them (0 or more, default
                0.5). With 0 the offspring values lie between the parental values. Used only
                if crossover is "blx".

            saturation_to_reset: None (default) or a number of generations. If it is None, the
                bounds of the decision variables never change. Otherwise, when the minimal cost does
                not improve in such a number of consecutive generations, the minimal and the maximal
                value of every continuous decision variable become the minimal and the maximal value
                of that variable in the kept (surviving) part of the population, widened by twice
                that span on each side (within the original bounds), so the search continues around
                the survivors. The columnar diversity and the cost diversity (and so the standard
                deviation of the normal distribution mutations) are measured again, relative to the
                narrowed population. After the same number of generations (whether the minimal cost
                improves in them or not), the original bounds and diversities are restored, and the
                cycle repeats. The step is never changed, and discrete decision variables (with a
                step) are not affected.

            deprecated_kwargs: Previous names of the parameters (see
            DEPRECATED_PARAMETER_NAMES), e.g. number_of_mutation_chromosomes.
            They are still accepted, but emit a DeprecationWarning.
        """
        parameters = inspect.signature(GA.__init__).parameters
        arguments = locals()
        for old_name in deprecated_kwargs:
            new_name = DEPRECATED_PARAMETER_NAMES.get(old_name)
            if new_name is None:
                raise TypeError(f"GA.__init__() got an unexpected keyword argument '{old_name}'")
            if arguments[new_name] != parameters[new_name].default:
                raise TypeError(f"GA.__init__() got both '{old_name}' and its replacement '{new_name}'")
        self.cost_function = cost_function
        self.population_size = population_size
        self.keep_elitism_percentage = keep_elitism_percentage
        self.number_of_crossover_parents = number_of_crossover_parents
        self.exit_check = exit_check
        self.exit_function = exit_function
        self.requested_cost = requested_cost
        self.number_of_generations = number_of_generations
        self.max_attempt_no = max_attempt_no
        self.parent_selection = parent_selection
        self.parent_pool = parent_pool
        self.adaptive_step_random_probability = adaptive_step_random_probability
        self.adaptive_step_min_success_rate = adaptive_step_min_success_rate
        self.adaptive_step_diversity_lookback = adaptive_step_diversity_lookback
        self.learned_coordinates_probability = learned_coordinates_probability
        self.directional_diversity_probability = directional_diversity_probability
        self.population_mutation_rate_cost_decades = population_mutation_rate_cost_decades
        self.population_mutation_rate_diversity_lookback = population_mutation_rate_diversity_lookback
        self.crossover = crossover
        self.population_mutation = population_mutation
        self.population_mutation_rate = population_mutation_rate
        self.population_mutation_selection = population_mutation_selection
        self.crossover_probability_method = crossover_probability_method
        self.must_mutate_for_same_parents = must_mutate_for_same_parents
        self.same_parents_tolerance = same_parents_tolerance
        self.number_of_mutation_candidate_solutions = number_of_mutation_candidate_solutions
        self.percentage_of_mutation_candidate_solutions = percentage_of_mutation_candidate_solutions
        self.number_of_mutation_decision_variables = number_of_mutation_decision_variables
        self.percentage_of_mutation_decision_variables = percentage_of_mutation_decision_variables
        self.candidate_solution_mutation = candidate_solution_mutation
        self.candidate_solution_mutation_rate = candidate_solution_mutation_rate
        self.candidate_solution_mutation_selection = candidate_solution_mutation_selection
        self.decision_variable_mutation = decision_variable_mutation
        self.immigration_number = immigration_number
        self.crossover_probability = crossover_probability
        self.crossover_min_probability = crossover_min_probability
        self.crossover_max_probability = crossover_max_probability
        self.crossover_blx_alpha = crossover_blx_alpha
        self.logging = logging
        self._decision_variables: List[DecisionVariable] = []
        self.variable_columnar_diversity_mutation_decision_variable_sampling = (
            variable_columnar_diversity_mutation_decision_variable_sampling
        )
        self.parent_diversity_mutation_candidate_solution_sampling = (
            parent_diversity_mutation_candidate_solution_sampling
        )
        self.ensure_unique_individuals = ensure_unique_individuals
        self.normal_distribution_mutation_max_std_dev = normal_distribution_mutation_max_std_dev
        self.normal_distribution_mutation_min_std_dev = normal_distribution_mutation_min_std_dev
        self.normal_distribution_mutation_min_std_dev_decay_generations = normal_distribution_mutation_min_std_dev_decay_generations
        self.mutation_focus_generations = mutation_focus_generations
        self.mutation_focus_exploration_probability = mutation_focus_exploration_probability
        self.timeout = timeout
        self.max_evaluations = max_evaluations
        self.saturation_to_reset = saturation_to_reset
        self._current_dv_id = 0
        self._factory = factory
        for old_name, value in deprecated_kwargs.items():
            _warn_deprecated_name(old_name)
            setattr(self, DEPRECATED_PARAMETER_NAMES[old_name], value)

    def execute(self) -> GAResults:
        """
        Executes genetic algorithm optimization base on the
        provided parameters and arguments.
        """
        validator = CommonOptionsValidator(self)
        validator.validate()
        if not validator.success:
            results = GAResults()
            results.success = False
            results.messages = validator.validation_messages
            return results
        ga_options = GAOptions(self.clone())
        factory: BaseGAFactory = self.get_factory()
        factory.initialize_factory(self, ga_options)
        return GAExecutor(ga_options, factory).execute()

    def get_factory(self) -> BaseGAFactory:
        if self._factory:
            return self._factory
        return GAFactory()

    @property
    def population_size(self) -> int:
        """
        Population size number
        """
        return self._population_size

    @population_size.setter
    def population_size(self, value: int):
        self._population_size = ga_utils.try_get_int(value)

    @property
    def keep_elitism_percentage(self) -> int:
        """
        Percentage number of candidate solutions to be kept in the population by the cost value
        """
        return self._keep_elitism_percentage

    @keep_elitism_percentage.setter
    def keep_elitism_percentage(self, value: int):
        self._keep_elitism_percentage = ga_utils.try_get_int(value)

    @property
    def number_of_crossover_parents(self) -> int:
        """
        Number of parents to be included in the mating pool
        """
        return self._number_of_crossover_parents

    @number_of_crossover_parents.setter
    def number_of_crossover_parents(self, value: int):
        self._number_of_crossover_parents = ga_utils.try_get_int(value)

    def add(
        self,
        min_value: float = -sys.float_info.max,
        max_value: float = sys.float_info.max,
        step: float = None,
    ):
        """
        Adds variables to be optimized.
        Args:
            min_value (float): lower bound of possible variable values
            max_value (float): upper bound of possible variable values
            step (float): the step that will be used in changing the
            variables values during the optimization
        """
        if (not isinstance(min_value, float) and not isinstance(min_value, int)) or (
            not isinstance(max_value, float) and not isinstance(max_value, int)
        ):
            raise Exception("min value, max value and step must be numerical values!")
        decision_variable = DecisionVariable(self._current_dv_id)
        decision_variable.min_value = min_value
        decision_variable.max_value = max_value
        decision_variable.step = step
        self._decision_variables.append(decision_variable)
        self._current_dv_id += 1

    @property
    def cost_function(self):
        """
        Custom function for the cost calculation (fitness). The optimisation goal
        is minimising the output of the cost function.
        cost_function must be the function with one argument -
        a dictionary of values, where the key is an index
        (the ordinal of adding parameters)
        and the key is the parameter's value to be optimised.
        When adding parameters, there should be as many parameters
        as the function uses. The cost_function is the
        only mandatory parameter.
        """
        return self._cost_function

    @cost_function.setter
    def cost_function(self, value):
        self._cost_function = value

    @property
    def number_of_mutation_decision_variables(self) -> int:
        """
        The number of mutated decision variables in each candidate solution.
        In case it's value is equal to or higher than 0, it overrides
        percentage_of_mutation_decision_variables.
        This value is the upper bound - the number of mutated decision variables
        can vary from 1 to number_of_mutation_decision_variables.
        """
        return self._number_of_mutation_decision_variables

    @number_of_mutation_decision_variables.setter
    def number_of_mutation_decision_variables(self, value: int):
        self._number_of_mutation_decision_variables = ga_utils.try_get_int(value)

    @property
    def percentage_of_mutation_decision_variables(self) -> float:
        """
        The percentage of mutated decision variables in each candidate solution.
        It applies to the candidate solution size (number of decision variables in each candidate solution),
        and the calculated value rounds to an integer value.
        The calculated value is the upper bound - the actual number of mutated
        decision variables can vary from 1 to the calculated value.
        percentage_of_mutation_decision_variables only applies if number_of_mutation_decision_variables
        does not have a valid integer value equal to or higher than 0.
        """
        return self._percentage_of_mutation_decision_variables

    @percentage_of_mutation_decision_variables.setter
    def percentage_of_mutation_decision_variables(self, value: float):
        self._percentage_of_mutation_decision_variables = ga_utils.try_get_float(value)

    @property
    def number_of_mutation_candidate_solutions(self) -> int:
        """
        The number of mutation candidate solutions in the population.
        In case it's value is equal to or higher than 0, it
        overrides percentage_of_mutation_candidate_solutions.
        This value is the upper bound - the actual number of
        mutated candidate solutions can vary from 1 to number_of_mutation_candidate_solutions.
        It must not be higher than the number of kept candidate solutions (see keep_elitism_percentage) minus
        immigration_number, except with population_mutation_rate_diversity_lookback.
        """
        return self._number_of_mutation_candidate_solutions

    @number_of_mutation_candidate_solutions.setter
    def number_of_mutation_candidate_solutions(self, value: int):
        self._number_of_mutation_candidate_solutions = ga_utils.try_get_int(value)

    @property
    def percentage_of_mutation_candidate_solutions(self) -> float:
        """
        The percentage of mutated candidate solutions in the population.

        This value is applied to half of the population_size value and
        rounded to an integer value, giving the number
        of mutation candidate solutions.

        For example, if population_size has a value of 32, a
        percentage_of_mutation_candidate_solutions of 10 gives 2
        mutation candidate solutions, and 50 gives 8.

        The result is also kept lower than the number of kept candidate
        solutions (see keep_elitism_percentage) minus immigration_number,
        so with the default keep_elitism_percentage of 50 and no
        immigration, 100 gives 15, not 16.

        The calculated value is an upper bound - how the actual number is
        determined is set by population_mutation_rate (see also
        must_mutate_for_same_parents, which can exceed it).
        percentage_of_mutation_candidate_solutions only applies
        if number_of_mutation_candidate_solutions
        does not have a valid integer value equal to or higher than 0.
        """
        return self._percentage_of_mutation_candidate_solutions

    @percentage_of_mutation_candidate_solutions.setter
    def percentage_of_mutation_candidate_solutions(self, value: float):
        self._percentage_of_mutation_candidate_solutions = ga_utils.try_get_float(value)

    @property
    def immigration_number(self) -> int:
        """
        Refers to the “Random Immigrants” concepts. This strategy introduces
        a certain number of individuals into the population
        during the evolution process.
        """
        return self._immigration_number

    @immigration_number.setter
    def immigration_number(self, value: int):
        self._immigration_number = ga_utils.try_get_int(value)

    @property
    def crossover_probability(self) -> float:

        return self._crossover_probability

    @crossover_probability.setter
    def crossover_probability(self, value: float):
        self._crossover_probability = ga_utils.try_get_float(value)

    @property
    def crossover_min_probability(self) -> float:

        return self._crossover_min_probability

    @property
    def crossover_max_probability(self) -> float:

        return self._crossover_max_probability

    @crossover_max_probability.setter
    def crossover_max_probability(self, value: float):
        self._crossover_max_probability = ga_utils.try_get_float(value)

    @crossover_min_probability.setter
    def crossover_min_probability(self, value: float):
        self._crossover_min_probability = ga_utils.try_get_float(value)

    @property
    def crossover_blx_alpha(self) -> float:
        """
        The extension of the interval of the parental values in the "blx" crossover, as a fraction of the distance
        between them (0 or more, default 0.5). With 0 the offspring values lie between the parental values.
        """
        return self._crossover_blx_alpha

    @crossover_blx_alpha.setter
    def crossover_blx_alpha(self, value: float):
        # a bool is kept as it is (float(True) would silently become 1.0), so that the validation rejects it
        self._crossover_blx_alpha = value if isinstance(value, bool) else ga_utils.try_get_float(value)

    @property
    def population_mutation(self) -> Optional[str]:
        """
        Deprecated. Use population_mutation_rate and population_mutation_selection.
        The value as it was set, or None.
        """
        return self._population_mutation

    @population_mutation.setter
    def population_mutation(self, value: Optional[str]):
        if value is not None:
            _warn_deprecated(
                "'population_mutation' is deprecated, use 'population_mutation_rate' and "
                "'population_mutation_selection' instead"
            )
        self._population_mutation = _prepare_optional_option(value, "population_mutation")

    @property
    def population_mutation_rate(self) -> str:
        """
        How the number of mutated candidate solutions is determined. The upper bound of that number is
        number_of_mutation_candidate_solutions (or the value of percentage_of_mutation_candidate_solutions).
        More values can be given, separated by a comma. One of them is then randomly chosen in each generation.

        Supported values:

        **"cost_diversity"** - The lower the diversity of costs in the population, the more candidate
        solutions are mutated (from 0 to the upper bound).

        **"variable_columnar_diversity"** - The lower the dispersion of the variable values in the population,
        the more candidate solutions are mutated (from 0 to the upper bound).

        **"random"** - A random number from 1 to the upper bound.

        **"strict"** - Exactly the upper bound.

        The default is "cost_diversity,variable_columnar_diversity".
        """
        return _resolve_option(
            self._population_mutation_rate,
            self._population_mutation,
            definitions.POPULATION_MUTATION_RATE_STRINGS,
            definitions.COST_DIVERSITY,
            DEFAULT_POPULATION_MUTATION_RATE,
        )

    @population_mutation_rate.setter
    def population_mutation_rate(self, value: Optional[str]):
        self._population_mutation_rate = _prepare_optional_option(value, "population_mutation_rate")

    @property
    def population_mutation_selection(self) -> str:
        """
        How the candidate solutions to be mutated are selected. More values can be given, separated by a comma.

        Supported values:

        **"parent_diversity"** (default) - Candidate solutions are selected using the diversity of their
        parents: more similar parents mean a higher probability of mutation for the child. The sampling
        method is determined by parent_diversity_mutation_candidate_solution_sampling.

        **"same_parents"** - Candidate solutions whose parents are the same (their difference is at most
        same_parents_tolerance) are selected first. The rest, if any, is selected randomly from the others.

        **"random"** - Candidate solutions are selected randomly.
        """
        return _resolve_option(
            self._population_mutation_selection,
            self._population_mutation,
            definitions.POPULATION_MUTATION_SELECTION_STRINGS,
            DEFAULT_POPULATION_MUTATION_SELECTION,
            DEFAULT_POPULATION_MUTATION_SELECTION,
        )

    @population_mutation_selection.setter
    def population_mutation_selection(self, value: Optional[str]):
        self._population_mutation_selection = _prepare_optional_option(value, "population_mutation_selection")

    @property
    def parent_diversity_mutation_candidate_solution_sampling(self) -> str:
        """
        The sampling algorithm for mutating candidate solutions when
        population_mutation_selection contains value “parent_diversity”.
        It only applies when population_mutation_selection has value
        “parent_diversity”. It determines the way how candidate solutions are
        to be selected based on the diversity of their parents.

        Supported values:

        **"roulette_wheel"** - The Roulette Wheel sampling algorithm
        (also known as “Weighted Random Pairing”). The probabilities
        assigned to the candidate solutions to be mutated are proportional
        to the similarity of their parents (inversely proportional
        to the parent diversity). A candidate solution with the lowest
        parent diversity has the greatest probability of
        mutation, while the candidate solution with the highest
        parent diversity has the lowest probability of mutation.

        **"tournament"** - The Tournament sampling algorithm.
        It randomly picks small subsets (groups) of candidate solutions,
        and candidate solutions with the lowest parent diversity (highest parent similarity)
        in subsets are chosen to be mutated. “tournament” can have an additional
        parameter separated from the “tournament” keyword by the comma.
        The other value represents a group size. For example, “tournament,8” means
        that the tournament mutation sampling algorithm is chosen, and
        each group contains up to 8 members. The default group size is 4.

        **"from_top_to_bottom"** - From Top To Bottom sampling
        algorithm starts at the top of the list and
        selects candidate solutions for mutation.

        **"random"** - Random selection algorithm uses a
        uniform random number generator to select
        candidate solutions for mutation. In this case,
        sampling for mutation will not depend
        on parent diversity.
        """
        return self._parent_diversity_mutation_candidate_solution_sampling

    @parent_diversity_mutation_candidate_solution_sampling.setter
    def parent_diversity_mutation_candidate_solution_sampling(self, value: str):
        self._parent_diversity_mutation_candidate_solution_sampling = ga_utils.prepare_string(
            value
        )

    @property
    def candidate_solution_mutation(self) -> Optional[str]:
        """
        Deprecated. Use candidate_solution_mutation_rate and candidate_solution_mutation_selection.
        The value as it was set, or None.
        """
        return self._candidate_solution_mutation

    @candidate_solution_mutation.setter
    def candidate_solution_mutation(self, value: Optional[str]):
        if value is not None:
            _warn_deprecated(
                "'candidate_solution_mutation' is deprecated, use 'candidate_solution_mutation_rate' and "
                "'candidate_solution_mutation_selection' instead"
            )
        self._candidate_solution_mutation = _prepare_optional_option(value, "candidate_solution_mutation")

    @property
    def candidate_solution_mutation_rate(self) -> str:
        """
        How the number of mutated decision variables in a candidate solution is determined.
        More values can be given, separated by a comma. One of them is then randomly chosen for each
        mutated candidate solution.

        Supported values:

        **"random"** - A random number from 1 to number_of_mutation_decision_variables
        (or to the value of percentage_of_mutation_decision_variables).

        **"variable_columnar_diversity"** - A random number from 1 to a limit which shrinks as the
        variable values in the population converge.

        **"strict"** - Exactly number_of_mutation_decision_variables
        (or the value of percentage_of_mutation_decision_variables).

        **"adaptive_step"** - The number that made an earlier mutated candidate solution better than its
        parents, repeated by its offspring. After 5 failures in a row, random numbers from 1 to twice that
        number are tried. Without a success yet, the number is random, with the same upper bound as for
        "random". The random numbers favour small ones (the chance of a number k is proportional to 1 / k^2).

        The default is "variable_columnar_diversity,random".
        """
        return _resolve_option(
            self._candidate_solution_mutation_rate,
            self._candidate_solution_mutation,
            definitions.CANDIDATE_SOLUTION_MUTATION_RATE_STRINGS,
            DEFAULT_CANDIDATE_SOLUTION_MUTATION_RATE,
            DEFAULT_CANDIDATE_SOLUTION_MUTATION_RATE,
        )

    @candidate_solution_mutation_rate.setter
    def candidate_solution_mutation_rate(self, value: Optional[str]):
        self._candidate_solution_mutation_rate = _prepare_optional_option(value, "candidate_solution_mutation_rate")

    @property
    def candidate_solution_mutation_selection(self) -> str:
        """
        How the decision variables to be mutated are selected. Several values can be given, separated by a comma.

        Supported values:

        **"variable_columnar_diversity"** - Decision variables are selected using the diversity of their
        values in the population: the more converged ones have a higher probability of mutation. The
        sampling method is determined by variable_columnar_diversity_mutation_decision_variable_sampling.

        **"random"** - Decision variables are selected randomly.

        **"adaptive_step"** - Decision variables with the widest step width learned by the "adaptive_step" decision
        variable mutation (those whose steps keep succeeding) have a higher probability of mutation. It requires
        "adaptive_step" in decision_variable_mutation; combine it with "random".

        The default is "variable_columnar_diversity,random".
        """
        return _resolve_option(
            self._candidate_solution_mutation_selection,
            self._candidate_solution_mutation,
            definitions.CANDIDATE_SOLUTION_MUTATION_SELECTION_STRINGS,
            definitions.VARIABLE_COLUMNAR_DIVERSITY,
            DEFAULT_CANDIDATE_SOLUTION_MUTATION_SELECTION,
        )

    @candidate_solution_mutation_selection.setter
    def candidate_solution_mutation_selection(self, value: Optional[str]):
        self._candidate_solution_mutation_selection = _prepare_optional_option(value, "candidate_solution_mutation_selection")

    @property
    def decision_variable_mutation(self) -> str:
        """
        Way of assigning the value to the decision variable

        Supported values:

        **"normal_distribution"** - assigns normally distributed random number to the variable selected for mutation

        **"variable_columnar_diversity"** - assigns normally distributed random number to the variable selected
        for mutation, with standard deviation based on the variable-columnar-diversity coefficient

        **"cost_diversity"** - assigns normally distributed random number to the variable selected
        for mutation, with standard deviation based on the diversity of costs in the population.
        Higher cost diversity means a higher standard deviation.

        **"random"** - Random values are assigned to decision variables

        **"adaptive_step"** - assigns a normally distributed change to the variable selected for mutation. The standard
        deviation is learned for every decision variable: it grows when an offspring with such a change is better than
        its parents and shrinks otherwise. With the probability adaptive_step_random_probability, a random value
        is assigned instead.
        """
        return self._decision_variable_mutation

    @decision_variable_mutation.setter
    def decision_variable_mutation(self, value: str):
        self._decision_variable_mutation = _migrate_deprecated_values(ga_utils.prepare_string(value), "decision_variable_mutation")

    @property
    def variable_columnar_diversity_mutation_decision_variable_sampling(self) -> str:
        """
        The sampling algorithm for mutating candidate solutions when candidate_solution_mutation_selection
        has value “variable_columnar_diversity”.
        It only applies when candidate_solution_mutation_selection has value “variable_columnar_diversity” .
        It determines the way how decision variables are to be selected based on the variable-columnar-diversity.

        Supported values:

        **"roulette_wheel"** - The Roulette Wheel sampling algorithm
        (also known as “Weighted Random Pairing”). The probabilities
        assigned to the decision variables to be mutated are inversely
        proportional to their variable-columnar-diversity. A decision variable
        with the lowest variable-columnar-diversity has the greatest
        probability of mutation, while the decision variable with the
        highest variable-columnar-diversity has the lowest
        probability of mutation.

        **"tournament"** - The Tournament sampling algorithm. It randomly picks
        small subsets (groups) of decision variables, and decision variables with the lowest variable-columnar-diversity
        in subsets are chosen to be mutated. “tournament” can have
        an additional parameter separated from the “tournament”
        keyword by the comma. The other value represents a group size.
        For example, “tournament,3” means that the tournament
        mutation sampling algorithm is chosen, and each group
        contains up to 3 members. The default group size is 4.

        **"from_top_to_bottom"** - From Top To Bottom sampling
        algorithm starts at the top of the list and selects decision variables for mutation.

        **"random"** - Random sampling algorithm uses a
        uniform random number generator to select decision variables for mutation.
        In this case, sampling for the mutation will not
        depend on the variable-columnar-diversity of the decision variable.
        """
        return self._variable_columnar_diversity_mutation_decision_variable_sampling

    @variable_columnar_diversity_mutation_decision_variable_sampling.setter
    def variable_columnar_diversity_mutation_decision_variable_sampling(self, value: str):
        self._variable_columnar_diversity_mutation_decision_variable_sampling = ga_utils.prepare_string(value)

    @property
    def max_attempt_no(self) -> int:
        """
        This parameter only takes place when exit_check has value “avg_cost”
        or “min_cost”. It determines the number of generations
        in which there is no improvement in the average/minimal cost.
        """
        return self._max_attempt_no

    @max_attempt_no.setter
    def max_attempt_no(self, value: int):
        self._max_attempt_no = ga_utils.try_get_int(value)

    @property
    def exit_check(self) -> str:
        """
        A criteria for the exit for the genetic algorithm.

        Supported values:

        **"avg_cost"** - The optimisation exit is triggered when the
        average cost of the kept part of the population (see keep_elitism_percentage)
        is not improved in the specified number of generations

        **"min_cost"** - The optimisation exit is triggered when the minimal cost
        in the population is not improved in the specified number of generations

        **"requested"** - The optimisation exit is triggered when the
        requested value reached

        **"generations"** - The optimisation exit is triggered when the
        number of generations (number_of_generations) is reached

        **"evaluations"** - The optimisation exit is triggered when the
        number of cost function evaluations (max_evaluations) is used up
        """
        return self._exit_check

    @exit_check.setter
    def exit_check(self, value: str):
        self._exit_check = ga_utils.prepare_string(value)

    @property
    def exit_function(self) -> Callable:
        return self._exit_function

    @exit_function.setter
    def exit_function(self, value: Callable):
        self._exit_function = value

    @property
    def number_of_generations(self) -> int:
        """
        This parameter only takes place when exit_check
        has value “generations”. It determines the number of generations
        after which the genetic algorithm exits
        """
        return self._number_of_generations

    @number_of_generations.setter
    def number_of_generations(self, value: int):
        self._number_of_generations = ga_utils.try_get_int(value)

    @property
    def parent_selection(self) -> str:
        """
        The sampling algorithm used for parent selection.

        Supported values:

        **"roulette_wheel"** - Roulette Wheel sampling algorithm
        (also known as “Weighted Random Pairing”).
        The probabilities assigned to the candidate solutions in the mating pool are
        inversely proportional to their cost. A candidate solution with the lowest
        cost has the greatest probability of mating, while the candidate solution
        with the highest cost has the lowest probability of mating.

        **"tournament"** - Tournament sampling algorithm. It randomly picks small
        subsets (groups) of candidate solutions from the mating pool, and candidate solutions
        with the lowest cost in subsets become a parent. “tournament”
        can have an additional parameter separated from the “tournament”
        keyword by the comma. The other value represents a group size.
        For example, “tournament,8” means that the tournament
        sampling algorithm for parent selection is chosen, and
        each group contains up to 8 members.
        The default group size is 4.

        **"from_top_to_bottom"** - From Top To Bottom sampling
        algorithm starts at the top of
        the list and pairs the candidate solutions two at a time until the top kept candidate solutions
        are selected for mating. Thus, the algorithm pairs odd rows with even rows.

        **"random"** - Random sampling algorithm uses a uniform random
        number generator to select candidate solutions.
        """
        return self._parent_selection

    @parent_selection.setter
    def parent_selection(self, value: str):
        self._parent_selection = ga_utils.prepare_string(value)

    @property
    def adaptive_step_random_probability(self) -> float:
        """
        The probability that the "adaptive_step" decision variable mutation draws a value anywhere in the range of the
        decision variable instead of taking a step from the current value. These draws keep the ability to leave a local
        optimum; fewer of them mean more fine-tuning. It applies only when decision_variable_mutation contains
        "adaptive_step". The default is 0.25.
        """
        return self._adaptive_step_random_probability

    @adaptive_step_random_probability.setter
    def adaptive_step_random_probability(self, value: float):
        self._adaptive_step_random_probability = value if isinstance(value, bool) else ga_utils.try_get_float(value)

    @property
    def adaptive_step_min_success_rate(self) -> Optional[float]:
        """
        Opt-in (default None = off). The "adaptive_step" decision variable mutation widens its steps when they succeed
        and narrows them when they fail, and the width is stable at a target success rate of 0.2 (one success in five).
        With this set, the target follows the relative cost diversity of the population: 0.2 while the costs are as
        diverse as in the first population, falling linearly to this value as they converge. A lower target keeps wider
        steps, which makes it harder to get stuck in one local minimum. A number greater than 0 and at most 0.2. It
        applies only when decision_variable_mutation contains "adaptive_step".
        """
        return self._adaptive_step_min_success_rate

    @adaptive_step_min_success_rate.setter
    def adaptive_step_min_success_rate(self, value: Optional[float]):
        if value is None or isinstance(value, bool):
            self._adaptive_step_min_success_rate = value
        else:
            self._adaptive_step_min_success_rate = ga_utils.try_get_float(value)

    @property
    def population_mutation_rate_cost_decades(self) -> Optional[float]:
        """
        Opt-in (default None = off). It applies only when population_mutation_rate contains "cost_diversity". Off, that
        rate comes close to its upper bound early in a run and stays there. With this set, the number of mutated candidate
        solutions is the upper bound times the decades (powers of 10) by which the difference between the highest and the
        lowest cost of the kept candidate solutions has fallen since the first population, divided by this value (at most 1).
        So it rises steadily while the population converges, and mutates fewer candidate solutions over a run. The upper
        bound is then also at most the number of offspring in the generation.
        A number greater than 0.
        """
        return self._population_mutation_rate_cost_decades

    @population_mutation_rate_cost_decades.setter
    def population_mutation_rate_cost_decades(self, value: Optional[float]):
        if value is None or isinstance(value, bool):
            self._population_mutation_rate_cost_decades = value
        else:
            self._population_mutation_rate_cost_decades = ga_utils.try_get_float(value)

    @property
    def population_mutation_rate_diversity_lookback(self) -> Optional[int]:
        """
        Opt-in (default None = off). It applies only when population_mutation_rate contains "cost_diversity" or
        "variable_columnar_diversity". The diversity that sets the number of mutated candidate solutions is then relative
        to the one this many generations ago, instead of the one of the first population, which the population usually
        leaves far behind early in a run. So many candidate solutions are mutated while the diversity is falling, and few
        while it is steady. This mutates fewer of them on average, so the best upper bound
        (number_of_mutation_candidate_solutions) is usually higher than without it, and with this option it may be higher
        than the number of offspring. Never more than all offspring are mutated. An integer of 1 or more. It cannot be
        used together with population_mutation_rate_cost_decades.
        """
        return self._population_mutation_rate_diversity_lookback

    @population_mutation_rate_diversity_lookback.setter
    def population_mutation_rate_diversity_lookback(self, value: Optional[int]):
        if value is None or isinstance(value, bool):
            self._population_mutation_rate_diversity_lookback = value
        else:
            self._population_mutation_rate_diversity_lookback = ga_utils.try_get_int(value)

    @property
    def adaptive_step_diversity_lookback(self) -> Optional[int]:
        """
        Opt-in (default None = off). It applies only with adaptive_step_min_success_rate set and "adaptive_step" in
        decision_variable_mutation. The target success rate then follows the cost diversity relative to the one this
        many generations ago, instead of the one of the first population, which the costs usually leave far behind
        early in a run. 1.0 (the target 0.2) while the diversity is not lower than then, falling to
        adaptive_step_min_success_rate as it collapses. An integer of 1 or more.
        """
        return self._adaptive_step_diversity_lookback

    @adaptive_step_diversity_lookback.setter
    def adaptive_step_diversity_lookback(self, value: Optional[int]):
        if value is None or isinstance(value, bool):
            self._adaptive_step_diversity_lookback = value
        else:
            self._adaptive_step_diversity_lookback = ga_utils.try_get_int(value)

    @property
    def learned_coordinates_probability(self) -> float:
        """
        Opt-in (default 0 = off, at most 1). The probability that a candidate solution chosen for mutation gets its values
        from the learned-coordinate operator, instead of the usual crossover result and mutation of decision variables. The
        operator learns the covariance of the successful steps (from the better parent to a better offspring) and does the
        crossover and the mutation along its principal axes, so it can change several decision variables together. It is
        meant for cost functions whose decision variables depend on each other (non-separable or rotated functions). It needs
        at least 2 decision variables, all of them continuous. The sources of the idea are given in LearnedCoordinates.
        """
        return self._learned_coordinates_probability

    @learned_coordinates_probability.setter
    def learned_coordinates_probability(self, value: float):
        self._learned_coordinates_probability = value if isinstance(value, bool) else ga_utils.try_get_float(value)

    @property
    def directional_diversity_probability(self) -> float:
        """
        Opt-in (default 0 = off, at most 1). The probability that a candidate solution chosen for mutation gets its values
        from the directional diversity of the population, instead of the usual crossover result and mutation of decision
        variables: the weighted centre of the better half of the kept candidate solutions, plus a random combination of the
        deviations of all kept ones from their mean, multiplied by a learned scale. The offspring are spread like the population in every direction, so several decision
        variables change together. It is meant for cost functions whose decision variables depend on each other
        (non-separable or rotated functions), and it needs a population clearly larger than the number of decision
        variables. The sources of the idea are given in DirectionalDiversity.
        """
        return self._directional_diversity_probability

    @directional_diversity_probability.setter
    def directional_diversity_probability(self, value: float):
        self._directional_diversity_probability = value if isinstance(value, bool) else ga_utils.try_get_float(value)

    @property
    def parent_pool(self) -> str:
        """
        The candidate solutions that the parents are selected from (parent_selection chooses how).

        Supported values:

        **"survivors"** - The candidate solutions that were kept after the costs were found (the best
        keep_elitism_percentage of the population). The offspring that were not kept never become parents.

        **"evaluated"** - All the candidate solutions that were evaluated in the generation: the kept
        ones and the offspring that were not kept. Parents can then be worse than the kept candidate solutions, and the
        selection pressure is lower, which keeps the population diverse for longer. The kept candidate
        solutions are still the best keep_elitism_percentage of the population.
        """
        return self._parent_pool

    @parent_pool.setter
    def parent_pool(self, value: str):
        self._parent_pool = ga_utils.prepare_string(value)

    @property
    def crossover(self) -> str:
        """
        The crossover algorithm. How the crossover probability is determined is set by
        crossover_probability_method.

        Supported values:

        **"blending"** - combines variable values from the two parents into new variable values in offsprings.
        One value of the offspring variable comes from a combination of the two
        corresponding values of the parental decision variables

        **"blx"** - BLX-alpha crossover. Each offspring value is drawn uniformly from the interval of the two
        parental values, extended by crossover_blx_alpha times their distance on both sides (and clipped to the
        bounds of the decision variable). Unlike "blending", it can produce values outside the interval of the parents,
        so it does not shrink the diversity of the population in every generation.

        **"uniform"** - Decision variables from parents' candidate solutions are combined in a uniform way.

        **"arithmetic"** - Whole arithmetic crossover. Like "blending", but one random number is drawn for a pair of
        parents and used for all decision variables, so the offspring lie on the straight line between the parents. All
        decision variables are combined, so the crossover probability is not used.
        """
        return self._crossover

    @crossover.setter
    def crossover(self, value: str):
        value = _migrate_deprecated_values(ga_utils.prepare_string(value), "crossover")
        if isinstance(value, str) and any(
            token.strip() in definitions.CROSSOVER_PROBABILITY_METHOD_STRINGS
            for token in value.split(definitions.PARAM_SEPARATOR)
        ):
            _warn_deprecated(
                "Setting the crossover probability method in 'crossover' is deprecated, "
                "use 'crossover_probability_method' instead"
            )
        self._crossover = value

    @property
    def crossover_probability_method(self) -> str:
        """
        How the probability of crossing the values of a decision variable is determined.
        More values can be given, separated by a comma. One of them is then randomly chosen for each
        pair of parents.

        Supported values:

        **"fixed"** (default) - crossover_probability.

        **"cost_diversity"** - Between crossover_min_probability and crossover_max_probability,
        higher when the diversity of costs in the population is higher.

        **"variable_columnar_diversity"** - Between crossover_min_probability and crossover_max_probability,
        higher when the diversity of variable values in the population is higher.
        """
        return _resolve_option(
            self._crossover_probability_method,
            self._crossover,
            definitions.CROSSOVER_PROBABILITY_METHOD_STRINGS,
            DEFAULT_CROSSOVER_PROBABILITY_METHOD,
            DEFAULT_CROSSOVER_PROBABILITY_METHOD,
        )

    @crossover_probability_method.setter
    def crossover_probability_method(self, value: Optional[str]):
        self._crossover_probability_method = _prepare_optional_option(value, "crossover_probability_method")

    @property
    def requested_cost(self) -> float:
        """
        This parameter only takes place when exit_check has value “requested”.
        It determines the requested value which causes the
        exit from the genetic algorithm
        """
        return self._requested_cost

    @requested_cost.setter
    def requested_cost(self, value: float):
        self._requested_cost = ga_utils.try_get_float(value)

    @property
    def ensure_unique_individuals(self) -> Optional[bool]:
        return self._ensure_unique_individuals

    @ensure_unique_individuals.setter
    def ensure_unique_individuals(self, value: Optional[bool]):
        self._ensure_unique_individuals = ga_utils.try_get_bool(value)

    @property
    def normal_distribution_mutation_max_std_dev(self) -> float:
        return self._normal_distribution_mutation_max_std_dev

    @normal_distribution_mutation_max_std_dev.setter
    def normal_distribution_mutation_max_std_dev(self, value: float):
        self._normal_distribution_mutation_max_std_dev = ga_utils.try_get_float(value)

    @property
    def normal_distribution_mutation_min_std_dev(self) -> float:
        return self._normal_distribution_mutation_min_std_dev

    @normal_distribution_mutation_min_std_dev.setter
    def normal_distribution_mutation_min_std_dev(self, value: float):
        self._normal_distribution_mutation_min_std_dev = ga_utils.try_get_float(value)

    @property
    def normal_distribution_mutation_min_std_dev_decay_generations(self) -> Optional[float]:
        """
        None (default) or a number of generations. If it is None, the lower bound of the standard deviation
        of the normal distribution mutation (normal_distribution_mutation_min_std_dev) is constant.
        Otherwise, the lower bound is divided by 10 for every such number of consecutive generations without
        an improvement of the minimal cost (down to 1e-9), and restored when the minimal cost improves.
        For discrete variables, it never goes below one step.
        """
        return self._normal_distribution_mutation_min_std_dev_decay_generations

    @normal_distribution_mutation_min_std_dev_decay_generations.setter
    def normal_distribution_mutation_min_std_dev_decay_generations(self, value: Optional[float]):
        # a bool is kept as it is (float(True) would silently become 1.0), so that the validation rejects it
        self._normal_distribution_mutation_min_std_dev_decay_generations = (
            value if value is None or isinstance(value, bool) else ga_utils.try_get_float(value)
        )

    @property
    def mutation_focus_generations(self) -> Optional[float]:
        """
        None (default) or a number of generations. If it is None, the mutation does not depend on the stagnation
        of the minimal cost. Otherwise, for every such number of consecutive generations without an improvement
        of the minimal cost, the number of mutated decision variables is halved (at least one is mutated), and the
        random decision variable mutator is chosen half as often. It is restored when the minimal cost improves.
        """
        return self._mutation_focus_generations

    @mutation_focus_generations.setter
    def mutation_focus_generations(self, value: Optional[float]):
        # a bool is kept as it is (float(True) would silently become 1.0), so that the validation rejects it
        self._mutation_focus_generations = value if value is None or isinstance(value, bool) else ga_utils.try_get_float(value)

    @property
    def mutation_focus_exploration_probability(self) -> float:
        """
        The probability that a candidate solution is mutated without the focus (mutation_focus_generations).
        """
        return self._mutation_focus_exploration_probability

    @mutation_focus_exploration_probability.setter
    def mutation_focus_exploration_probability(self, value: float):
        self._mutation_focus_exploration_probability = ga_utils.try_get_float(value)

    @property
    def logging(self) -> bool:
        return self._logging

    @logging.setter
    def logging(self, value: bool):
        """
        If this parameter has a True value, the log file will
        be created in the current working directory.
        The log file contains the flow of genetic algorithm execution,
        along with values of candidate solutions, decision variables and
        cost functions in each generation
        """
        self._logging = ga_utils.try_get_bool(value)

    @property
    def must_mutate_for_same_parents(self) -> bool:
        """
        Indicates if completely the same parents must influence
        mutation for their children.
        In other words, each child will be mutated if it has parents
        with a diversity value of 0, or nearly 0 (at most same_parents_tolerance).
        If must_mutate_for_same_parents has the value True, the number of
        mutated candidate solutions can outreach value determined
        by number_of_mutation_candidate_solutions
        or percentage_of_mutation_candidate_solutions
        """
        return self._must_mutate_for_same_parents

    @must_mutate_for_same_parents.setter
    def must_mutate_for_same_parents(self, value: bool):
        self._must_mutate_for_same_parents = ga_utils.try_get_bool(value)

    @property
    def same_parents_tolerance(self) -> float:
        """
        The highest difference of parents that count as the same (default 5e-9, from 0 to 1): the mean difference of
        their values, relative to the range of each decision variable. With 0 only identical parents count. It applies
        to the "same_parents" value of population_mutation_selection and to must_mutate_for_same_parents.
        """
        return self._same_parents_tolerance

    @same_parents_tolerance.setter
    def same_parents_tolerance(self, value: float):
        self._same_parents_tolerance = value if isinstance(value, bool) else ga_utils.try_get_float(value)

    @property
    def timeout(self) -> int | str:
        """
        A number of seconds after which the genetic algorithm optimisation will\
            exit, regardless of whether exit_check criteria is reached.
            The default is 600 seconds, and it also stops runs limited by
            max_evaluations, so long runs need a larger timeout.
        """
        return self._timeout

    @timeout.setter
    def timeout(self, value: int | str) -> None:
        self._timeout = ga_utils.try_get_int(value)

    @property
    def max_evaluations(self) -> int:
        """
        The maximal number of cost function evaluations. A value <= 0 means no limit.
        The budget is exact and applies regardless of exit_check.
        """
        return self._max_evaluations

    @max_evaluations.setter
    def max_evaluations(self, value: int) -> None:
        self._max_evaluations = ga_utils.try_get_int(value)

    @property
    def saturation_to_reset(self) -> Optional[int]:
        """
        None (default) or a number of generations. If it is None, the bounds of the decision variables never change.
        Otherwise, when the minimal cost does not improve in such a number of consecutive generations, the bounds of
        every continuous decision variable are narrowed to the values in the kept part of the population (widened by
        twice that span on each side), and the diversities are measured again. After the same number of generations,
        whether the minimal cost improves or not, the original bounds and diversities are restored, and the cycle
        repeats. Discrete decision variables are not affected.
        """
        return self._saturation_to_reset

    @saturation_to_reset.setter
    def saturation_to_reset(self, value: Optional[int]) -> None:
        # a bool is kept as it is (int(True) would silently become 1), so that the validation rejects it
        self._saturation_to_reset = value if value is None or isinstance(value, bool) else ga_utils.try_get_int(value)

    def clone(self):
        # Create a new instance of the class
        new_instance = self.__class__.__new__(self.__class__)

        # Copy the attributes from the current instance to the new instance
        new_instance.__dict__ = copy.deepcopy(self.__dict__)

        return new_instance


def _deprecated_alias(old_name: str) -> property:
    new_name = DEPRECATED_PARAMETER_NAMES[old_name]

    def getter(self):
        _warn_deprecated_name(old_name)
        return getattr(self, new_name)

    def setter(self, value):
        _warn_deprecated_name(old_name)
        setattr(self, new_name, value)

    return property(getter, setter, doc=f"Deprecated. Use {new_name}.")


for _old_name in DEPRECATED_PARAMETER_NAMES:
    setattr(GA, _old_name, _deprecated_alias(_old_name))
