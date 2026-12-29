from typing import Optional, Tuple, List

import gadapt.ga_model.definitions as definitions
from gadapt.factory.ga_base_factory import BaseGAFactory
from gadapt.operations.cost_finding.base_cost_finder import BaseCostFinder
from gadapt.operations.cost_finding.elitism_cost_finder import ElitismCostFinder
from gadapt.operations.saturation_reset.saturation_reset import SaturationReset
from gadapt.operations.crossover.base_crossover import BaseCrossover
from gadapt.operations.crossover.base_crossover_probability_determinator import BaseCrossoverProbabilityDeterminator
from gadapt.operations.crossover.columnar_diversity_crossover_probability_determinator import \
    ColumnarDiversityCrossoverProbabilityDeterminator
from gadapt.operations.crossover.composed_crossover_probability_determinator import \
    ComposedCrossoverProbabilityDeterminator
from gadapt.operations.crossover.cost_diversity_crossover_probability_determinator import \
    CostDiversityCrossoverProbabilityDeterminator
from gadapt.operations.crossover.fixed_crossover_probability_determinator import FixedCrossoverProbabilityDeterminator
from gadapt.operations.exit_check.avg_cost_exit_checker import AvgCostExitChecker
from gadapt.operations.exit_check.base_exit_checker import BaseExitChecker
from gadapt.operations.exit_check.evaluations_exit_checker import EvaluationsExitChecker
from gadapt.operations.exit_check.min_cost_exit_checker import MinCostExitChecker
from gadapt.operations.exit_check.requested_cost_exit_checker import (
    RequestedCostExitChecker,
)
from gadapt.operations.immigration.candidate_solution_immigration.base_candidate_solution_immigrator import (
    BaseCandidateSolutionImmigrator,
)
from gadapt.operations.immigration.candidate_solution_immigration.random_candidate_solution_immigrator import (
    RandomCandidateSolutionImmigrator,
)
from gadapt.operations.immigration.population_immigration.base_population_immigrator import (
    BasePopulationImmigrator,
)
from gadapt.operations.immigration.population_immigration.common_population_immigrator import (
    CommonPopulationImmigrator,
)
from gadapt.operations.mutation.candidate_solution_mutation.base_decision_variable_mutation_selector import (
    BaseDecisionVariableMutationSelector,
)
from gadapt.operations.mutation.candidate_solution_mutation.composed_decision_variable_mutation_rate_determinator import (
    ComposedDecisionVariableMutationRateDeterminator,
)
from gadapt.operations.mutation.candidate_solution_mutation.composed_decision_variable_mutation_selector import (
    ComposedDecisionVariableMutationSelector,
)
from gadapt.operations.mutation.candidate_solution_mutation.variable_columnar_diversity_decision_variable_mutation_rate_determinator import (
    VariableColumnarDiversityDecisionVariableMutationRateDeterminator,
)
from gadapt.operations.mutation.candidate_solution_mutation.variable_columnar_diversity_decision_variable_mutation_selector import (
    VariableColumnarDiversityDecisionVariableMutationSelector,
)
from gadapt.operations.mutation.candidate_solution_mutation.random_decision_variable_mutation_rate_determinator import (
    RandomDecisionVariableMutationRateDeterminator,
)
from gadapt.operations.mutation.candidate_solution_mutation.random_decision_variable_mutation_selector import (
    RandomDecisionVariableMutationSelector,
)
from gadapt.operations.mutation.candidate_solution_mutation.strict_decision_variable_mutation_rate_determinator import (
    StrictDecisionVariableMutationRateDeterminator,
)
from gadapt.operations.mutation.candidate_solution_mutation.adaptive_step_decision_variable_mutation_rate_determinator import (
    AdaptiveStepDecisionVariableMutationRateDeterminator,
)
from gadapt.operations.mutation.candidate_solution_mutation.adaptive_step_decision_variable_mutation_selector import (
    AdaptiveStepDecisionVariableMutationSelector,
)
from gadapt.operations.mutation.decision_variable_mutation.adaptive_step_decision_variable_mutator import (
    AdaptiveStepDecisionVariableMutator,
)
from gadapt.operations.mutation.decision_variable_mutation.base_decision_variable_mutator import BaseDecisionVariableMutator
from gadapt.operations.mutation.decision_variable_mutation.extreme_pointed_decision_variable_mutator import (
    ExtremePointedDecisionVariableMutator,
)
from gadapt.operations.mutation.decision_variable_mutation.normal_distribution_cost_diversity_decision_variable_mutator import \
    NormalDistributionCostDiversityDecisionVariableMutator
from gadapt.operations.mutation.decision_variable_mutation.normal_distribution_decision_variable_mutator import (
    NormalDistributionDecisionVariableMutator,
)
from gadapt.operations.mutation.decision_variable_mutation.random_decision_variable_mutator import (
    RandomDecisionVariableMutator,
)
from gadapt.operations.mutation.population_mutation.base_candidate_solution_mutation_selector import (
    BaseCandidateSolutionMutationSelector,
)
from gadapt.operations.mutation.population_mutation.composed_candidate_solution_mutation_rate_determinator import (
    ComposedCandidateSolutionMutationRateDeterminator,
)
from gadapt.operations.mutation.population_mutation.composed_candidate_solution_mutation_selector import (
    ComposedCandidateSolutionMutationSelector,
)
from gadapt.operations.mutation.population_mutation.cost_diversity_candidate_solution_mutation_rate_determinator import (
    CostDiversityCandidateSolutionMutationRateDeterminator,
)
from gadapt.operations.mutation.population_mutation.variable_columnar_diversity_candidate_solution_mutation_rate_determinator import (
    VariableColumnarDiversityCandidateSolutionMutationRateDeterminator,
)
from gadapt.operations.mutation.population_mutation.parent_cost_diversity_candidate_solution_mutation_selector import \
    ParentCostDiversityCandidateSolutionMutationSelector
from gadapt.operations.mutation.population_mutation.parent_structural_diversity_candidate_solution_mutation_selector import (
    ParentStructuralDiversityCandidateSolutionMutationSelector,
)
from gadapt.operations.mutation.population_mutation.random_candidate_solution_mutation_rate_determinator import (
    RandomCandidateSolutionMutationRateDeterminator,
)
from gadapt.operations.mutation.population_mutation.random_candidate_solution_mutation_selector import (
    RandomCandidateSolutionMutationSelector,
)
from gadapt.operations.mutation.population_mutation.same_parents_candidate_solution_mutation_selector import (
    SameParentsCandidateSolutionMutationSelector,
)
from gadapt.operations.mutation.population_mutation.strict_candidate_solution_mutation_rate_determinator import (
    StrictCandidateSolutionMutationRateDeterminator,
)
from gadapt.operations.parent_selection.base_parent_selector import BaseParentSelector
from gadapt.operations.parent_selection.sampling_parent_selector import (
    SamplingParentSelector,
)
from gadapt.operations.sampling.base_sampling import BaseSampling
from gadapt.operations.sampling.from_top_to_bottom_sampling import (
    FromTopToBottomSampling,
)
from gadapt.operations.sampling.random_sampling import RandomSampling
from gadapt.operations.sampling.roulette_wheel_sampling import RouletteWheelSampling
from gadapt.operations.sampling.tournament_sampling import TournamentSampling
from gadapt.operations.decision_variable_update.variable_columnar_diversity_decision_variable_updater import (
    ColumnarDiversityDecisionVariableUpdater,
)
from gadapt.operations.crossover.arithmetic_crossover import ArithmeticCrossover
from gadapt.operations.crossover.blending_crossover import BlendingCrossover
from gadapt.operations.crossover.blx_crossover import BLXCrossover
from gadapt.operations.crossover.uniform_crossover import UniformCrossover
from gadapt.operations.exit_check.number_of_generations_exit_checker import (
    NumberOfGenerationsExitChecker,
)
from gadapt.operations.mutation.directional_diversity import DirectionalDiversity
from gadapt.operations.mutation.learned_coordinates import LearnedCoordinates
from gadapt.operations.mutation.mutation_focus import MutationFocus
from gadapt.operations.mutation.decision_variable_mutation.composed_decision_variable_mutator import (
    ComposedDecisionVariableMutator,
)
from gadapt.operations.mutation.decision_variable_mutation.normal_distribution_variable_columnar_diversity_decision_variable_mutator import (
    NormalDistributionVariableColumnarDiversityDecisionVariableMutator,
)
from gadapt.operations.mutation.population_mutation.base_candidate_solution_mutation_rate_determinator import (
    BaseCandidateSolutionMutationRateDeterminator,
)
from gadapt.operations.population_update.cost_diversity_population_updater import (
    CostDiversityPopulationUpdater,
)
from gadapt.operations.candidate_solution_update.base_candidate_solution_updater import (
    BaseCandidateSolutionUpdater,
)
from gadapt.operations.candidate_solution_update.parent_diversity_candidate_solution_updater import (
    ParentDiversityCandidateSolutionUpdater,
)
from gadapt.operations.decision_variable_update.base_decision_variable_updater import BaseDecisionVariableUpdater
from gadapt.operations.population_update.base_population_updater import (
    BasePopulationUpdater,
)


class GAFactory(BaseGAFactory):
    """
    Factory implementatiopn for creating  class instances based on GA options
    """

    def __init__(self):
        super().__init__()
        self.decision_variable_mutation_rate_determinator = None
        self.candidate_solution_mutation_rate_determinator = None
        self._mutation_focus = None
        self._mutation_focus_options = None

    @staticmethod
    def _split_option(value: str) -> List[str]:
        """
        The tokens of a comma-separated option value
        """
        return [token.strip() for token in value.split(definitions.PARAM_SEPARATOR)]

    def _get_mutation_focus(self):
        """
        The mutation focus shared by the mutation components, or None if mutation_focus_generations is not set.
        """
        if self._options.mutation_focus_generations is None:
            return None
        if self._mutation_focus is None or self._mutation_focus_options is not self._options:
            self._mutation_focus = MutationFocus(
                self._options.mutation_focus_generations,
                self._options.mutation_focus_exploration_probability,
                self._options.get_stagnation_generations_function,
            )
            self._mutation_focus_options = self._options
        return self._mutation_focus

    def _get_learned_coordinates(self):
        """
        Learned Coordinates Instance, or None if learned_coordinates_probability is 0.
        """
        if self._options.learned_coordinates_probability <= 0.0:
            return None
        return LearnedCoordinates(self._options.learned_coordinates_probability)

    def _get_directional_diversity(self):
        """
        Directional Diversity Instance, or None if directional_diversity_probability is 0.
        """
        if self._options.directional_diversity_probability <= 0.0:
            return None
        return DirectionalDiversity(self._options.directional_diversity_probability)

    def _get_saturation_reset(self):
        """
        Saturation Reset Instance, or None if saturation_to_reset is not set.
        """
        if self._options.saturation_to_reset is None:
            return None
        return SaturationReset(self._options.saturation_to_reset, self._options.decision_variables)

    def _get_cost_finder(self) -> BaseCostFinder:
        """
        Cost Finder instance
        """
        return ElitismCostFinder()

    def _get_population_immigrator(self) -> BasePopulationImmigrator:
        """
        Population Immigrator Instance
        """
        return CommonPopulationImmigrator(self.get_candidate_solution_immigrator())

    def _get_candidate_solution_immigrator(self) -> BaseCandidateSolutionImmigrator:
        """
        Candidate Solution Immigrator Instance
        """
        return RandomCandidateSolutionImmigrator()

    def _get_decision_variable_mutation_selector(self) -> BaseDecisionVariableMutationSelector:
        """
        Decision Variable Mutation Selector Instance
        """
        return self._get_decision_variable_mutation_selector_combined()

    def _get_crossover_probability_determinator(self) -> BaseCrossoverProbabilityDeterminator:
        return self._get_crossover_probability_determinator_combined()

    def _get_decision_variable_mutator_combined(self) -> BaseDecisionVariableMutator:
        if self._ga is None:
            raise Exception("_ga object must not be None!")
        mutator_strings = [
            gm.strip()
            for gm in self._ga.decision_variable_mutation.split(definitions.PARAM_SEPARATOR)
        ]
        decision_variable_mutators: List[BaseDecisionVariableMutator] = []
        if definitions.RANDOM in mutator_strings:
            decision_variable_mutators.append(RandomDecisionVariableMutator())
        if definitions.EXTREME_POINTED in mutator_strings:
            decision_variable_mutators.append(ExtremePointedDecisionVariableMutator())
        if definitions.VARIABLE_COLUMNAR_DIVERSITY in mutator_strings:
            decision_variable_mutators.append(NormalDistributionVariableColumnarDiversityDecisionVariableMutator(self._options.normal_distribution_mutation_min_std_dev, self._options.normal_distribution_mutation_max_std_dev, self._options.normal_distribution_mutation_min_std_dev_decay_generations, self._options.get_stagnation_generations_function))
        if definitions.COST_DIVERSITY in mutator_strings:
            decision_variable_mutators.append(NormalDistributionCostDiversityDecisionVariableMutator(self._options.get_cost_diversity_coefficient_function, self._options.normal_distribution_mutation_min_std_dev, self._options.normal_distribution_mutation_max_std_dev, self._options.normal_distribution_mutation_min_std_dev_decay_generations, self._options.get_stagnation_generations_function))
        if definitions.NORMAL_DISTRIBUTION in mutator_strings:
            decision_variable_mutators.append(NormalDistributionDecisionVariableMutator())
        if definitions.ADAPTIVE_STEP in mutator_strings:
            decision_variable_mutators.append(AdaptiveStepDecisionVariableMutator(self._options.adaptive_step_random_probability, self._options.normal_distribution_mutation_max_std_dev, self._options.adaptive_step_min_success_rate, self._options.get_cost_diversity_coefficient_function if self._options.adaptive_step_diversity_lookback is None else self._options.get_recent_cost_diversity_coefficient_function))
        if len(decision_variable_mutators) == 0:
            decision_variable_mutators.append(NormalDistributionDecisionVariableMutator())
            decision_variable_mutators.append(RandomDecisionVariableMutator())
        if len(decision_variable_mutators) == 1:
            return decision_variable_mutators[0]
        else:
            main_decision_variable_mutator = ComposedDecisionVariableMutator()
            for mutator in decision_variable_mutators:
                main_decision_variable_mutator.append(mutator)
            main_decision_variable_mutator.focus = self._get_mutation_focus()
        return main_decision_variable_mutator

    def _get_decision_variable_mutator(self) -> BaseDecisionVariableMutator:
        """
        Decision Variable Mutator Instance
        """
        return self._get_decision_variable_mutator_combined()

    def _make_candidate_solution_mutation_selector(
        self, population_mutator_string=None
    ) -> BaseCandidateSolutionMutationSelector:
        """
        Population Mutator Instance
        """
        return self._get_candidate_solution_mutation_selector_combined()

    def _get_candidate_solution_mutation_selector(self) -> BaseCandidateSolutionMutationSelector:
        """
        Population Mutator Instance
        """
        return self._make_candidate_solution_mutation_selector()

    def _get_candidate_solution_mutation_rate_determinators(
        self,
    ) -> Tuple[
        BaseCandidateSolutionMutationRateDeterminator, BaseCandidateSolutionMutationRateDeterminator
    ]:
        if self._ga is None:
            raise Exception("_ga object must not be None!")
        if self.candidate_solution_mutation_rate_determinator is not None:
            return self.candidate_solution_mutation_rate_determinator
        mutator_strings = self._split_option(self._ga.population_mutation_rate)
        selection_strings = self._split_option(self._ga.population_mutation_selection)
        use_recent_diversity = self._options.population_mutation_rate_diversity_lookback is not None
        candidate_solution_mutation_rate_determinators: List[
            BaseCandidateSolutionMutationRateDeterminator
        ] = []

        if definitions.RANDOM in mutator_strings:
            candidate_solution_mutation_rate_determinators.append(
                RandomCandidateSolutionMutationRateDeterminator()
            )
        if definitions.STRICT in mutator_strings:
            candidate_solution_mutation_rate_determinators.append(
                StrictCandidateSolutionMutationRateDeterminator()
            )
        if definitions.VARIABLE_COLUMNAR_DIVERSITY in mutator_strings:
            candidate_solution_mutation_rate_determinators.append(
                VariableColumnarDiversityCandidateSolutionMutationRateDeterminator(use_recent_diversity)
            )
        if definitions.COST_DIVERSITY in mutator_strings:
            candidate_solution_mutation_rate_determinators.append(
                CostDiversityCandidateSolutionMutationRateDeterminator(self._options.population_mutation_rate_cost_decades, use_recent_diversity)
            )
        if len(candidate_solution_mutation_rate_determinators) == 0:
            candidate_solution_mutation_rate_determinators.append(
                CostDiversityCandidateSolutionMutationRateDeterminator(self._options.population_mutation_rate_cost_decades, use_recent_diversity)
            )
        if len(candidate_solution_mutation_rate_determinators) == 1:
            main_candidate_solution_mutation_rate_determinator: (
                BaseCandidateSolutionMutationRateDeterminator
            ) = candidate_solution_mutation_rate_determinators[0]
        else:
            main_candidate_solution_mutation_rate_determinator = (
                ComposedCandidateSolutionMutationRateDeterminator()
            )
            for determinator in candidate_solution_mutation_rate_determinators:
                main_candidate_solution_mutation_rate_determinator.append(determinator)
        if (
            definitions.RANDOM in mutator_strings
            and definitions.PARENT_DIVERSITY in selection_strings
        ):
            helper_candidate_solution_mutation_rate_determinator: (
                BaseCandidateSolutionMutationRateDeterminator
            ) = StrictCandidateSolutionMutationRateDeterminator()
        else:
            helper_candidate_solution_mutation_rate_determinator = (
                main_candidate_solution_mutation_rate_determinator
            )
        return (
            main_candidate_solution_mutation_rate_determinator,
            helper_candidate_solution_mutation_rate_determinator,
        )

    def _get_candidate_solution_mutation_selector_combined(
        self,
    ) -> BaseCandidateSolutionMutationSelector:
        """
        Population Mutator Instance - combined
        """
        if self._ga is None:
            raise Exception("_ga object must not be None!")
        mutator_strings = self._split_option(self._ga.population_mutation_selection)
        (
            main_candidate_solution_mutation_rate_determinator,
            helper_candidate_solution_mutation_rate_determinator,
        ) = self._get_candidate_solution_mutation_rate_determinators()
        candidate_solution_mutation_selectors: List[BaseCandidateSolutionMutationSelector] = []
        if definitions.RANDOM in mutator_strings:
            candidate_solution_mutation_selectors.append(
                RandomCandidateSolutionMutationSelector(
                    helper_candidate_solution_mutation_rate_determinator,
                    self._get_decision_variable_mutation_selector(),
                )
            )
        if definitions.PARENT_DIVERSITY in mutator_strings:
            candidate_solution_mutation_selectors.append(
                ParentStructuralDiversityCandidateSolutionMutationSelector(
                    helper_candidate_solution_mutation_rate_determinator,
                    self._get_decision_variable_mutation_selector(),
                    self._get_sampling_method(
                        self._ga.parent_diversity_mutation_candidate_solution_sampling
                    ),
                )
            )
            candidate_solution_mutation_selectors.append(
                ParentCostDiversityCandidateSolutionMutationSelector(
                    helper_candidate_solution_mutation_rate_determinator,
                    self._get_decision_variable_mutation_selector(),
                    self._get_sampling_method(
                        self._ga.parent_diversity_mutation_candidate_solution_sampling
                    ),
                )
            )
        if definitions.SAME_PARENTS in mutator_strings:
            candidate_solution_mutation_selectors.append(
                SameParentsCandidateSolutionMutationSelector(
                    helper_candidate_solution_mutation_rate_determinator,
                    self._get_decision_variable_mutation_selector(),
                )
            )
        if len(candidate_solution_mutation_selectors) == 1:
            return candidate_solution_mutation_selectors[0]
        else:
            candidate_solution_mutation_selector = ComposedCandidateSolutionMutationSelector(
                main_candidate_solution_mutation_rate_determinator,
                self._get_decision_variable_mutation_selector(),
            )
            for selector in candidate_solution_mutation_selectors:
                candidate_solution_mutation_selector.append(selector)
        return candidate_solution_mutation_selector

    def _get_decision_variable_mutation_rate_determinator(self):
        """
        Determinator of the number of mutated decision variables in a candidate solution
        """
        if self.decision_variable_mutation_rate_determinator is not None:
            return self.decision_variable_mutation_rate_determinator
        mutator_strings = self._split_option(self._ga.candidate_solution_mutation_rate)
        decision_variable_mutation_rate_determinators = []

        if definitions.RANDOM in mutator_strings:
            decision_variable_mutation_rate_determinators.append(
                RandomDecisionVariableMutationRateDeterminator()
            )
        if definitions.STRICT in mutator_strings:
            decision_variable_mutation_rate_determinators.append(
                StrictDecisionVariableMutationRateDeterminator()
            )
        if definitions.VARIABLE_COLUMNAR_DIVERSITY in mutator_strings:
            decision_variable_mutation_rate_determinators.append(
                VariableColumnarDiversityDecisionVariableMutationRateDeterminator()
            )
        if definitions.ADAPTIVE_STEP in mutator_strings:
            decision_variable_mutation_rate_determinators.append(
                AdaptiveStepDecisionVariableMutationRateDeterminator()
            )
        if len(decision_variable_mutation_rate_determinators) == 0:
            decision_variable_mutation_rate_determinators.append(
                RandomDecisionVariableMutationRateDeterminator()
            )
            decision_variable_mutation_rate_determinators.append(
                VariableColumnarDiversityDecisionVariableMutationRateDeterminator()
            )
        if len(decision_variable_mutation_rate_determinators) == 1:
            main_decision_variable_mutation_rate_determinator = decision_variable_mutation_rate_determinators[0]
        else:
            main_decision_variable_mutation_rate_determinator = (
                ComposedDecisionVariableMutationRateDeterminator()
            )
            for determinator in decision_variable_mutation_rate_determinators:
                main_decision_variable_mutation_rate_determinator.append(determinator)
        main_decision_variable_mutation_rate_determinator.focus = self._get_mutation_focus()
        return main_decision_variable_mutation_rate_determinator

    def _get_crossover_probability_determinator_combined(self) -> BaseCrossoverProbabilityDeterminator:
        if self._ga is None:
            raise Exception("_ga object must not be None!")
        crossover_strings = self._split_option(self._ga.crossover_probability_method)

        crossover_probability_determinator = ComposedCrossoverProbabilityDeterminator()
        if definitions.COST_DIVERSITY in crossover_strings:
            crossover_probability_determinator.append(CostDiversityCrossoverProbabilityDeterminator())
        if definitions.VARIABLE_COLUMNAR_DIVERSITY in crossover_strings:
            crossover_probability_determinator.append(ColumnarDiversityCrossoverProbabilityDeterminator())
        if definitions.FIXED in crossover_strings:
            crossover_probability_determinator.append(FixedCrossoverProbabilityDeterminator())
        if len(crossover_probability_determinator) == 0:
            crossover_probability_determinator.append(FixedCrossoverProbabilityDeterminator())
        return crossover_probability_determinator

    def _get_decision_variable_mutation_selector_combined(self) -> BaseDecisionVariableMutationSelector:
        """
        Decision Variable Mutation Selector Instance - combined
        """
        if self._ga is None:
            raise Exception("_ga object must not be None!")
        mutator_strings = self._split_option(self._ga.candidate_solution_mutation_selection)
        rate_determinator = self._get_decision_variable_mutation_rate_determinator()
        decision_variable_mutation_selectors = []
        if definitions.RANDOM in mutator_strings:
            decision_variable_mutation_selectors.append(
                RandomDecisionVariableMutationSelector(rate_determinator, self.get_decision_variable_mutator()),
            )
        if definitions.VARIABLE_COLUMNAR_DIVERSITY in mutator_strings:
            decision_variable_mutation_selectors.append(
                VariableColumnarDiversityDecisionVariableMutationSelector(
                    rate_determinator,
                    self.get_decision_variable_mutator(),
                    self._get_sampling_method(
                        self._ga.variable_columnar_diversity_mutation_decision_variable_sampling
                    ),
                )
            )
        if definitions.ADAPTIVE_STEP in mutator_strings:
            adaptive_step_mutator = self._find_adaptive_step_mutator(self.get_decision_variable_mutator())
            if adaptive_step_mutator is None:
                raise ValueError(
                    'candidate_solution_mutation_selection "adaptive_step" needs "adaptive_step" in decision_variable_mutation!'
                )
            decision_variable_mutation_selectors.append(
                AdaptiveStepDecisionVariableMutationSelector(
                    rate_determinator,
                    self.get_decision_variable_mutator(),
                    adaptive_step_mutator,
                    self._get_sampling_method(definitions.ROULETTE_WHEEL),
                )
            )
        if len(decision_variable_mutation_selectors) == 1:
            decision_variable_mutation_selector = decision_variable_mutation_selectors[0]
        else:
            decision_variable_mutation_selector = self.get_composed_decision_variable_mutation_selector(
                rate_determinator, decision_variable_mutation_selectors
            )
        decision_variable_mutation_selector.focus = self._get_mutation_focus()
        decision_variable_mutation_selector.learned_coordinates = self.get_learned_coordinates()
        decision_variable_mutation_selector.directional_diversity = self.get_directional_diversity()
        return decision_variable_mutation_selector

    @staticmethod
    def _find_adaptive_step_mutator(mutator: BaseDecisionVariableMutator):
        """
        The adaptive step mutator itself, or the one among the mutators of a composed mutator, or None
        """
        if isinstance(mutator, AdaptiveStepDecisionVariableMutator):
            return mutator
        for sub_mutator in getattr(mutator, "mutators", []):
            found = GAFactory._find_adaptive_step_mutator(sub_mutator)
            if found is not None:
                return found
        return None

    def get_composed_decision_variable_mutation_selector(
        self, rate_determinator, decision_variable_mutation_selectors
    ):
        decision_variable_mutation_selector = ComposedDecisionVariableMutationSelector(
            rate_determinator, self.get_decision_variable_mutator()
        )
        for selector in decision_variable_mutation_selectors:
            decision_variable_mutation_selector.append(selector)
        return decision_variable_mutation_selector

    def _get_parent_selector(self) -> BaseParentSelector:
        """
        Parent Selector Instance
        """
        if self._ga is None:
            raise Exception("_ga object must not be None!")
        return SamplingParentSelector(
            self._get_sampling_method(self._ga.parent_selection)
        )

    def _get_sampling_method(self, str) -> BaseSampling:
        """
        Sampling Method Instance
        """
        str_value = str
        sampling_method_strings = str.split(definitions.PARAM_SEPARATOR)
        other_value = None
        if len(sampling_method_strings) > 1:
            str_value = sampling_method_strings[0]
            try:
                other_value = int(sampling_method_strings[1])
            except Exception:
                pass
        if str_value == definitions.TOURNAMENT:
            return TournamentSampling(other_value)
        elif str_value == definitions.FROM_TOP_TO_BOTTOM:
            return FromTopToBottomSampling()
        elif str_value == definitions.RANDOM:
            return RandomSampling()
        return RouletteWheelSampling()

    def _get_exit_checker(self) -> BaseExitChecker:
        """
        Exit Checker Instance
        """
        if self._ga is None:
            raise Exception("ga object must not be None!")
        if self._ga.exit_check == definitions.AVG_COST:
            return AvgCostExitChecker(self._ga.max_attempt_no, self._ga.number_of_generations, self._ga.exit_function)
        if self._ga.exit_check == definitions.MIN_COST:
            return MinCostExitChecker(self._ga.max_attempt_no, self._ga.number_of_generations, self._ga.exit_function)
        if self._ga.exit_check == definitions.GENERATIONS:
            return NumberOfGenerationsExitChecker(self._ga.number_of_generations, self._ga.exit_function)
        if self._ga.exit_check == definitions.EVALUATIONS:
            return EvaluationsExitChecker(self._ga.number_of_generations, self._ga.exit_function)
        return RequestedCostExitChecker(self._ga.requested_cost, self._ga.number_of_generations, self._ga.exit_function)

    def _get_crossover(self) -> BaseCrossover:
        """
        Crossover Instance
        """
        if self._ga is None:
            raise Exception("ga object must not be None!")
        candidate_solution_updater = self.get_candidate_solution_updater()
        candidate_solution_mutation_selector = self._get_decision_variable_mutation_selector()
        crossover_probability_determinator = self._get_crossover_probability_determinator()
        crossover_strings = [
            ms.strip()
            for ms in self._ga.crossover.split(definitions.PARAM_SEPARATOR)
        ]
        if definitions.BLENDING in crossover_strings:
            return BlendingCrossover(candidate_solution_updater, candidate_solution_mutation_selector, crossover_probability_determinator)
        if definitions.BLX in crossover_strings:
            return BLXCrossover(candidate_solution_updater, candidate_solution_mutation_selector, crossover_probability_determinator, self._options.crossover_blx_alpha)
        if definitions.UNIFORM in crossover_strings:
            return UniformCrossover(candidate_solution_updater, candidate_solution_mutation_selector, crossover_probability_determinator)
        if definitions.ARITHMETIC in crossover_strings:
            return ArithmeticCrossover(candidate_solution_updater, candidate_solution_mutation_selector, crossover_probability_determinator)
        return BlendingCrossover(candidate_solution_updater, candidate_solution_mutation_selector, crossover_probability_determinator)

    def _get_mutation_rate_lookback(self, token: str) -> Optional[int]:
        """
        population_mutation_rate_diversity_lookback if population_mutation_rate contains the token, otherwise None
        """
        if token in self._split_option(self._ga.population_mutation_rate):
            return self._ga.population_mutation_rate_diversity_lookback
        return None

    def _get_decision_variable_updater(self):
        """
        Decision Variable Updater Instance
        """
        # The columnar diversity coefficients of the decision variables are also needed by the
        # crossover probability method. Without them they stay NaN, and so does the probability.
        all_strings = [
            token
            for value in (
                self._ga.population_mutation_rate,
                self._ga.candidate_solution_mutation_rate,
                self._ga.candidate_solution_mutation_selection,
                self._ga.decision_variable_mutation,
                self._ga.crossover_probability_method,
            )
            for token in self._split_option(value)
        ]
        # "extreme_pointed" uses the coefficient, too
        if definitions.VARIABLE_COLUMNAR_DIVERSITY in all_strings or definitions.EXTREME_POINTED in all_strings:
            return ColumnarDiversityDecisionVariableUpdater(self._get_mutation_rate_lookback(definitions.VARIABLE_COLUMNAR_DIVERSITY))
        return BaseDecisionVariableUpdater()

    def _get_candidate_solution_updater(self):
        """
        Candidate Solution Updater Instance. It is cached (get_candidate_solution_updater), because the crossover, which
        uses it, and the executor, which sets its cost diversity of the initial population, must share it.
        """
        # both need the parent structural diversity
        selection_strings = self._split_option(self._ga.population_mutation_selection)
        if definitions.PARENT_DIVERSITY in selection_strings or definitions.SAME_PARENTS in selection_strings:
            return ParentDiversityCandidateSolutionUpdater()
        return BaseCandidateSolutionUpdater()

    def _get_population_updater(self):
        """
        Population Updater Instance
        """
        # The relative cost diversity coefficient is needed by the mutation rate, by the crossover
        # probability method (without the updater it stays NaN, and so does the probability) and by
        # the decision variable mutator (it would fall back to a fixed standard deviation), and by
        # "adaptive_step" with adaptive_step_min_success_rate (it would keep the fixed target).
        # With adaptive_step_diversity_lookback or population_mutation_rate_diversity_lookback the updater also
        # computes the coefficient relative to that many generations ago.
        # "parent_diversity" needs the absolute cost diversity of the first population, the reference of
        # the parent cost diversity (without the updater that stays NaN for every candidate solution).
        adaptive_target = (
            self._ga.adaptive_step_min_success_rate is not None
            and definitions.ADAPTIVE_STEP in self._split_option(self._ga.decision_variable_mutation)
        )
        lookback = self._ga.adaptive_step_diversity_lookback if adaptive_target else None
        if any(
            definitions.COST_DIVERSITY in self._split_option(value)
            for value in (
                self._ga.population_mutation_rate,
                self._ga.crossover_probability_method,
                self._ga.decision_variable_mutation,
            )
        ) or adaptive_target or definitions.PARENT_DIVERSITY in self._split_option(self._ga.population_mutation_selection):
            return CostDiversityPopulationUpdater(lookback, self._get_mutation_rate_lookback(definitions.COST_DIVERSITY))
        return BasePopulationUpdater()
