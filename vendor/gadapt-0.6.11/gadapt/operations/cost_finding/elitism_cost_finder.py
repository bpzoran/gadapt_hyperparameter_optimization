import math
from typing import List

from gadapt.adapters.ga_logging.logging_settings import gadapt_log_info
from gadapt.ga_model import definitions
from gadapt.ga_model.candidate_solution import CandidateSolution
from gadapt.operations.cost_finding.base_cost_finder import BaseCostFinder


class ElitismCostFinder(BaseCostFinder):
    """
    Finds costs for the new candidate solutions and keeps only the best ones in the population
    (the number is determined by keep_elitism_percentage)
    """

    def _find_costs_for_population(self):
        if self.population is None:
            raise Exception("population must not be null!")
        candidate_solutions_for_execution: List[CandidateSolution] = [
            c
            for c in self.population
            if (math.isnan(c.cost_value))
            or (
                c.is_immigrant
                and c.population_generation == self.population.population_generation
            )
        ]
        max_evaluations = self.population.options.max_evaluations
        if max_evaluations > 0:
            # the evaluation budget is exact: evaluate only what is left of it and drop the rest
            remaining = max(max_evaluations - self.population.number_of_evaluations, 0)
            if len(candidate_solutions_for_execution) > remaining:
                skipped_ids = {id(c) for c in candidate_solutions_for_execution[remaining:]}
                candidate_solutions_for_execution = candidate_solutions_for_execution[:remaining]
                self.population.clear_and_add_candidate_solutions(
                    [c for c in self.population if id(c) not in skipped_ids]
                )
        for c in candidate_solutions_for_execution:
            self._execute_function(self.population.options.cost_function, c)
        better_candidate_solutions: List[CandidateSolution] = self.population.get_sorted(
            key=lambda x: x.cost_value
        )
        if self.population.options.parent_pool == definitions.EVALUATED:
            self.population.evaluated_candidate_solutions = list(better_candidate_solutions)
        better_candidate_solutions = better_candidate_solutions[:self.population.options.keep_number]
        self.population.best_individual = better_candidate_solutions[0]
        self.population.min_cost = (
            min(better_candidate_solutions, key=lambda x: x.cost_value)
        ).cost_value
        better_candidate_solutions_without_immigrants = better_candidate_solutions[
            : self.population.options.keep_number
            - self.population.options.immigration_number
        ]
        self.population.avg_cost = sum(
            [c.cost_value for c in better_candidate_solutions_without_immigrants]
        ) / len(better_candidate_solutions_without_immigrants)
        self._log_population()
        self.population.clear_and_add_candidate_solutions(better_candidate_solutions)

    def _log_population(self):
        if self.population.options.logging:
            gadapt_log_info(str(self.population))
