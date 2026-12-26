from gadapt.ga_model import definitions
from gadapt.operations.parent_selection.base_parent_selector import BaseParentSelector
from gadapt.operations.sampling.base_sampling import BaseSampling


class SamplingParentSelector(BaseParentSelector):
    """
    Parent Selector based on sampling.
    Sampling is the algorithm for extracting a sample from the population,
    based on specific value of the candidate solution.
    In this case sampling depends on cost value.

    Selects mates for mating from the population
    """

    def __init__(self, sampling: BaseSampling) -> None:
        super().__init__()
        self._sampling = sampling

    def _select_potential_parents(self):
        pool = self.population.candidate_solutions
        if self.population.options.parent_pool == definitions.EVALUATED and self.population.evaluated_candidate_solutions:
            pool = self.population.evaluated_candidate_solutions
        return self._sampling.get_sample(pool, len(pool), lambda c: c.cost_value)
