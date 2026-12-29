"""Fast tests: nothing here runs an optimization (the GAdapt runs have a budget of a few hundred evaluations)."""
import numpy as np
import pytest

from gadapt_hpo.benchmarks.registry import BENCHMARKS, REFERENCE_OPTIMA_PATH, Problem, get_problem, problems_for
from gadapt_hpo.benchmarks.transforms import make_transformed_function
from gadapt_hpo.evaluation import GAP_FLOOR, PENALTY_LOG10, Evaluator, log_gap, run_gadapt, summarize
from gadapt_hpo.search_space import (BASELINE, FIXED_OPTIONS, PARAMETER_NAMES, PARAMETERS, complete, gadapt_options,
                                     infeasibility)
from gadapt_hpo.settings import Settings


def test_settings_defaults_are_the_requested_budget():
    s = Settings()
    assert s.budget_mode == "evaluations_per_variable" and s.evaluations_per_variable == 800
    assert s.budget(50) == 40000 and s.budget(2) == 1600
    assert Settings.from_dict(s.to_dict()) == s


def test_dimensions_are_limited_to_50():
    with pytest.raises(ValueError):
        Settings(dimensions=(10, 51))


def test_problems_cover_all_functions():
    problems = problems_for(Settings(dimensions=(10, 50)))
    keys = {p.benchmark.key for p in problems}
    assert keys == set(BENCHMARKS)
    scalable = [p for p in problems if p.benchmark.scalable]
    assert {p.number_of_variables for p in scalable} == {10, 50}
    assert all(p.number_of_variables <= 50 for p in problems)
    assert get_problem("styblinski_tang-50") == Problem(BENCHMARKS["styblinski_tang"], 50)


@pytest.mark.parametrize("key", ["sphere", "rastrigin", "ackley", "griewank", "rosenbrock", "styblinski_tang"])
def test_scalable_functions_reach_their_optimum(key):
    b = BENCHMARKS[key]
    x_base = b.x_base
    for n in (2, 10):
        assert abs(b.function(np.full(n, x_base)) - b.known_optimum(n)) < 1e-6


def test_fixed_functions_reach_their_optimum():
    assert BENCHMARKS["booth"].function([1.0, 3.0]) == pytest.approx(0.0)
    assert BENCHMARKS["beale"].function([3.0, 0.5]) == pytest.approx(0.0)
    assert BENCHMARKS["himmelblau"].function([3.0, 2.0]) == pytest.approx(0.0)


def test_shift_moves_the_optimum_inside_the_central_60_percent_and_keeps_its_value():
    b = BENCHMARKS["rastrigin"]
    bounds = b.bounds(20)
    f = make_transformed_function(b.function, "rastrigin", "shifted", bounds, b.x_base, instance=0)
    assert f(f.shift) == pytest.approx(0.0, abs=1e-9)
    lows, highs = np.array([lo for lo, _ in bounds]), np.array([hi for _, hi in bounds])
    assert np.all(f.shift >= lows + 0.2 * (highs - lows) - 1e-12) and np.all(f.shift <= highs - 0.2 * (highs - lows) + 1e-12)
    other = make_transformed_function(b.function, "rastrigin", "shifted", bounds, b.x_base, instance=1)
    assert not np.allclose(f.shift, other.shift)
    again = make_transformed_function(b.function, "rastrigin", "shifted", bounds, b.x_base, instance=0)
    assert np.array_equal(f.shift, again.shift)  # deterministic


def test_rotation_is_orthogonal_and_keeps_the_optimum_value():
    b = BENCHMARKS["styblinski_tang"]
    f = make_transformed_function(b.function, "styblinski_tang", "shifted_rotated", b.bounds(10), b.x_base, instance=2)
    assert np.allclose(f.rotation @ f.rotation.T, np.eye(10))
    assert np.linalg.det(f.rotation) == pytest.approx(1.0)
    assert f(f.shift) == pytest.approx(b.known_optimum(10), abs=1e-6)


def test_non_scalable_functions_are_not_transformed():
    p = Problem(BENCHMARKS["booth"], 2)
    assert p.cost_function("shifted", 0) is BENCHMARKS["booth"].function


def test_search_space_matches_the_ten_requested_parameters():
    assert set(PARAMETER_NAMES) == {
        "percentage_of_mutation_decision_variables", "percentage_of_mutation_candidate_solutions", "population_size",
        "candidate_solution_mutation", "population_mutation", "decision_variable_mutation", "crossover_probability",
        "immigration_number", "crossover", "keep_elitism_percentage"}
    assert set(BASELINE) == set(PARAMETER_NAMES)
    for p in PARAMETERS:  # the baseline must be inside the space, so that it can be the first trial
        if p.kind == "categorical":
            assert BASELINE[p.name] in p.choices
        else:
            assert p.low <= BASELINE[p.name] <= p.high
    assert not set(FIXED_OPTIONS) & set(PARAMETER_NAMES)
    with pytest.raises(ValueError):
        gadapt_options({"not_a_parameter": 1})


def test_score_is_the_mean_of_mean_log_gaps_over_all_problems():
    assert log_gap(1e-3) == pytest.approx(-3.0)
    assert log_gap(0.0) == pytest.approx(np.log10(GAP_FLOOR))
    assert log_gap(None) == PENALTY_LOG10
    outcomes = [("a", 1e-2, None), ("a", 1e-4, None), ("b", 1.0, None), ("b", None, "Boom")]
    result = summarize(["a", "b"], outcomes)
    assert result.problems["a"].mean_log_gap == pytest.approx(-3.0)
    assert result.problems["b"].mean_log_gap == pytest.approx((0.0 + PENALTY_LOG10) / 2)
    assert result.score == pytest.approx((-3.0 + PENALTY_LOG10 / 2) / 2)
    assert result.failures == 1 and result.errors == ["Boom"]


def test_gadapt_run_respects_the_evaluation_budget_with_the_baseline_and_an_extreme_configuration():
    problem = get_problem("sphere-5")
    budget = 400
    cost = problem.cost_function("shifted", 0)
    for config in (BASELINE, complete(dict(population_size=16, keep_elitism_percentage=30.0, immigration_number=2,
                                           crossover="uniform", population_mutation="cost_diversity, random",
                                           candidate_solution_mutation="random", decision_variable_mutation="random"))):
        best = run_gadapt(config, cost, problem.bounds, budget, seed=1)
        assert best >= problem.optimum - 1e-9


def test_evaluator_scores_a_configuration_on_all_problems_in_parallel_and_serially_the_same():
    settings = Settings(evaluations_per_variable=100, dimensions=(3,), runs_per_problem=2, instances=2)
    with Evaluator(settings, workers=1) as serial:
        a = serial.evaluate(BASELINE, seed_offset=5)
    with Evaluator(settings, workers=2) as parallel:
        b = parallel.evaluate(BASELINE, seed_offset=5)
    assert set(a.problems) == {p.name for p in problems_for(settings)} == set(b.problems)
    assert a.score == pytest.approx(b.score)
    assert a.failures == 0


def test_trigonometric_functions_have_reference_optima():
    import json
    import os
    if not os.path.exists(REFERENCE_OPTIMA_PATH):
        pytest.skip("run: python -m gadapt_hpo reference")
    assert set(json.load(open(REFERENCE_OPTIMA_PATH))) == {
        "separated_trig_arithmetic", "highly_coupled_trigonometric", "moderately_coupled_trigonometric"}


def test_infeasible_configuration_gets_the_penalty_without_running_gadapt():
    # round(16 x 10 / 100) = 2 elite candidate solutions, not more than the immigration number 8: GAdapt raises an error
    config = complete(dict(population_size=16, keep_elitism_percentage=10.0, immigration_number=8))
    assert infeasibility(config) is not None and infeasibility(BASELINE) is None
    with pytest.raises(Exception, match="immigration"):
        run_gadapt(config, BENCHMARKS["sphere"].function, BENCHMARKS["sphere"].bounds(3), 200, seed=1)
    with Evaluator(Settings(evaluations_per_variable=100, dimensions=(3,), functions=("sphere", "booth")), workers=1) as evaluator:
        result = evaluator.evaluate(config)
    assert result.score == PENALTY_LOG10 and result.failures == 2 * 3 and "infeasible" in result.errors[0]


def test_comparison_variants_are_parsed_and_checked():
    from gadapt_hpo.comparison import parse_variants
    assert parse_variants(['no columnar={"candidate_solution_mutation": "random"}']) == {
        "no columnar": {"candidate_solution_mutation": "random"}}
    with pytest.raises(ValueError):
        parse_variants(['x={"not_a_parameter": 1}'])
    with pytest.raises(ValueError):
        parse_variants(['{"population_size": 20}'])


def test_columnar_search_space_extends_the_standard_one_and_contains_the_baseline():
    from gadapt_hpo.search_space import PARAMETERS_COLUMNAR, SEARCH_SPACES
    from gadapt_hpo.search_space import DIVERSITY_SPACES
    assert set(SEARCH_SPACES) == {"standard", "columnar", "full", "full2", "full3", "full4", "full5", "full6", "full7", "full8", "dvdiv-pd", "full6-noas", "as3", "full7-pair", "full7-0611", "full7-0612", "full8-0613", *DIVERSITY_SPACES}
    standard = {p.name: p for p in PARAMETERS}
    for p in PARAMETERS_COLUMNAR:
        if p.kind == "categorical":
            assert set(standard[p.name].choices) <= set(p.choices) and BASELINE[p.name] in p.choices
        else:
            assert p == standard[p.name]
    assert len(PARAMETERS_COLUMNAR) == len(PARAMETERS)


def test_cmaes_strategy_has_the_two_parameters_and_the_baseline_of_the_experiments():
    from gadapt_hpo.strategies import STRATEGIES, get_strategy
    cmaes = get_strategy("cmaes")
    assert cmaes.parameter_names == ("population_size", "sigma_fraction")
    assert cmaes.baseline == dict(population_size=64, sigma_fraction=0.3)
    for p in cmaes.parameters():
        assert p.low <= cmaes.baseline[p.name] <= p.high
    assert {"gadapt", "cmaes"} <= set(STRATEGIES)
    with pytest.raises(ValueError):
        get_strategy("nonexistent")
    with pytest.raises(ValueError):
        Settings(strategy="nonexistent")
    assert Settings.from_dict({k: v for k, v in Settings().to_dict().items() if k != "strategy"}).strategy == "gadapt"  # older studies


def test_cmaes_run_makes_exactly_the_budget_with_and_without_restarts():
    from gadapt_hpo.cmaes_runner import run_cmaes
    problem = get_problem("sphere-5")
    cost = problem.cost_function("shifted", 0)
    for config, budget in ((dict(population_size=64, sigma_fraction=0.3), 400), (dict(population_size=8, sigma_fraction=0.1), 6000)):
        counted = [0]

        def counting(x, cost=cost, counted=counted):
            counted[0] += 1
            return cost(x)
        best = run_cmaes(config, counting, problem.bounds, budget, seed=3)
        assert counted[0] == budget and best >= problem.optimum - 1e-9
    assert best < 1e-6  # the long run with restarts solves the 5-variable Sphere
    with pytest.raises(ValueError):
        run_cmaes(dict(not_a_parameter=1), cost, problem.bounds, 100, seed=1)


def test_cmaes_evaluator_scores_in_parallel_and_serially_the_same():
    settings = Settings(evaluations_per_variable=100, dimensions=(3,), runs_per_problem=2, instances=2, strategy="cmaes",
                        functions=("sphere", "rastrigin"))
    with Evaluator(settings, workers=1) as serial:
        a = serial.evaluate(dict(population_size=16, sigma_fraction=0.3), seed_offset=5)
    with Evaluator(settings, workers=2) as parallel:
        b = parallel.evaluate(dict(population_size=16, sigma_fraction=0.3), seed_offset=5)
    assert a.score == pytest.approx(b.score) and a.failures == 0


def test_scipy_de_strategy_has_the_parameters_and_the_baseline_of_the_experiments():
    from gadapt_hpo.strategies import STRATEGIES, get_strategy
    de = get_strategy("scipy_de")
    assert de.parameter_names == ("popsize", "strategy", "mutation_low", "mutation_high", "recombination")
    assert de.baseline == dict(popsize=1, strategy="best1exp", mutation_low=0.5, mutation_high=1.0, recombination=0.7)
    for p in de.parameters():
        if p.kind == "categorical":
            assert de.baseline[p.name] in p.choices
        else:
            assert p.low <= de.baseline[p.name] <= p.high
    assert set(STRATEGIES) == {"gadapt", "cmaes", "scipy_de", "pygad_random", "pygad_adaptive"}
    assert Settings(strategy="scipy_de").strategy == "scipy_de"
    # the two mutation values are put in ascending order
    assert de.complete(dict(mutation_low=1.2, mutation_high=0.3))["mutation_low"] == 0.3
    with pytest.raises(ValueError):
        de.complete(dict(not_a_parameter=1))


def test_scipy_de_run_never_exceeds_the_budget_and_uses_all_complete_generations():
    from gadapt_hpo.scipy_de_runner import run_scipy_de
    problem = get_problem("sphere-5")
    cost = problem.cost_function("shifted", 0)
    for config, budget in ((dict(), 1000), (dict(popsize=3, strategy="rand1bin", mutation_low=0.7, mutation_high=0.4), 1010)):
        counted = [0]

        def counting(x, cost=cost, counted=counted):
            counted[0] += 1
            return cost(x)
        population = max(5, config.get("popsize", 1) * 5)
        best = run_scipy_de(config, counting, problem.bounds, budget, seed=3)
        assert counted[0] == (budget // population) * population <= budget and best >= problem.optimum - 1e-9
    with pytest.raises(ValueError):
        run_scipy_de(dict(popsize=20), cost, problem.bounds, 100, seed=1)  # the budget is smaller than two generations


def test_full_search_space_has_the_baseline_and_converts_the_earlier_configurations():
    from gadapt_hpo.search_space import (BASELINE_FULL, PARAMETERS_FULL3, active_parameters, complete_full, from_legacy)
    assert set(BASELINE_FULL) == {p.name for p in PARAMETERS_FULL3}
    for p in PARAMETERS_FULL3:  # the baseline is inside every range and choice
        value = BASELINE_FULL[p.name]
        if p.kind == "categorical":
            assert value in p.choices, p.name
        elif value is None:
            assert p.active_if is not None, p.name  # off in the baseline: the parameter is not used
        else:
            assert p.low <= value <= p.high, p.name
    # the full baseline makes GAdapt do the same as the baseline of the earlier spaces
    full, old = gadapt_options(BASELINE_FULL), gadapt_options(BASELINE)
    for name, value in old.items():
        assert {t.strip() for t in str(full[name]).split(",")} == {t.strip() for t in str(value).split(",")}, name
    # an earlier configuration is converted and gives the same operators
    earlier = dict(population_size=30, population_mutation="cost_diversity, parent_diversity, random", candidate_solution_mutation="random",
                   decision_variable_mutation="cost_diversity, random", crossover="uniform, cost_diversity")
    converted = complete_full(earlier)
    assert converted["crossover_type"] == "uniform" and converted["co_cost_diversity"] and not converted["co_columnar"]
    options = gadapt_options(converted)
    assert options["population_mutation"] == "cost_diversity, parent_diversity, random" and options["candidate_solution_mutation"] == "random"
    assert options["decision_variable_mutation"] == "cost_diversity, random" and options["crossover"] == "uniform, cost_diversity"
    assert from_legacy(earlier)["pm_columnar"] is False
    # parameters that do not matter are not active
    names = {p.name for p in active_parameters(converted)}
    assert "crossover_min_probability" in names and "crossover_probability" not in names and "mutation_focus_exploration_probability" not in names
    assert "dv_normal_distribution" not in names and "parent_diversity_sampling" in names and "columnar_diversity_sampling" not in names
    with pytest.raises(ValueError):
        complete_full({"not_a_parameter": 1})
    empty = complete_full(dict(pm_cost_diversity=False, pm_columnar=False, pm_parent_diversity=False, pm_random=False, pm_strict=False))
    assert "population_mutation" in infeasibility(empty)


def test_too_few_mutated_candidate_solutions_is_infeasible():
    assert "below 1.15" in infeasibility(dict(population_size=6, percentage_of_mutation_candidate_solutions=15.3))
    assert infeasibility(dict(population_size=8, percentage_of_mutation_candidate_solutions=15.3)) is None


def test_full2_space_adds_saturation_to_reset_and_widens_three_ranges():
    from gadapt_hpo.search_space import PARAMETERS_FULL, PARAMETERS_FULL2, BASELINE_FULL, active_parameters, complete_full
    old, new = {p.name: p for p in PARAMETERS_FULL}, {p.name: p for p in PARAMETERS_FULL2}
    assert set(new) - set(old) == {"saturation_reset_enabled", "saturation_to_reset"}
    changed = {name for name in old if (old[name].low, old[name].high) != (new[name].low, new[name].high)}
    assert changed == {"population_size", "percentage_of_mutation_decision_variables", "normal_distribution_mutation_max_std_dev"}
    for name in changed:
        assert new[name].low <= old[name].low and new[name].high >= old[name].high
    # off by default (the baseline does not pass the option); on: the option is an integer
    assert "saturation_to_reset" not in gadapt_options(BASELINE_FULL)
    on = complete_full(dict(saturation_reset_enabled=True, saturation_to_reset=40))
    assert gadapt_options(on)["saturation_to_reset"] == 40 and isinstance(gadapt_options(on)["saturation_to_reset"], int)
    assert "saturation_to_reset" in {p.name for p in active_parameters(on, "full2")}
    assert "saturation_to_reset" not in {p.name for p in active_parameters(complete_full({}), "full2")}


def test_full3_space_adds_the_blx_crossover_and_its_alpha():
    from gadapt_hpo.search_space import PARAMETERS_FULL2, PARAMETERS_FULL3, active_parameters, complete_full
    old, new = {p.name: p for p in PARAMETERS_FULL2}, {p.name: p for p in PARAMETERS_FULL3}
    assert set(new) - set(old) == {"crossover_blx_alpha"} and "blx" in new["crossover_type"].choices
    blending = complete_full({})
    assert "crossover_blx_alpha" not in gadapt_options(blending)  # so older gadapt versions still run the other types
    assert "crossover_blx_alpha" not in {p.name for p in active_parameters(blending, "full3")}
    blx = complete_full(dict(crossover_type="blx", crossover_blx_alpha=0.3, co_cost_diversity=True))
    options = gadapt_options(blx)
    assert options["crossover"] == "blx, cost_diversity" and options["crossover_blx_alpha"] == 0.3
    assert "crossover_blx_alpha" in {p.name for p in active_parameters(blx, "full3")}
    # the operator-string form is understood as well
    assert complete_full(dict(crossover="blx", pm_random=True))["crossover_type"] == "blx"
    assert run_gadapt(blx, lambda x: float(sum(v * v for v in x)), [(-5.0, 5.0)] * 5, 600, 1) >= 0.0


def test_full_search_space_configurations_run_gadapt_with_exactly_the_budget():
    import optuna
    from gadapt_hpo.search_space import suggest
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    problem = get_problem("rastrigin-6")
    cost = problem.cost_function("shifted_rotated", 0)
    ran, infeasible = [0], [0]

    def objective(trial):
        config = suggest(trial, "full2")
        if infeasibility(config) is not None:
            infeasible[0] += 1
            return 0.0
        counted = [0]

        def counting(x):
            counted[0] += 1
            return cost(x)
        run_gadapt(config, counting, problem.bounds, 600, seed=trial.number)
        assert counted[0] == 600
        ran[0] += 1
        return 0.0

    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=5))
    study.optimize(objective, n_trials=40)
    assert ran[0] > 20


def test_no_new_candidate_solutions_per_generation_is_infeasible():
    # population 4 with 87.9 % elitism: round(4 x 0.121) = 0 offspring, GAdapt would loop until its timeout
    assert "never finish" in infeasibility(dict(population_size=4, keep_elitism_percentage=87.9, immigration_number=0))
    assert infeasibility(dict(population_size=4, keep_elitism_percentage=50.0, immigration_number=0)) is None


@pytest.mark.parametrize("name", ["pygad_random", "pygad_adaptive"])
def test_pygad_strategies_have_the_baseline_of_the_experiments(name):
    from gadapt_hpo.pygad_runner import pygad_counts
    from gadapt_hpo.strategies import get_strategy
    strategy = get_strategy(name)
    assert Settings(strategy=name).strategy == name
    assert set(strategy.baseline) == set(strategy.parameter_names) | {"k_tournament", "blend_alpha", "crossover_probability"}
    for p in strategy.parameters():
        value = strategy.baseline[p.name]
        assert value in p.choices if p.kind == "categorical" else p.low <= value <= p.high, p.name
    # the experiments: population 64, the best half is the elite and also the parents
    assert pygad_counts(strategy.baseline) == (64, 32, 32)
    assert strategy.baseline["mutation_probability" if name == "pygad_random" else "mutation_probability_low_quality"] in (0.1, 0.6)


def test_pygad_completion_normalizes_inactive_parameters_and_orders_the_adaptive_probabilities():
    from gadapt_hpo.pygad_runner import pygad_complete
    c = pygad_complete(dict(parent_selection="sss", k_tournament=9, crossover_type="uniform", blend_alpha=0.9), "random")
    assert c["k_tournament"] == 3 and c["blend_alpha"] == 0.5
    c = pygad_complete(dict(crossover_type="blend", crossover_probability=0.3, parent_selection="tournament", k_tournament=7), "random")
    assert c["crossover_probability"] == 1.0 and c["k_tournament"] == 7
    c = pygad_complete(dict(mutation_probability_low_quality=0.01, mutation_probability_high_quality=0.2), "adaptive")
    assert (c["mutation_probability_low_quality"], c["mutation_probability_high_quality"]) == (0.2, 0.01)
    with pytest.raises(ValueError):
        pygad_complete(dict(mutation_probability=0.1), "adaptive")


@pytest.mark.parametrize("name", ["pygad_random", "pygad_adaptive"])
def test_pygad_run_stays_within_the_budget_and_is_reproducible(name):
    from gadapt_hpo.strategies import get_strategy
    strategy = get_strategy(name)
    problem = get_problem("sphere-5")
    cost = problem.cost_function("shifted", 0)
    for config, budget in ((dict(population_size=16), 1000),
                           (dict(population_size=12, crossover_type="uniform", crossover_probability=0.5, parent_selection="tournament"), 700),
                           (dict(population_size=10, parent_selection="rank", keep_elitism_percentage=90.0, parents_percentage=100.0), 500)):
        calls = [0]

        def counting(x, calls=calls):
            calls[0] += 1
            return cost(x)
        best = strategy.run(config, counting, problem.bounds, budget, seed=4)
        assert 0 < calls[0] <= budget and best >= problem.optimum - 1e-9
        assert strategy.run(config, cost, problem.bounds, budget, seed=4) == best


def test_full4_space_has_separate_rate_and_selection_parameters():
    import inspect

    from gadapt.ga import GA

    from gadapt_hpo import search_space as sp
    if "population_mutation_rate" not in inspect.signature(GA.__init__).parameters:
        pytest.skip("the rate and selection parameters need gadapt >= 0.6.0")
    options = sp.gadapt_options(sp.BASELINE_V4)
    assert options["population_mutation_rate"] == "cost_diversity, variable_columnar_diversity"
    assert options["population_mutation_selection"] == "parent_diversity"
    assert options["candidate_solution_mutation_rate"] == "variable_columnar_diversity, random"
    assert options["candidate_solution_mutation_selection"] == "variable_columnar_diversity, random"
    assert options["crossover"] == "blending" and options["crossover_probability_method"] == "fixed"
    assert "population_mutation" not in options and "candidate_solution_mutation" not in options
    assert sp.infeasibility(sp.BASELINE_V4) is None
    assert "no operator" in sp.infeasibility({**sp.BASELINE_V4, "csr_columnar": False, "csr_random": False})
    assert "tournament" in sp.infeasibility({**sp.BASELINE_V4, "csr_random": False, "columnar_diversity_sampling": "tournament",
                                             "candidate_solution_mutation_selection": "variable_columnar_diversity"})
    problem = get_problem("sphere-10")
    assert run_gadapt(sp.BASELINE_V4, problem.cost_function("shifted", 0), problem.bounds, 500, 1) >= problem.optimum


def test_full5_space_adds_the_adaptive_step_mutation():
    import inspect

    from gadapt.ga import GA

    from gadapt_hpo import search_space as sp
    # a full4 configuration is the same one in full5, with the flag off
    assert sp.gadapt_options(sp.BASELINE_V5) == sp.gadapt_options(sp.BASELINE_V4)
    alone = {**sp.BASELINE_V5, "dv_columnar": False, "dv_random": False, "dv_adaptive_step": True,
             "adaptive_step_random_probability": 0.1}
    options = sp.gadapt_options(alone)
    assert options["decision_variable_mutation"] == "adaptive_step" and options["adaptive_step_random_probability"] == 0.1
    assert sp.infeasibility(alone) is None
    assert sp.gadapt_options({**alone, "dv_random": True})["decision_variable_mutation"] == "random, adaptive_step"
    names = [p.name for p in sp.active_parameters(sp.complete_v5(alone), "full5")]
    assert "adaptive_step_random_probability" in names and "normal_distribution_mutation_max_std_dev" in names
    assert "normal_distribution_mutation_min_std_dev" not in names
    if "adaptive_step_random_probability" not in inspect.signature(GA.__init__).parameters:
        pytest.skip("adaptive_step needs gadapt >= 0.6.2")
    problem = get_problem("sphere-10")
    assert run_gadapt(alone, problem.cost_function("shifted", 0), problem.bounds, 500, 1) >= problem.optimum


def test_full6_space_requires_a_diversity_mutation_and_suggests_only_the_parameters_that_matter():
    import random

    import optuna

    from gadapt_hpo import search_space as sp
    assert {p.name for p in sp.PARAMETERS_FULL6} == {p.name for p in sp.PARAMETERS_FULL5}
    no_diversity = {**sp.BASELINE_V5, "pmr_cost_diversity": False, "pmr_columnar": False, "pmr_random": True,
                    "population_mutation_selection": "random", "csr_columnar": False, "candidate_solution_mutation_selection": "random",
                    "dv_columnar": False, "dv_random": True}
    assert sp.diversity_violation(no_diversity) is not None and sp.space_violation(no_diversity, "full5") is None
    for change in (dict(pmr_cost_diversity=True), dict(pmr_columnar=True), dict(population_mutation_selection="parent_diversity, random"),
                   dict(csr_columnar=True), dict(candidate_solution_mutation_selection="variable_columnar_diversity"),
                   dict(dv_columnar=True), dict(dv_cost_diversity=True), dict(dv_adaptive_step=True)):
        assert sp.diversity_violation({**no_diversity, **change}) is None, change
    assert sp.diversity_violation(sp.BASELINE_V5) is None
    # adaptive_step on its own: the other mutators of the decision variables are not suggested, and off
    adaptive = {"dv_adaptive_step": True, "adaptive_step_random_probability": 0.1}
    assert sp.gadapt_options(adaptive)["decision_variable_mutation"] == "adaptive_step"
    # the parameters of every sampled configuration are the active ones of its completion (none is suggested that does not matter)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=3))
    for _ in range(400):
        trial = study.ask()
        config = sp.suggest(trial, "full6")
        study.tell(trial, 0.0)
        c = sp.complete_v5(config)
        assert set(config) == {p.name for p in sp.active_parameters(c, "full6")}
        if config["dv_adaptive_step"]:
            assert not any(k in config for k in sp.DV_FLAGS_WITHOUT_ADAPTIVE_STEP)
            assert "normal_distribution_mutation_min_std_dev" not in config
        if not (config["csr_random"] or config["csr_strict"]):
            assert "percentage_of_mutation_decision_variables" not in config
        assert config.get("parent_diversity_sampling") != "random" and config.get("columnar_diversity_sampling") != "random"
        if not (config["co_columnar"] or config["co_cost_diversity"]):
            assert "co_fixed" not in config and "crossover_probability" in config
        options = sp.gadapt_options(config)
        if config["dv_adaptive_step"]:
            assert options["decision_variable_mutation"] == "adaptive_step"


def test_target_scoring_ranks_faster_solvers_lower_and_works_for_every_strategy():
    import dataclasses
    from gadapt_hpo.evaluation import TargetRecorder, target_gap
    from gadapt_hpo.settings import Settings

    assert target_gap(1e-3, None, 1000) == 1e-3  # not solved: the gap
    assert target_gap(0.0, 100, 1000) == pytest.approx(1e-9)  # solved after 10 % of the budget: one order of magnitude lower
    assert target_gap(0.0, None, 1000) == pytest.approx(GAP_FLOOR)  # solved, never seen: at the end of the budget
    recorder = TargetRecorder(lambda x: x, optimum=0.0)
    for x in (5.0, 1.0, 1e-9, 1e-12):
        recorder(x)
    assert recorder.calls == 4 and recorder.hit == 3
    problem = get_problem("sphere-5")
    recorder = TargetRecorder(problem.cost_function("shifted", 0), problem.optimum)
    best = run_gadapt(BASELINE, recorder, problem.bounds, 5000, seed=1)  # GAdapt deep-copies its options: the calls are still counted
    assert 0 < recorder.calls <= 5000 + 2 and (recorder.hit is not None) == (best - problem.optimum <= GAP_FLOOR)
    with pytest.raises(ValueError):
        Settings(scoring="nonsense")
    assert Settings.from_dict({k: v for k, v in Settings().to_dict().items() if k != "scoring"}).scoring == "gap"  # older studies

    gap_settings = Settings(dimensions=(2,), functions=("sphere",), runs_per_problem=2, instances=1, evaluations_per_variable=2000,
                            strategy="cmaes")
    target_settings = dataclasses.replace(gap_settings, scoring="target")
    with Evaluator(gap_settings) as evaluator:
        gap_score = evaluator.evaluate({}).score
    with Evaluator(target_settings) as evaluator:
        target = evaluator.evaluate({})
    assert gap_score == pytest.approx(np.log10(GAP_FLOOR))  # sphere in 2 variables is always solved
    assert target.score < gap_score and target.failures == 0


def test_area_scoring_ranks_solvers_by_the_area_under_the_convergence_curve():
    import dataclasses
    from gadapt_hpo.evaluation import TargetRecorder, area_gap, convergence_area
    from gadapt_hpo.settings import Settings

    budget = 1000
    # a run that drops straight from above 1e2 to 1e-8 after t evaluations: A = t / B, the fixed-target score
    assert convergence_area([(1, 2.0), (200, -8.0)], budget) == pytest.approx(0.2)
    # steady from 1e2 to 1e-8 over the first 30 % against stuck above 1e2 until 19 %, then 1e-8 at 20 %: the steady run has the smaller area
    steady = [(1 + 30 * i, 2.0 - i) for i in range(11)]
    late = [(1, 3.0), (190, 1.0), (200, -8.0)]
    late = [(c, min(level, 2.0)) for c, level in late]
    assert convergence_area(steady, budget) < convergence_area(late, budget)
    assert convergence_area(steady, budget) == pytest.approx(sum(1 + 30 * i for i in range(1, 11)) / (10 * budget))
    # solved at the first evaluation: the smallest area, 1 / B
    assert convergence_area([(1, -8.0)], budget) == pytest.approx(1 / budget)
    # a run reported as solved whose curve does not end at 1e-8: it reaches it at the end of the budget
    assert convergence_area([(1, 2.0)], budget) == pytest.approx(1.0)
    # not solved: the final gap, whatever the speed
    assert area_gap(1e-3, steady, budget) == 1e-3
    assert area_gap(0.0, [(1, 2.0), (200, -8.0)], budget) == pytest.approx(GAP_FLOOR * 0.2)

    recorder = TargetRecorder(lambda x: x, optimum=0.0)
    for x in (1e5, 50.0, 60.0, 1e-3, 1e-9, 1e-12):
        recorder(x)
    assert recorder.hit == 5
    assert recorder.curve == [(1, 2.0), (2, pytest.approx(np.log10(50.0))), (4, pytest.approx(-3.0)), (5, -8.0)]

    settings = Settings(dimensions=(2,), functions=("sphere",), runs_per_problem=2, instances=1, evaluations_per_variable=2000,
                        strategy="cmaes")
    with Evaluator(dataclasses.replace(settings, scoring="target")) as evaluator:
        target = evaluator.evaluate({})
    with Evaluator(dataclasses.replace(settings, scoring="area")) as evaluator:
        area = evaluator.evaluate({})
    # the same runs: the area of a run is at most its time to 1e-8, so the area score is at most the fixed-target one
    assert area.failures == 0 and np.log10(GAP_FLOOR) - 4 < area.score <= target.score


def test_vectorized_blend_crossover_gives_exactly_the_offspring_of_the_experiments_copy():
    from gadapt_hpo import pygad_plugins as pp

    class Instance:
        pass

    for case in range(50):
        rng = np.random.default_rng(case)
        n, m = int(rng.integers(2, 30)), int(rng.integers(1, 20))
        instance = Instance()
        instance.gene_space = [{"low": -5.0, "high": 5.0 + i} for i in range(n)]
        instance.blend_alpha = float(rng.uniform(0, 1.5))
        parents = rng.uniform(-8, 8, (int(rng.integers(2, 12)), n))
        parents[1] = parents[0]  # equal parents: the offspring is the parent
        np.random.seed(case)
        fast, after_fast = pp.blend_crossover_pygad(parents, (m, n), instance), np.random.random()
        np.random.seed(case)
        reference, after_reference = pp.blend_crossover_pygad_reference(parents, (m, n), instance), np.random.random()
        assert np.array_equal(fast, reference) and after_fast == after_reference


def test_native_pygad_space_has_only_the_crossovers_of_pygad():
    import optuna

    from gadapt_hpo.strategies import get_strategy
    for name in ("pygad_random", "pygad_adaptive"):
        strategy = get_strategy(name)
        names = {p.name for p in strategy.parameters("native")}
        assert "blend_alpha" not in names and "crossover_probability" in names
        assert "blend" not in next(p for p in strategy.parameters("native") if p.name == "crossover_type").choices
        baseline = strategy.start_configuration(strategy.baseline_for("native"), "native")
        assert baseline["crossover_type"] == "single_point" and "blend_alpha" not in baseline and "k_tournament" not in baseline
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1))
        for _ in range(100):
            trial = study.ask()
            config = strategy.suggest(trial, "native")
            study.tell(trial, 0.0)
            assert config["crossover_type"] != "blend"
        problem = get_problem("sphere-10")
        assert strategy.run(baseline, problem.cost_function("shifted", 0), problem.bounds, 500, 1) >= problem.optimum


def test_diversity_spaces_use_exactly_their_diversity_rules():
    import optuna

    from gadapt_hpo import search_space as sp
    from gadapt_hpo.strategies import get_strategy

    def rules(options: dict) -> set[str]:
        tokens = lambda option: {t.strip() for t in str(options[option]).split(",")}
        found = set()
        found |= {"pmr_cost"} if "cost_diversity" in tokens("population_mutation_rate") else set()
        found |= {"pmr_columnar"} if "variable_columnar_diversity" in tokens("population_mutation_rate") else set()
        found |= {"parent_selection"} if "parent_diversity" in tokens("population_mutation_selection") else set()
        found |= {"csr_columnar"} if "variable_columnar_diversity" in tokens("candidate_solution_mutation_rate") else set()
        found |= {"columnar_selection"} if "variable_columnar_diversity" in tokens("candidate_solution_mutation_selection") else set()
        found |= {"dv_columnar"} if "variable_columnar_diversity" in tokens("decision_variable_mutation") else set()
        found |= {"dv_cost"} if "cost_diversity" in tokens("decision_variable_mutation") else set()
        return found

    expected = {"div-none": set(), "div-none+as": set(), "div-all": set(sp.DIVERSITY_RULES),
                **{f"div-only-{r}{s}": {r} for r in sp.DIVERSITY_RULES for s in ("", "+as")}}
    assert set(sp.DIVERSITY_SPACES) == set(expected)
    strategy = get_strategy("gadapt")
    for space, wanted in expected.items():
        assert sp.is_full_space(space) and sp.space_violation({}, space) is None
        # the baseline a new study starts with is a configuration of the space, and GAdapt accepts it
        start = strategy.start_configuration(strategy.baseline_for(space), space)
        assert rules(sp.gadapt_options(start)) == wanted and sp.infeasibility(start) is None, space
        assert all(start[p.name] in p.choices for p in sp.DIVERSITY_SPACES[space] if p.kind == "categorical" and p.name in start), space
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=5))
        adaptive_seen = False
        for _ in range(60):
            trial = study.ask()
            config = strategy.suggest(trial, space)
            study.tell(trial, 0.0)
            options = sp.gadapt_options(config)
            assert rules(options) == wanted, (space, options)
            assert options["crossover_probability_method"] == "fixed", space
            adaptive = "adaptive_step" in options["decision_variable_mutation"]
            assert not adaptive or space.endswith("+as"), space
            adaptive_seen |= adaptive
            # what a study enqueues for the configuration is the configuration itself
            assert strategy.start_configuration(config, space) == config, space
        assert adaptive_seen == (space.endswith("+as") and not space.startswith("div-only-dv_")), space


def test_full7_space_adds_the_adaptive_step_options_of_gadapt_067_only_with_adaptive_step():
    import optuna
    import gadapt_hpo.search_space as sp
    # a full6 configuration is the same one in full7: the new options are not passed
    alone = {**sp.BASELINE_V5, "dv_columnar": False, "dv_random": False, "dv_adaptive_step": True}
    assert sp.gadapt_options(alone) == sp.gadapt_options({**alone, "as_diversity_target": False, "csm_adaptive_step": False})
    assert "adaptive_step_min_success_rate" not in sp.gadapt_options(alone)
    on = sp.gadapt_options({**alone, "candidate_solution_mutation_selection": "random", "as_diversity_target": True,
                            "adaptive_step_min_success_rate": 0.05, "csm_adaptive_step": True})
    assert on["adaptive_step_min_success_rate"] == 0.05
    assert on["candidate_solution_mutation_selection"] == "random, adaptive_step"
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=3))
    seen = set()
    for _ in range(200):
        trial = study.ask()
        config = sp.suggest(trial, "full7")
        study.tell(trial, 0.0)
        new = {"as_diversity_target", "adaptive_step_min_success_rate", "csm_adaptive_step"} & set(config)
        assert config["dv_adaptive_step"] or not new  # only with adaptive_step
        assert set(config) == {p.name for p in sp.active_parameters(sp.complete_v5(config), "full7")}
        seen |= new
    assert seen == {"as_diversity_target", "adaptive_step_min_success_rate", "csm_adaptive_step"}


def test_full7_baseline_has_every_parameter_of_the_space():
    import gadapt_hpo.search_space as sp
    from gadapt_hpo.strategies import STRATEGIES
    baseline = STRATEGIES["gadapt"].baseline_for("full7")
    assert {p.name for p in sp.PARAMETERS_FULL7} <= set(baseline)
    assert sp.gadapt_options(baseline) == sp.gadapt_options(sp.BASELINE_V5)


def test_as3_space_requires_the_three_adaptive_steps_and_no_diversity_rule():
    import optuna
    import gadapt_hpo.search_space as sp
    from gadapt_hpo.reporting import format_config
    from gadapt_hpo.strategies import STRATEGIES
    names = {p.name for p in sp.PARAMETERS_AS3}
    baseline = STRATEGIES["gadapt"].baseline_for("as3")
    assert names <= set(baseline) and sp.space_violation(baseline, "as3") is None and sp.infeasibility(baseline) is None
    options = sp.gadapt_options(baseline)
    assert options["candidate_solution_mutation_rate"] == options["decision_variable_mutation"] == "adaptive_step"
    assert options["candidate_solution_mutation_selection"] == "random, adaptive_step"
    # each of the three is required, and a limit the rate can vary under; a configuration without any diversity rule is allowed
    for change in (dict(csr_adaptive_step=False, csr_random=True), dict(candidate_solution_mutation_selection="random"),
                   dict(dv_adaptive_step=False, dv_random=True), dict(percentage_of_mutation_decision_variables=5.0)):
        assert sp.space_violation({**baseline, **change}, "as3")
    no_diversity = dict(pmr_cost_diversity=False, pmr_columnar=False, pmr_random=True, population_mutation_selection="random")
    assert sp.space_violation({**baseline, **no_diversity}, "as3") is None
    # the new options are passed only when they are on, so the configurations of the other spaces run with earlier releases
    old = {**sp.BASELINE_V5, "dv_columnar": False, "dv_random": False, "dv_adaptive_step": True}
    assert sp.gadapt_options(old) == sp.gadapt_options({**old, **sp.AS3_BASELINE_ONLY})
    assert "adaptive_step" not in sp.gadapt_options(old)["candidate_solution_mutation_rate"]
    target = {**baseline, "as_diversity_target": True}
    assert "adaptive_step_diversity_lookback" not in sp.gadapt_options(target)
    assert sp.gadapt_options({**target, "as_diversity_lookback": True})["adaptive_step_diversity_lookback"] == 50
    assert "csr_adaptive_step" in format_config(old, "gadapt", "as3")  # an extra of an earlier space can be the best validated one
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=7))
    seen = set()
    for _ in range(300):
        trial = study.ask()
        config = sp.suggest(trial, "as3")
        study.tell(trial, 0.0)
        seen |= set(config)
        assert sp.space_violation(config, "as3") is None
        assert set(config) == {p.name for p in sp.active_parameters(sp.complete_v5(config), "as3")}
        options = sp.gadapt_options(config)
        for option in ("candidate_solution_mutation_rate", "candidate_solution_mutation_selection", "decision_variable_mutation"):
            assert options[option].split(", ").count("adaptive_step") == 1
    assert seen == names


def test_full8_space_adds_the_options_of_gadapt_0610():
    import optuna
    import gadapt_hpo.search_space as sp
    from gadapt_hpo.strategies import STRATEGIES
    strategy = STRATEGIES["gadapt"]
    baseline = strategy.baseline_for("full8")
    assert {p.name for p in sp.PARAMETERS_FULL8} <= set(baseline)
    # a full7 configuration is the same one in full8: the new options are not passed
    assert sp.gadapt_options(baseline) == sp.gadapt_options(sp.BASELINE_V5)
    assert "learned_coordinates_probability" not in sp.gadapt_options(baseline)
    on = sp.gadapt_options({**baseline, "learned_coordinates": True, "learned_coordinates_probability": 0.7, "csr_adaptive_step": True,
                            "crossover_type": "arithmetic"})
    assert on["learned_coordinates_probability"] == 0.7 and on["crossover"] == "arithmetic"
    assert on["candidate_solution_mutation_rate"] == "variable_columnar_diversity, random, adaptive_step"
    only = {**baseline, "csr_columnar": False, "csr_random": False, "csr_adaptive_step": True}
    assert sp.infeasibility(only) is None and sp.gadapt_options(only)["candidate_solution_mutation_rate"] == "adaptive_step"
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=4))
    probability = {"co_columnar", "co_cost_diversity", "co_fixed", "crossover_probability", "crossover_min_probability",
                   "crossover_max_probability"}
    seen = set()
    for _ in range(200):
        trial = study.ask()
        config = sp.suggest(trial, "full8")
        study.tell(trial, 0.0)
        assert ("learned_coordinates_probability" in config) == config["learned_coordinates"]
        assert config["crossover_type"] != "arithmetic" or not probability & set(config)
        assert set(strategy.start_configuration(config, "full8")) == set(config)  # (the ends of the probability are put in order)
        seen |= {config["crossover_type"], config["learned_coordinates"], config["csr_adaptive_step"]}
    assert {"arithmetic", "blx", True, False} <= seen


def test_dvdiv_pd_space_requires_its_three_diversity_rules_and_no_adaptive_step():
    import optuna
    import gadapt_hpo.search_space as sp
    from gadapt_hpo.strategies import STRATEGIES
    baseline = STRATEGIES["gadapt"].baseline_for("dvdiv-pd")
    assert sp.space_violation(baseline, "dvdiv-pd") is None
    assert sp.space_violation({**baseline, "dv_columnar": False, "dv_cost_diversity": False, "dv_random": True}, "dvdiv-pd")
    assert sp.space_violation({**baseline, "population_mutation_selection": "random"}, "dvdiv-pd")
    assert sp.space_violation({**baseline, "pmr_cost_diversity": False, "pmr_columnar": False, "pmr_random": True}, "dvdiv-pd")
    assert sp.space_violation({**baseline, "pmr_columnar": False, "pmr_random": True, "pmr_strict": True}, "dvdiv-pd") is None
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=5))
    for _ in range(200):
        trial = study.ask()
        config = sp.suggest(trial, "dvdiv-pd")
        study.tell(trial, 0.0)
        assert config["dv_adaptive_step"] is False and "parent_diversity" in config["population_mutation_selection"]
        assert set(config) == {p.name for p in sp.active_parameters(sp.complete_v5(config), "dvdiv-pd")}


def test_full6_noas_space_rejects_adaptive_step_and_configurations_without_a_diversity_rule():
    import optuna
    from gadapt_hpo import search_space as sp
    from gadapt_hpo.strategies import STRATEGIES
    baseline = STRATEGIES["gadapt"].baseline_for("full6-noas")
    assert sp.space_violation(baseline, "full6-noas") is None
    assert sp.space_violation({**baseline, "dv_adaptive_step": True, "dv_columnar": False, "dv_cost_diversity": False,
                               "dv_random": False, "adaptive_step_random_probability": 0.1}, "full6-noas")
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=3))
    for _ in range(100):
        trial = study.ask()
        config = sp.suggest(trial, "full6-noas")
        assert not sp.complete_v5(config)["dv_adaptive_step"]
        assert set(config) == {p.name for p in sp.active_parameters(sp.complete_v5(config), "full6-noas")}
        study.tell(trial, 0.0)


def test_extra_nonseparable_functions_have_their_optimum_at_x_base_and_are_not_defaults():
    from gadapt_hpo.benchmarks.registry import EXTRA_BENCHMARKS
    assert not set(EXTRA_BENCHMARKS) & set(BENCHMARKS)
    rng = np.random.default_rng(0)
    for key, b in EXTRA_BENCHMARKS.items():
        p = get_problem(f"{key}-20")
        assert b.function([b.x_base] * 20) == pytest.approx(p.optimum, abs=1e-12), key
        low, high = b.scalable_bounds
        assert all(b.function(rng.uniform(low, high, 20)) > p.optimum for _ in range(20)), key
        shifted = p.cost_function("shifted", 1)
        assert shifted(shifted.shift) == pytest.approx(p.optimum, abs=1e-12), key
        assert all(low <= v <= high for v in shifted.shift), key


def test_full7_pair_space_always_has_adaptive_step_and_cost_diversity_and_nothing_else():
    import optuna
    from gadapt_hpo import search_space as sp
    from gadapt_hpo.strategies import STRATEGIES
    from gadapt_hpo.search_space import gadapt_options
    baseline = STRATEGIES["gadapt"].baseline_for("full7-pair")
    assert sp.space_violation(baseline, "full7-pair") is None
    assert sp.space_violation({**baseline, "dv_cost_diversity": False}, "full7-pair")
    assert sp.space_violation({**baseline, "dv_random": True}, "full7-pair")
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=5))
    for _ in range(100):
        trial = study.ask()
        config = sp.suggest(trial, "full7-pair")
        assert sp.space_violation(config, "full7-pair") is None
        assert gadapt_options(sp.complete_v5(config))["decision_variable_mutation"] == "cost_diversity, adaptive_step"
        assert "normal_distribution_mutation_min_std_dev" in config
        assert set(config) == {p.name for p in sp.active_parameters(sp.complete_v5(config), "full7-pair")}
        study.tell(trial, 0.0)


def test_bbob_functions_have_the_optimum_of_their_instance_and_are_scored_with_it(tmp_path, monkeypatch):
    pytest.importorskip("cocoex")
    from gadapt_hpo.benchmarks import bbob
    from gadapt_hpo.evaluation import _task

    monkeypatch.chdir(tmp_path)
    problem = get_problem("bbob_f10-20")
    first, second = problem.cost_function("none", 0), problem.cost_function("none", 1)
    assert first.optimum != second.optimum and problem.optimum_of(first) == first.optimum
    for f in (first, second):
        f._problem._best_parameter("print")  # writes the optimum to ._bbob_problem_best_parameter.txt in the working directory
        x = np.loadtxt("._bbob_problem_best_parameter.txt")
        assert f(x) == pytest.approx(f.optimum, abs=1e-8)
    assert "bbob_f10" not in {p.benchmark.key for p in problems_for(Settings())}
    settings = Settings(functions=("bbob_f10",), dimensions=(5,), evaluations_per_variable=100, function_transform="none", scoring="area")
    for run in range(2):
        name, gap, error = _task((BASELINE, settings, "bbob_f10-5", 0, run, 0))
        assert error is None and gap > 0
    with pytest.raises(ValueError):
        problems_for(Settings(functions=("bbob_f10",), dimensions=(7,)))
    assert set(bbob.ROTATED) < set(range(6, 25))


def test_the_rotated_bbob_functions_are_the_ones_whose_variables_all_interact():
    pytest.importorskip("cocoex")
    from gadapt_hpo.benchmarks import bbob
    n, rng = 5, np.random.default_rng(0)
    for function in bbob.NAMES:
        f = bbob.make_bbob_function(function, n, 0)
        hit = set()
        for _ in range(30):
            x, d = rng.uniform(-3.5, 3.5, n), rng.uniform(0.5, 1.2, n)
            f0, single = f(x), [f(x + d * (np.arange(n) == i)) for i in range(n)]
            for i in range(n):
                for j in range(i):
                    both = f(x + d * ((np.arange(n) == i) | (np.arange(n) == j)))
                    if abs(both - single[i] - single[j] + f0) > 1e-7 * max(1.0, abs(f0), abs(single[i]), abs(single[j])):
                        hit.add((i, j))
        assert (len(hit) == n * (n - 1) // 2) == (function in bbob.ROTATED), function


def test_the_bbob_study_of_the_runner_uses_the_rotated_functions():
    import json
    import campaign
    from gadapt_hpo.benchmarks import bbob
    from gadapt_hpo.strategies import get_strategy
    assert campaign.BBOB_GROUP[2] == [f"bbob_f{i}" for i in bbob.ROTATED]
    assert all(g[0] != "bbob_rotated" for g in campaign.GROUPS)
    entry = json.loads((campaign.ROOT / "campaign_20d_2000.json").read_text())["gadapt_bbob"]["bbob_rotated"]
    for config in [*entry["warm_starts"], *entry["extras"].values()]:
        start = get_strategy("gadapt").start_configuration(config, "full6")
        assert set(start) <= set(config) and infeasibility(start) is None  # (inactive parameters are dropped)


def test_the_as3_bbob_study_warm_starts_have_the_three_adaptive_steps():
    import json
    import campaign
    import gadapt_hpo.search_space as sp
    from gadapt_hpo.strategies import get_strategy
    assert campaign.STRATEGIES["gadapt_bbob_as3"][2] == "as3" and campaign.VENDORS["gadapt_bbob_as3"][1] == "gadapt-0.6.9"
    entry = json.loads((campaign.ROOT / "campaign_20d_2000.json").read_text())["gadapt_bbob_as3"]["bbob_rotated"]
    ranges = {p.name: p for p in sp.PARAMETERS_AS3}
    for config in entry["warm_starts"]:
        start = get_strategy("gadapt").start_configuration(config, "as3")
        assert sp.space_violation(start, "as3") is None and infeasibility(start) is None
        for name, value in start.items():
            p = ranges[name]
            assert value in p.choices if p.kind == "categorical" else p.low <= value <= p.high, name
    for config in entry["extras"].values():
        assert infeasibility(config) is None


def test_full7_0611_space_uses_the_number_of_mutation_candidate_solutions_and_one_reference_of_the_rate():
    import optuna
    from gadapt_hpo import search_space as sp
    from gadapt_hpo.strategies import STRATEGIES
    baseline = STRATEGIES["gadapt"].baseline_for("full7-0611")
    assert baseline["number_of_mutation_candidate_solutions"] == 8  # what GAdapt makes of the defaults (32, 50 %, 50 %)
    assert sp.space_violation(baseline, "full7-0611") is None
    # the baseline names every parameter of the space, so the report can mark the values that differ from it
    assert {p.name for p in STRATEGIES["gadapt"].parameters("full7-0611")} <= set(baseline)
    from gadapt_hpo.reporting import format_config
    lookback = {**baseline, "pmr_cost_diversity": True, "pmr_lookback": True, "population_mutation_rate_diversity_lookback": 20}
    import re
    assert re.search(r"population_mutation_rate_diversity_lookback +=  ?20$", format_config(lookback, "gadapt", "full7-0611"), re.M)
    # above the kept candidate solutions minus the immigration only with the lookback
    too_many = {**baseline, "number_of_mutation_candidate_solutions": 17}
    assert sp.space_violation(too_many, "full7-0611")
    assert sp.space_violation({**too_many, "pmr_lookback": True}, "full7-0611") is None
    # a configuration of another space keeps its number of mutation candidate solutions
    old = {**sp.BASELINE_V5, "population_size": 14, "keep_elitism_percentage": 28.3, "percentage_of_mutation_candidate_solutions": 64.0}
    start = STRATEGIES["gadapt"].start_configuration(old, "full7-0611")
    assert "percentage_of_mutation_candidate_solutions" not in start
    assert start["number_of_mutation_candidate_solutions"] == sp.mutation_candidates_from_percentage(old) == 3
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=11))
    seen = set()
    for _ in range(300):
        trial = study.ask()
        config = sp.suggest(trial, "full7-0611")
        c = sp.complete_v5(config)
        options = gadapt_options(c)
        assert "percentage_of_mutation_candidate_solutions" not in options
        assert options["number_of_mutation_candidate_solutions"] == config["number_of_mutation_candidate_solutions"]
        lookback = "population_mutation_rate_diversity_lookback" in options
        decades = "population_mutation_rate_cost_decades" in options
        assert not (lookback and decades)
        assert not lookback or c["pmr_cost_diversity"] or c["pmr_columnar"]
        assert not decades or c["pmr_cost_diversity"]
        seen.add((lookback, decades))
        assert set(config) == {p.name for p in sp.active_parameters(c, "full7-0611")}
        study.tell(trial, 0.0)
    assert seen == {(False, False), (True, False), (False, True)}


def test_full7_0611_options_are_accepted_by_gadapt_0611_with_the_number_it_makes_of_the_percentage():
    import json
    import subprocess
    import sys
    from pathlib import Path
    import optuna
    from gadapt_hpo import search_space as sp
    root = Path(__file__).resolve().parent.parent
    vendor = root / "vendor" / "gadapt-0.6.11"
    if not vendor.exists():
        pytest.skip("gadapt 0.6.11 is not vendored")
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=3))
    runs, percentages = [], []
    while len(runs) < 12:
        trial = study.ask()
        config = sp.suggest(trial, "full7-0611")
        study.tell(trial, 0.0)
        if sp.space_violation(config, "full7-0611") is None and sp.infeasibility(config) is None:
            runs.append(gadapt_options(sp.complete_v5(config)))
    for population_size, keep, immigration, percentage in ((14, 28.3, 0, 64.0), (11, 89.1, 0, 93.2), (254, 76.3, 3, 5.8), (32, 50.0, 0, 100.0)):
        config = {**sp.BASELINE_V5, "population_size": population_size, "keep_elitism_percentage": keep, "immigration_number": immigration,
                  "percentage_of_mutation_candidate_solutions": percentage}
        percentages.append((gadapt_options(sp.complete_v5(config)), sp.mutation_candidates_from_percentage(config)))
    script = """
import json, sys
from gadapt.ga import GA
from gadapt.ga_model.ga_options import GAOptions
runs, percentages = json.loads(sys.stdin.read())
def ga(options):
    g = GA(cost_function=lambda x: sum(v * v for v in x), exit_check="evaluations", max_evaluations=300, **options)
    for _ in range(20):
        g.add(-5.0, 5.0)
    return g
for options in runs:
    r = ga(options).execute()
    assert r.success, (r.message, options)
print(json.dumps([GAOptions(ga(options)).number_of_mutation_candidate_solutions for options, _ in percentages]))
"""
    env = {**__import__("os").environ, "PYTHONPATH": str(vendor), "PYTHONWARNINGS": "ignore"}
    out = subprocess.run([sys.executable, "-c", script], input=json.dumps([runs, percentages]), capture_output=True, text=True,
                         env=env, cwd=root, timeout=600)
    assert out.returncode == 0, out.stderr[-3000:]
    assert json.loads(out.stdout.strip().splitlines()[-1]) == [number for _, number in percentages]


def test_full7_0612_space_requires_same_parents_and_passes_the_tolerance_only_when_it_is_not_the_default():
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path
    import optuna
    from gadapt_hpo import search_space as sp
    from gadapt_hpo.strategies import STRATEGIES
    strategy = STRATEGIES["gadapt"]
    baseline = strategy.baseline_for("full7-0612")
    assert sp.space_violation(baseline, "full7-0612") is None
    assert {p.name for p in strategy.parameters("full7-0612")} <= set(baseline)
    assert sp.space_violation({**baseline, "population_mutation_selection": "random"}, "full7-0612")
    assert "same_parents_tolerance" not in gadapt_options(sp.complete_v5(baseline))
    assert gadapt_options(sp.complete_v5({**baseline, "same_parents_tolerance": 1e-3}))["same_parents_tolerance"] == 1e-3
    # a configuration of an earlier space keeps the default
    assert sp.complete_v5(sp.BASELINE_V5)["same_parents_tolerance"] == 5e-9
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=5))
    runs = []
    for _ in range(200):
        trial = study.ask()
        config = sp.suggest(trial, "full7-0612")
        study.tell(trial, 0.0)
        c = sp.complete_v5(config)
        assert "same_parents" in c["population_mutation_selection"]
        if sp.space_violation(config, "full7-0612") is None and sp.infeasibility(config) is None and len(runs) < 40:
            runs.append(gadapt_options(c))
    root = Path(__file__).resolve().parent.parent
    vendor = root / "vendor" / "gadapt-0.6.12"
    if not vendor.exists():
        pytest.skip("gadapt 0.6.12 is not vendored")
    script = ("import json,sys\nfrom gadapt.ga import GA\nbad=[]\n"
              "for o in json.load(sys.stdin):\n"
              "    try:\n"
              "        ga = GA(cost_function=lambda a: sum(v * v for v in a), exit_check='evaluations', max_evaluations=300, **o)\n"
              "        for i in range(20): ga.add(-5.0, 5.0)\n"
              "        r = ga.execute()\n"
              "        assert r.success, r.messages\n"
              "    except Exception as e:\n"
              "        bad.append(f'{type(e).__name__}: {e}')\n"
              "print(json.dumps(bad[:3]))\n")
    done = subprocess.run([sys.executable, "-c", script], input=json.dumps(runs), capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(vendor)}, timeout=600)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1]) == []


def test_full8_0613_space_always_uses_the_directional_diversity():
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path
    import optuna
    from gadapt_hpo import search_space as sp
    from gadapt_hpo.strategies import STRATEGIES
    strategy = STRATEGIES["gadapt"]
    baseline = strategy.baseline_for("full8-0613")
    assert sp.space_violation(baseline, "full8-0613") is None
    assert sp.space_violation({**baseline, "directional_diversity_probability": 0.0}, "full8-0613")
    assert gadapt_options(sp.complete_v5(baseline))["directional_diversity_probability"] == 1.0
    assert "directional_diversity_probability" not in gadapt_options(sp.complete_v5(sp.BASELINE_V5))
    enqueued = strategy.start_configuration(baseline, "full8-0613")
    assert enqueued["directional_diversity_probability"] == 1.0 and enqueued["population_size"] == 100
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=5))
    runs = []
    for _ in range(300):
        trial = study.ask()
        config = sp.suggest(trial, "full8-0613")
        study.tell(trial, 0.0)
        c = sp.complete_v5(config)
        assert c["directional_diversity_probability"] > 0
        if sp.space_violation(config, "full8-0613") is None and sp.infeasibility(config) is None and len(runs) < 60:
            runs.append(gadapt_options(c))
    root = Path(__file__).resolve().parent.parent
    vendor = root / "vendor" / "gadapt-0.6.13"
    if not vendor.exists():
        pytest.skip("gadapt 0.6.13 is not vendored")
    script = ("import json,sys\nfrom gadapt.ga import GA\nbad=[]\n"
              "for o in json.load(sys.stdin):\n"
              "    try:\n"
              "        ga = GA(cost_function=lambda a: sum(v * v for v in a), exit_check='evaluations', max_evaluations=1500, **o)\n"
              "        for i in range(20): ga.add(-5.0, 5.0)\n"
              "        r = ga.execute()\n"
              "        assert r.success, r.messages\n"
              "    except Exception as e:\n"
              "        bad.append(f'{type(e).__name__}: {e}')\n"
              "print(json.dumps(bad[:3]))\n")
    done = subprocess.run([sys.executable, "-c", script], input=json.dumps(runs), capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(vendor)}, timeout=900)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1]) == []
