"""
The two PyGAD operators of the gadapt_experiments project, copied unchanged from research_experiments/plugins/pygad/
(pygad_blending_crossover.py and pygad_roulette_wheel_selection.py), so that the PyGAD runs of this project are the same as there. The
blending crossover that PyGAD calls is a vectorized version that gives exactly the same offspring as the copy (blend_crossover_pygad_reference).
"""
import numpy as np

def _get_per_gene(arr_or_scalar, n):
    if arr_or_scalar is None:
        return [None] * n
    if np.isscalar(arr_or_scalar):
        return [arr_or_scalar] * n
    if len(arr_or_scalar) != n:
        raise ValueError(f"Expected {n} step values, got {len(arr_or_scalar)}.")
    return list(arr_or_scalar)

def _extract_bounds_and_steps_from_gene_space(ga_instance, n_genes):
    lows  = [None] * n_genes
    highs = [None] * n_genes
    steps = [None] * n_genes

    gs = getattr(ga_instance, "gene_space", None)
    if gs is None:
        return lows, highs, steps

    # PyGAD allows per-gene gene_space (list); we only use dict entries with low/high/step
    if isinstance(gs, list) and len(gs) == n_genes:
        for i, spec in enumerate(gs):
            if isinstance(spec, dict):
                lows[i]  = spec.get("low",  lows[i])
                highs[i] = spec.get("high", highs[i])
                steps[i] = spec.get("step", steps[i])
    elif isinstance(gs, dict):
        # same dict applied to all genes
        for i in range(n_genes):
            lows[i]  = gs.get("low",  lows[i])
            highs[i] = gs.get("high", highs[i])
            steps[i] = gs.get("step", steps[i])

    return lows, highs, steps

def _snap_to_step(x, step, base=None):
    if step is None or step == 0:
        return x
    if base is None:
        base = 0.0
    return base + round((x - base) / step) * step

def blend_crossover_pygad(parents, offspring_size, ga_instance):
    """
    The blending crossover below (blend_crossover_pygad_reference, the copy of the experiments), computed for all the offspring at once
    when no gene has a step. It gives exactly the same offspring: the legacy NumPy generator draws uniform(low, high) as
    low + (high - low) x random_sample(), and an array of draws takes the same random numbers in the same (row-major) order as the
    loop of the reference. A converged PyGAD population makes many generations with few new evaluations, and the loop of the reference
    over the genes then took most of the time of a run.
    """
    n_offspring, n_genes = offspring_size
    lows, highs, gs_steps = _extract_bounds_and_steps_from_gene_space(ga_instance, n_genes)
    user_steps = getattr(ga_instance, "crossover_steps", None)
    steps = _get_per_gene(user_steps, n_genes) if user_steps is not None else gs_steps
    if any(step not in (None, 0) for step in steps) or any(v is None for v in lows + highs):
        return blend_crossover_pygad_reference(parents, offspring_size, ga_instance)
    alpha = getattr(ga_instance, "blend_alpha", 0.5)
    k = np.arange(n_offspring)
    p1 = np.asarray(parents[k % parents.shape[0], :], dtype=float)
    p2 = np.asarray(parents[(k + 1) % parents.shape[0], :], dtype=float)
    d = np.abs(p1 - p2)
    low_blx = np.minimum(p1, p2) - alpha * d
    high_blx = np.maximum(p1, p2) + alpha * d
    val = np.random.uniform(low_blx, high_blx)
    val = np.maximum(val, np.asarray(lows, dtype=float))
    return np.minimum(val, np.asarray(highs, dtype=float))


def blend_crossover_pygad_reference(parents, offspring_size, ga_instance):
    """
    BLX-α crossover with per-gene step quantization and optional bounds.
    Read per-gene steps from:
      1) ga_instance.crossover_steps (scalar or list), or
      2) ga_instance.gene_space[i]['step'] if present.
    Bounds (low/high) are taken from gene_space if provided.
    """
    alpha = getattr(ga_instance, "blend_alpha", 0.5)  # allow overriding via attribute
    n_offspring, n_genes = offspring_size
    offspring = np.empty(offspring_size, dtype=float)

    # Gather bounds & default steps from gene_space
    lows, highs, gs_steps = _extract_bounds_and_steps_from_gene_space(ga_instance, n_genes)

    # User-provided steps (override gene_space steps if given)
    user_steps = getattr(ga_instance, "crossover_steps", None)
    steps = _get_per_gene(user_steps, n_genes) if user_steps is not None else gs_steps

    for k in range(n_offspring):
        p1 = parents[k % parents.shape[0], :]
        p2 = parents[(k + 1) % parents.shape[0], :]
        child = np.empty(n_genes, dtype=float)

        for j in range(n_genes):
            a, b = p1[j], p2[j]
            d = abs(a - b)
            low_blx  = min(a, b) - alpha * d
            high_blx = max(a, b) + alpha * d

            # Sample within BLX interval
            val = np.random.uniform(low_blx, high_blx)

            # Snap to per-gene step grid.
            # Choose a sensible base for quantization:
            #   - Prefer the lower bound if provided,
            #   - else use the smaller parent gene value (keeps grid aligned to parents).
            base = lows[j] if lows[j] is not None else min(a, b)
            val = _snap_to_step(val, steps[j], base=base)

            # Enforce bounds if present
            if lows[j] is not None:
                val = max(val, lows[j])
            if highs[j] is not None:
                val = min(val, highs[j])

            child[j] = val

        offspring[k, :] = child

    return offspring


import numpy as np

ROULETTE_WHEEL = "roulette_wheel"


def roulette_wheel_selection_pygad(fitness, num_parents, ga_instance):
    """
    Roulette wheel parent selection for PyGAD, equivalent to the "roulette_wheel" sampling of GAdapt.

    PyGAD's built-in roulette wheel (`parent_selection_type="rws"`) takes probabilities proportional to
    the fitness values. That only works for positive fitness values: with the fitness used in these
    experiments (the negated cost), the worst solutions would get the highest probability, or the
    probabilities would be invalid. Therefore, as in GAdapt, the probabilities depend on the rank of
    the solution and not on the fitness value, which also makes them independent of the scale and
    the sign of the cost function.

    In each draw, the not yet selected solutions are ranked from the worst (1) to the best, and the
    probability of a solution is proportional to its rank. A selected solution is not drawn again.

    Args:
        fitness: fitness values of the population (PyGAD maximizes the fitness)
        num_parents: number of parents to select
        ga_instance: the PyGAD instance
    Returns:
        the selected parents, and their indices in the population
    """
    fitness = np.asarray(fitness, dtype=float)
    if fitness.ndim > 1:
        fitness = fitness.sum(axis=1)
    remaining = list(np.argsort(fitness, kind="stable"))  # from the worst to the best fitness
    num_parents = min(int(num_parents), len(remaining))
    selected = []
    for _ in range(num_parents):
        ranks = np.arange(1, len(remaining) + 1, dtype=float)
        position = np.random.choice(len(remaining), p=ranks / ranks.sum())
        selected.append(remaining.pop(position))
    parents_indices = np.array(selected, dtype=int)
    parents = ga_instance.population[parents_indices, :].copy()
    return parents, parents_indices


def get_pygad_parent_selection(name: str):
    """
    Returns the value for the `parent_selection_type` parameter of PyGAD: the roulette wheel
    selection defined above for "roulette_wheel", or the name of a PyGAD built-in selection type
    ("sss", "rws", "sus", "rank", "random", "tournament") as it is.
    """
    if name == ROULETTE_WHEEL:
        return roulette_wheel_selection_pygad
    return name
