import math

"""
Genetic algorithm string operations
"""


def variable_value_to_string(variable_value):
    """
    Creates string  from the variable value
    Args:
        variable_value: Variable value for string representation
    """
    return str(variable_value.decision_variable.variable_id) + ": " + str(round(variable_value.value, 2))


def candidate_solution_to_string(c):
    """
    Creates string  from the candidate solution
    Args:
        c: Candidate solution for string representation
    """
    str_res = "Candidate solution "
    id_str = str(c.candidate_solution_id)
    while len(id_str) < 4:
        id_str = " " + id_str
    str_res = str_res + id_str + " - "
    for g in c:
        if g.decision_variable.decimal_places < 0:
            # a continuous variable (no step): the full value, since near convergence the candidate solutions differ only far
            # beyond 12 decimal places
            value_str = str(g.value)
        else:
            decimal_places = 12
            if 12 > g.decision_variable.decimal_places > 0:
                decimal_places = g.decision_variable.decimal_places
            value_str = str(round(g.value, decimal_places))
        str_res += str(g.decision_variable.variable_id) + ": " + value_str + "; "
    str_res += "Cost value: " + str(c.cost_value) + "; "
    str_res += "Candidate solution generation: " + str(c.candidate_solution_generation) + "; "
    if not (
        c.mother_id == -1
        or c.father_id == -1
        or c.mother_id is None
        or c.father_id is None
    ):
        str_res += (
            "Mother: " + str(c.mother_id) + ", Father: " + str(c.father_id) + "; "
        )
    if c.is_mutated and len(c.mutated_variables_id_list) > 0:
        str_res += "Candidate solution mutated. Mutated variables: "
        for mv in c.mutated_variables_id_list:
            str_res += str(mv) + ", "
    if c.first_mutant_generation > 0:
        str_res += "First mutant generation: " + str(c.first_mutant_generation) + "; "
    if c.last_mutant_generation > 0:
        str_res += "Last mutant generation: " + str(c.last_mutant_generation) + "; "
    if c.is_immigrant:
        str_res += "Candidate solution immigrated. "
    if c.first_immigrant_generation > 0:
        str_res += (
            "First immigrant generation: " + str(c.first_immigrant_generation) + "; "
        )
    if c.last_immigrant_generation > 0:
        str_res += (
            "Last immigrant generation: " + str(c.last_immigrant_generation) + "; "
        )
    return str_res


def population_to_string_list(p):
    """
    Creates string list from the population
    Args:
        p: Population for string list representation
    """
    str_list = []
    population_for_log = [c for c in p if not math.isnan(c.cost_value)]
    population_for_log.sort(key=lambda c: c.cost_value)
    for c in population_for_log:
        str_list.append(str(c))
    return str_list


def population_to_string(p):
    """
    Creates string from the population
    Args:
        p: Population for string representation
    """
    str_res = ""
    new_line = "\n"
    str_res += "Population number: " + str(p.population_generation) + new_line
    # the costs in full: rounded to a fixed number of decimals, a cost below 1e-12 was shown as 0.0
    str_res += (
        "Min Cost: "
        + str(p.min_cost)
        + "; Avg cost: "
        + str(p.avg_cost)
        + "; "
    )
    str_res += "Best individual variable values: " + str(p.best_individual)
    str_list = population_to_string_list(p)
    for s in str_list:
        str_res += new_line + s
    return str_res


def results_to_string(r):
    """
    Creates string from the results
    Args:
        r: Results for string representation
    """
    mess = r._get_message()
    mess_exists = not (mess is None or len(mess) == 0)
    if r.success:
        rslt = "Min cost: " + str(r.min_cost)
        rslt += "\nNumber of iterations: " + str(r.number_of_iterations)
        rslt += "\nNumber of evaluations: " + str(r.number_of_evaluations)
        rslt += "\nParameter values:"
        for x in r.result_values:
            rslt += "\n" + str(x) + ": " + str(r.result_values[x])
        if mess_exists:
            rslt += "\n" + mess
    elif not mess_exists:
        rslt = "\nCalculation not succesful."
    else:
        rslt = "\n" + mess
    return rslt


def get_results_message(r):
    """
    Creates a string from the list of messages in the results
    Args:
        r: Results containing the list of messages
    """
    message = ""
    new_line = "\n"
    for m in r.messages:
        message += m[0] + ": " + m[1] + new_line
    if message.endswith(new_line):
        message = message[: -len(new_line)]
    return message
