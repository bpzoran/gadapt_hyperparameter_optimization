"""Errors that stop an optimization instead of counting as a failed run of a configuration."""


class BudgetExceeded(RuntimeError):
    """A run made more (or fewer) evaluations than its budget: a bug, not a bad configuration, so it stops the optimization."""
