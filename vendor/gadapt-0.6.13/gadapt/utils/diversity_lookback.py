from collections import deque


class DiversityLookback:
    """
    Compares a diversity with its value `lookback` generations ago (or with the oldest one kept, early in a run).
    It keeps run state, so every run needs a new instance.
    """

    def __init__(self, lookback: int) -> None:
        self.lookback = lookback
        # (generation, diversity) of the last lookback + 1 generations
        self._history = deque()

    def update(self, generation: int, diversity: float) -> float:
        """
        Stores the diversity of the generation and returns its ratio to the one lookback generations ago, between 0.0 and 1.0.
        1.0 = not lower than then, 0.0 = no diversity left since then.
        """
        history = self._history
        if history and history[-1][0] == generation:
            # updated again in the same generation (after a saturation reset): replace the value
            history.pop()
        history.append((generation, diversity))
        while len(history) > self.lookback + 1:
            history.popleft()
        reference = history[0][1]
        if reference == 0:
            return 1.0
        return max(0.0, min(1.0, diversity / reference))
