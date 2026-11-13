"""Per-run solver statistics: how often each optimizer was solved and how often it fell back.

A simulation runs in one process; `simulate4` resets the counters at its start and saves them in its result row
(`solver`), so "zero job errors" can be told apart from "every optimization succeeded".
"""
STATS: dict = {}


def reset():
    STATS.clear()


def note(key, n=1):
    STATS[key] = STATS.get(key, 0) + n
