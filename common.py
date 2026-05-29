"""Shared utilities for the metaheuristics course notebooks.

Every notebook attacks the *same* Traveling Salesman Problem (TSP) instance so
that the different methods (Branch & Bound, Tabu Search, Ant Colony, Genetic
Algorithm, Simulated Annealing) can be compared on a level playing field.

The instance is fully determined by a random seed, so re-running any notebook
reproduces identical cities and therefore comparable results.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------- #
# TSP instance generation
# --------------------------------------------------------------------------- #
def make_tsp_instance(n: int = 20, seed: int = 42) -> np.ndarray:
    """Return ``(n, 2)`` array of city coordinates in the unit square.

    Parameters
    ----------
    n : int
        Number of cities.
    seed : int
        Random seed; fixing it makes the instance reproducible across notebooks.
    """
    rng = np.random.default_rng(seed)
    return rng.random((n, 2))


def distance_matrix(coords: np.ndarray) -> np.ndarray:
    """Full symmetric matrix of pairwise Euclidean distances.

    ``D[i, j]`` is the straight-line distance between city ``i`` and city ``j``.
    """
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=-1))


def tour_length(tour: np.ndarray | list[int], D: np.ndarray) -> float:
    """Length of a *closed* tour that visits every city once and returns home.

    ``tour`` is a permutation of ``range(n)``; the edge from the last city back
    to the first is included.
    """
    tour = np.asarray(tour, dtype=int)
    nxt = np.roll(tour, -1)          # the successor of each city in the tour
    return float(D[tour, nxt].sum())


# --------------------------------------------------------------------------- #
# Plotting helpers
# --------------------------------------------------------------------------- #
def plot_tour(coords: np.ndarray, tour, title: str = "Tour", ax=None):
    """Draw cities and the route connecting them in the given order."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    tour = np.asarray(tour, dtype=int)
    loop = np.concatenate([tour, tour[:1]])          # close the loop visually
    ax.plot(coords[loop, 0], coords[loop, 1], "-", color="tab:blue", zorder=1)
    ax.scatter(coords[:, 0], coords[:, 1], color="tab:red", zorder=2)
    for i, (x, y) in enumerate(coords):
        ax.annotate(str(i), (x, y), textcoords="offset points",
                    xytext=(4, 4), fontsize=8)
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return ax


def plot_convergence(history, title: str = "Convergence",
                     ylabel: str = "Best tour length", ax=None, label=None):
    """Plot best-objective-value versus iteration."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history, label=label)
    ax.set_title(title)
    ax.set_xlabel("Iteration")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    if label is not None:
        ax.legend()
    return ax
