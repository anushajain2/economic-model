"""Local pay, and how it responds to how hard it is to hire.

Dimension letters: S states, O occupations.
"""

import numpy as np

from ripple_engine.conventions import FloatArray


def relative_tightness(
    openings: FloatArray, seekers: FloatArray, openings0: FloatArray, seekers0: FloatArray
) -> FloatArray:
    """(V / U) / (V0 / U0): openings per job-seeker against normal times, [S, O].

    Normal times are the same quarter of the run without changes, so luck cancels out.
    Rules: 1 where nobody is hiring or looking in either; at most 2, because one quarter's
    pressure on pay can't grow without limit when a small market has almost no seekers.
    """
    here, normal = openings * seekers0, openings0 * seekers
    twice = np.ones_like(here) + 1
    # The result goes into its own array: written into `twice`, it would replace the cap.
    ratio = np.divide(here, normal, out=twice.copy(), where=normal > 0)
    quiet = (here <= 0) & (normal <= 0)
    return np.where(quiet, 1.0, np.minimum(ratio, twice))


def update_wages(
    wage: FloatArray, tightness: FloatArray, response: float, min_wage: FloatArray
) -> FloatArray:
    """w x [1 + theta x (tightness - 1)], never below the minimum wage, [S, O].

    wage: dollars a quarter. tightness: from `relative_tightness`. response: theta, percent
    change in pay when openings per seeker rise 1%. min_wage: dollars a quarter for each
    occupation's usual hours, [S, O]. Raises paid from AI savings are added to each worker's
    pay instead, so that they aren't counted twice.
    """
    moved = wage * (1 + response * (tightness - 1))
    # A wage already below the floor, such as a tipped job, isn't cut further or lifted.
    return np.maximum(moved, np.minimum(wage, min_wage))
