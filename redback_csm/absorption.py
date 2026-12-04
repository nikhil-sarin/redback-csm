"""Radial unshocked-CSM column integrals; no emission or hydrodynamic feedback."""

import numpy as np


def linear_profile_column(radius, grid, density, power=1):
    """Integrate rho or rho**2 exactly for a finite, linearly sampled profile.

    Outside the supplied grid the density is zero. No quadrature smoothing of
    thin shells is introduced. ``radius`` may be any shape.
    """
    if power not in (1, 2):
        raise ValueError("column power must be 1 or 2")
    grid, density = np.asarray(grid), np.asarray(density)
    dr = np.diff(grid)
    if len(grid) < 2 or np.any(dr <= 0) or np.any(density < 0):
        raise ValueError("column requires increasing radii and nonnegative density")
    if power == 1:
        cells = dr * (density[:-1] + density[1:]) / 2
    else:
        cells = dr * (density[:-1]**2 + density[:-1]*density[1:] + density[1:]**2) / 3
    suffix = np.r_[np.cumsum(cells[::-1])[::-1], 0.0]
    r = np.clip(np.asarray(radius), grid[0], grid[-1])
    i = np.clip(np.searchsorted(grid, r, side="right") - 1, 0, len(grid)-2)
    rho_r = density[i] + (density[i+1]-density[i]) * (r-grid[i]) / dr[i]
    remaining = grid[i+1]-r
    if power == 1:
        partial = remaining * (rho_r + density[i+1]) / 2
    else:
        partial = remaining * (rho_r**2 + rho_r*density[i+1] + density[i+1]**2) / 3
    return suffix[i+1] + partial
