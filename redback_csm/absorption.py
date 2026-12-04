"""Radial unshocked-CSM column integrals; no emission or hydrodynamic feedback."""

import numpy as np


def wind_profile_column(radius, time, velocity, history_time, mdot, power=1):
    """Column through a piecewise-linear wind history, with its infinite tail.

    Split at every history edge (including box jumps). Under u=1/r, the
    rho**2 integral is quadratic in u on each segment, so two Gauss nodes
    integrate it exactly. The rho integral has an elementary logarithm.
    """
    if power not in (1, 2):
        raise ValueError("column power must be 1 or 2")
    radius, time = np.broadcast_arrays(radius, time)
    order = np.argsort(history_time, kind="stable")
    history_time, mdot = np.asarray(history_time)[order], np.asarray(mdot)[order]
    result = np.zeros(radius.shape)
    norm = 4*np.pi*velocity
    for index in np.ndindex(radius.shape):
        r, t = radius[index], time[index]
        if r <= 0:
            continue
        edges = np.r_[r, velocity*t, velocity*(t+history_time), velocity*(t-history_time)]
        edges = np.unique(edges[edges >= r])
        # Beyond the final history edge the mass-loss rate is constant.
        result[index] = (mdot[-1]/norm)**power / ((2*power-1)*edges[-1]**(2*power-1))
        if edges.size < 2:
            continue
        lo, hi = 1/edges[1:], 1/edges[:-1]
        mid, half = (hi+lo)/2, (hi-lo)/2
        u = mid[:, None] + half[:, None]*np.array([-1., 1.])/np.sqrt(3.)
        history = np.abs(1/u/velocity-t)
        values = np.interp(history, history_time, mdot)
        if power == 2:
            cells = half * np.sum((values*u/norm)**2, axis=1)
        else:
            # mdot(r)=a*r+b on this interval, or mdot(u)=a/u+b.
            y = values*u
            b = (y[:, 1]-y[:, 0])/(u[:, 1]-u[:, 0])
            a = y[:, 0]-b*u[:, 0]
            cells = (a*np.log1p((hi-lo)/lo)+b*(hi-lo))/norm
        result[index] += np.sum(cells)
    return result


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
