"""Regression for the reported 1e-14 static-spline parameter perturbation."""
import numpy as np
from scipy.interpolate import PchipInterpolator

from redback_csm import core
from tests.static_shell_reference import BASE, DAY, StaticShellReference


def spline_parameters():
    p = {k: BASE[k] for k in ("delta_sn", "nn_sn", "mej_sn", "esn", "eff")}
    p.update(log_r_inner=14., log_r_outer=15.)
    p.update({f"log_rho_{i}": -12.05 - 2*i/7 + .25*np.sin(i) for i in range(8)})
    return p


def test_static_spline_relative_parameter_perturbations():
    p = spline_parameters()
    times = np.geomspace(1.1, 80., 150)
    baseline = core._get_lc_static_spline_csm_bpl(**p, kappa=.34)
    flux = np.interp(times, baseline.time/DAY, baseline.lbol)
    for key in ("esn", "mej_sn", "log_r_inner", "log_rho_3"):
        for shift in (-1e-14, 1e-14):
            trial = core._get_lc_static_spline_csm_bpl(**dict(p, **{key: p[key]*(1+shift)}), kappa=.34)
            delta = np.interp(times, trial.time/DAY, trial.lbol) - flux
            assert np.max(np.abs(delta))/np.max(flux) < 1e-5


def test_static_spline_dynamics_against_converged_independent_reference():
    p = spline_parameters()
    log_density = PchipInterpolator(np.linspace(14., 15., 8),
                                    [p[f"log_rho_{i}"] for i in range(8)])
    def rho(radius):
        return 10.**log_density(np.log10(radius))
    reference = StaticShellReference(density_function=rho, seed=1e-10, rtol=1e-11)
    lc = core._get_lc_static_spline_csm_bpl(**p)
    times = np.array([1.05, 1.2, 2., 5., 10., 20., 40., 80.])
    np.testing.assert_allclose(np.interp(times, lc.time/DAY, lc.lbol_shock),
                               reference.shock(times), rtol=2e-3)
