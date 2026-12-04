from types import SimpleNamespace

import numpy as np
import pytest

from redback_csm import core
from redback_csm.absorption import linear_profile_column
from redback_csm.radio import csm_free_free_optical_depth, synchrotron_flux_density
from tests.test_radio import _shock_inputs


def test_wind_free_free_against_analytic_integral():
    radii = np.array([3e14, 1e15, 4e15])
    mdot, velocity = 1e-5, 20.0
    column = core._csm_density_column("wind_bpl", radii, np.ones(3)*7*86400,
                                      power=2, mdot=mdot, vwind=velocity)
    a = mdot * core.solar_mass / core.YEAR / (4*np.pi*velocity*1e5)
    np.testing.assert_allclose(column, a*a/(3*radii**3), rtol=2e-15)
    tau = csm_free_free_optical_depth(column, 9e9, mu_e=1, mu_i=1)
    # Independent Rayleigh-Jeans coefficient; h nu/kT=4.3e-5 here.
    reference = 0.017718 * 10 * 1e4**-1.5 * (9e9)**-2 * a*a/(3*radii**3*1.6726e-24**2)
    np.testing.assert_allclose(tau, reference, rtol=1e-4)


def test_linear_column_and_homologous_dilution():
    grid = np.array([1., 2., 4.])
    # rho=r, integral rho**2 = (4**3-r**3)/3.
    radii = np.array([0.5, 1.5, 3., 5.])
    np.testing.assert_allclose(linear_profile_column(radii, grid, grid, 2),
                               (64-np.clip(radii, 1, 4)**3)/3)
    kw = dict(log_r_inner=14., log_r_outer=16., interval_sn=10.,
              **{f"log_rho_{i}": -16.+np.sin(i) for i in range(8)})
    c0 = core._csm_density_column("generic_spline_csm_bpl", 2e14, 0., 2, **kw)
    c1 = core._csm_density_column("generic_spline_csm_bpl", 4e14, 10*86400., 2, **kw)
    np.testing.assert_allclose(c1, c0/32, rtol=2e-15)
    assert core._csm_density_column("generic_spline_csm_bpl", 3e16, 0., 2, **kw) == 0


@pytest.mark.parametrize("power", [1, 2])
def test_narrow_box_wind_column_resolves_edges(power):
    # A very narrow enhancement far outside the shock must not be missed by
    # a global adaptive quadrature of an otherwise dilute wind.
    kw = dict(vwind=100., t1=5., t2=5.0001, mdot_0=1e-8, mdot_1=.1, mdot_2=1e-8)
    t, r = 10*86400., 1e14
    column = core._csm_density_column("boxwind_bpl", r, t, power, **kw)
    edges = [r, 1e7*(t+kw["t1"]*core.YEAR), 1e7*(t+kw["t2"]*core.YEAR), np.inf]
    expected = 0.
    for lo, hi, mdot in zip(edges[:-1], edges[1:], [1e-8, .1, 1e-8]):
        a = mdot*core.solar_mass/core.YEAR/(4*np.pi*1e7)
        exponent = 2*power-1
        expected += a**power * (lo**(-exponent)-hi**(-exponent))/exponent
    np.testing.assert_allclose(column, expected, rtol=2e-11)


def test_direct_radio_call_accepts_ffa_keywords(monkeypatch):
    lc = SimpleNamespace(time=np.array([1., 10.])*86400., vshell=np.ones(2)*1e9,
                         rshock=np.array([1e14, 1e15]), rph=np.array([1e14, 1e15]))
    monkeypatch.setattr(core, "_call_csm", lambda *a, **kw: lc)
    kw = dict(redshift=.01, logepsb=-2, logepse=-1, p=3, frequency=9e9,
              luminosity_distance_cm=1e26, mdot=1e-5, vwind=20)
    _, base = core._call_csm_radio("wind_bpl", **kw)
    _, off = core._call_csm_radio("wind_bpl", ffa="csm", ffa_ionisation_fraction=0., **kw)
    np.testing.assert_array_equal(base, off)


def test_screens_multiply_and_off_is_bitwise_unchanged():
    kw = dict(_shock_inputs(), frequency=9e9, log_tau_ff=-1.)
    base = synchrotron_flux_density(**kw)
    np.testing.assert_array_equal(base, synchrotron_flux_density(**kw, tau_ff_csm=None))
    attenuated = synchrotron_flux_density(**kw, tau_ff_csm=2., ffa_covering_fraction=.7)
    np.testing.assert_allclose(attenuated, base*(.3+.7*np.exp(-2)), rtol=2e-15)
    c = 1e-17
    np.testing.assert_allclose(csm_free_free_optical_depth(c, 9e9, ionisation_fraction=.1),
                               .01*csm_free_free_optical_depth(c, 9e9))
    np.testing.assert_allclose(csm_free_free_optical_depth(c, 9e9, clumping=4),
                               4*csm_free_free_optical_depth(c, 9e9))


def test_radio_wrapper_ffa_and_frequency_array(monkeypatch):
    from redback_csm.models import wind_bpl_radio
    lc = SimpleNamespace(time=np.array([1., 10., 100.])*86400,
                         vshell=np.ones(3)*1e9, rshock=np.array([1., 10., 100.])*86400e9,
                         rph=np.array([1., 10., 100.])*86400e9)
    monkeypatch.setattr(core, "_call_csm", lambda *a, **kw: lc)
    kw = dict(redshift=.01, mdot=1e-5, vwind=20, delta=1, nn=10, mexp=10,
              eexp=1, eff=.5, logepsb=-2, logepse=-1, p=3,
              frequency=np.array([5e9, 9e9, 1e10]))
    t = np.array([2., 10., 50.])
    base = wind_bpl_radio(t, **kw)
    np.testing.assert_array_equal(base, wind_bpl_radio(t, ffa="none", **kw))
    obscured = wind_bpl_radio(t, ffa="csm", **kw)
    assert np.all(obscured < base)
    np.testing.assert_array_equal(base, wind_bpl_radio(t, ffa="csm", ffa_ionisation_fraction=0., **kw))


@pytest.mark.parametrize("kw", [{"temperature": 0}, {"mu_e": -1},
                                {"ionisation_fraction": 2}, {"clumping": np.nan}, {"clumping": .5}])
def test_invalid_ffa_parameters(kw):
    with pytest.raises(ValueError):
        csm_free_free_optical_depth(1e-17, 9e9, **kw)
