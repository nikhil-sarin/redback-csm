"""Regression cases from the independent absorption/compatibility review."""
from types import SimpleNamespace
import warnings

import numpy as np
import pytest
from scipy.integrate import quad

from redback_csm import core
from redback_csm.xray import UnabsorbedCSMWarning


@pytest.mark.parametrize("power", [1, 2])
@pytest.mark.parametrize("delta", [0., 0.5, 1., 2.])
def test_bpl_column_matches_independent_piecewise_quadrature(power, delta):
    params = dict(delta=delta, nn=10., mexp=10., eexp=1., interval=30., vej_max_ratio=3.)
    time = np.array([1., 10., 100.])[:, None] * core.DAY
    age = time + 30. * core.DAY
    mass = 10. * core.solar_mass
    vt = np.sqrt(2*(5-delta)*5*1e51 / ((3-delta)*7*mass))
    x = np.array([0.05, 0.99, 1., 2.5, 2.994, 2.99999999, 3., 3.01])
    radius = vt * age * x
    # Normalize the two density segments by their independent mass integrals.
    mass_integral = quad(lambda u: u**(2-delta), 0., 1.)[0]
    mass_integral += quad(lambda u: u**-8, 1., 3.)[0]
    rho_break = mass / (4*np.pi*(vt*age)**3 * mass_integral)
    integrals = []
    for lower in x:
        integral = quad(lambda u: u**(-power*delta), lower, 1., epsabs=0, epsrel=1e-11)[0] if lower < 1 else 0.
        if lower < 3:
            integral += quad(lambda u: u**(-10*power), max(lower, 1.), 3., epsabs=0, epsrel=1e-11)[0]
        integrals.append(integral)
    expected = rho_break**power * vt*age * np.array(integrals)
    actual = core._csm_density_column("bpl_wind", radius, time, power, **params)
    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=0)
    assert np.all(actual[:, -3] > 0)
    np.testing.assert_array_equal(actual[:, -2:], 0.)


@pytest.mark.parametrize("power", [1, 2])
def test_exponential_column_is_vectorized_and_exact(power):
    params = dict(mexp=0.5, eexp=0.001, interval=300.)
    times = np.array([1., 10., 100.]) * core.DAY
    radii = np.array([1e14, 1e15, 1e16])
    mass = params["mexp"] * core.solar_mass
    length = np.sqrt(params["eexp"]*1e51 / (6*mass)) * (times + 300*core.DAY)
    rho0 = mass / (8*np.pi*length**3)
    expected = rho0**power * np.exp(-power*radii/length) * length/power
    np.testing.assert_allclose(core._csm_density_column(
        "exponential_bpl", radii, times, power, **params), expected, rtol=2e-14)


def test_thin_bpl_edge_warns_and_absorbs_radio(monkeypatch):
    params = dict(delta=1., nn=10., mexp=10., eexp=1., interval=0., vej_max_ratio=3.)
    time = np.array([core.DAY])
    vt = np.sqrt(2*4*5*1e51 / (2*7*10*core.solar_mass))
    radius = 0.998 * 3 * vt * time
    lc = SimpleNamespace(time=time, rshock=radius, rph=radius,
                         vshell=np.array([2e9]), lbol_shock=np.array([1e43]))
    monkeypatch.setattr(core, "_call_csm", lambda *a, **k: lc)
    with pytest.warns(UnabsorbedCSMWarning):
        core._call_csm_xray("bpl_wind", redshift=0., logepsx=-1.,
                           luminosity_distance_cm=1e26, **params)
    options = dict(redshift=0., logepsb=-2., logepse=-1., p=3.,
                   frequency=9e9, luminosity_distance_cm=1e26, **params)
    _, intrinsic = core._call_csm_radio("bpl_wind", **options)
    _, absorbed = core._call_csm_radio("bpl_wind", ffa="csm", **options)
    assert np.all(intrinsic > 0)
    assert np.all(absorbed < intrinsic)


@pytest.mark.parametrize("model", ["bpl_bpl", "exponential_bpl"])
def test_default_xray_warning_needs_no_per_epoch_quadrature(model, monkeypatch):
    import scipy.integrate
    from tests.test_public_backend_matrix import parameters

    def forbidden(*args, **kwargs):
        raise AssertionError("Analytic CSM columns must not invoke adaptive quadrature")
    monkeypatch.setattr(scipy.integrate, "quad", forbidden)
    params = parameters(model)
    kwargs = dict(redshift=.01, logepsx=-1., luminosity_distance_cm=1e26, **params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UnabsorbedCSMWarning)
        time, output = core._call_csm_xray(model, **kwargs)
    monkeypatch.setattr(core, "_csm_density_column", lambda *a, **k: np.zeros_like(time))
    time_without, output_without = core._call_csm_xray(model, **kwargs)
    np.testing.assert_array_equal(time, time_without)
    np.testing.assert_array_equal(output, output_without)


@pytest.mark.parametrize("mode", ["transport", "TRANSPORT", "Transport"])
def test_transport_mode_case_consistent_for_finite_wind(mode):
    params = dict(mdot=1e-5, vwind=20., mode=mode, radio_density_mode="hydro",
                  transport_wind_inner_age=1., transport_wind_age=10.)
    grid, rho = core._sampled_csm_profile("wind_bpl", **params)
    lower = dict(params, mode="transport")
    expected_grid, expected_rho = core._sampled_csm_profile("wind_bpl", **lower)
    np.testing.assert_array_equal(grid, expected_grid)
    np.testing.assert_array_equal(rho, expected_rho)
    radius = np.array([grid[len(grid)//2], 1e16])
    time = np.array([1., 50.]) * core.DAY
    lc = SimpleNamespace(time=time, rshock=radius, rph=radius)
    np.testing.assert_array_equal(core._get_csm_velocity_at_shock("wind_bpl", lc, **params), 0.)
    actual = core._get_rho_csm_at_shock("wind_bpl", lc, **params)
    assert actual[0] > 0 and actual[1] == 0
    for power in (1, 2):
        columns = core._csm_density_column("wind_bpl", radius, time, power, **params)
        assert columns[0] > 0 and columns[1] == 0


def test_transport_radio_mode_case_matches_with_real_dynamics():
    params = dict(mdot=1e-5, vwind=20., delta=1., nn=10., mexp=5., eexp=1., eff=.5,
                  radio_density_mode="hydro", transport_wind_inner_age=1.,
                  transport_wind_age=10., n_rad_zones=40, redshift=0.,
                  logepsb=-2., logepse=-1., p=3., frequency=9e9,
                  luminosity_distance_cm=1e26, ffa="csm",
                  time_days=np.array([1., 3., 10., 50.]))
    time, flux = core._call_csm_radio("wind_bpl", mode="transport", **params)
    time_upper, flux_upper = core._call_csm_radio("wind_bpl", mode="TRANSPORT", **params)
    np.testing.assert_array_equal(time, time_upper)
    np.testing.assert_array_equal(flux, flux_upper)
    assert np.any(flux > 0)
    assert flux[-1] == 0
