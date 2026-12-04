import numpy as np
import pytest
from scipy.integrate import trapezoid

from redback_csm import analysis, core, models
from redback_csm.spline_mle import make_random_starts, default_spline_bounds, spline_parameter_names


@pytest.mark.parametrize("profile", ["exponential", "broken_powerlaw"])
def test_sequential_eruptions_mass_reporting_and_copies(profile):
    model = core.SequentialCSMModel(time_ref=300., verbose=False)
    result = model.create_model_from_sequence([
        dict(mass=0.5, energy=0.001, profile_type=profile,
             profile_params=dict(delta=1., n=10.)),
        dict(mass=0.3, energy=0.002, shell_config=dict(r_shell=1e15, shell_width=1e14)),
    ])
    mass = trapezoid(4*np.pi*result["r_grid"]**2*result["final_csm_density"], result["r_grid"])
    assert model.get_final_mass_msun() == pytest.approx(mass / core.solar_mass)
    assert model.get_total_input_mass_msun() == pytest.approx(0.8)
    assert np.all(model.get_final_csm_density() >= 0)
    saved = model.get_final_csm_density()
    saved[:] = 0
    assert np.max(model.get_final_csm_density()) > 0


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="Sequential shell blending does not conserve input mass")
@pytest.mark.parametrize("profile", ["exponential", "broken_powerlaw"])
def test_sequential_shell_input_mass_conservation(profile):
    model = core.SequentialCSMModel(time_ref=300., verbose=False)
    model.add_eruption(0.5, 0.001, profile_type=profile, profile_params=dict(delta=1., n=10.))
    model.add_eruption(0.3, 0.002, shell_config=dict(r_shell=1e15, shell_width=1e14))
    model.finalize_model()
    assert model.get_final_mass_msun() == pytest.approx(0.8, rel=1e-4)


@pytest.mark.parametrize("profile", ["generic", "static"])
def test_spline_mass_against_analytic_wind(profile):
    params = dict(log_r_inner=14., log_r_outer=15., interval_sn=300.,
                  log_rho_0=-14., dlog_rho_0=-2/23)
    params.update({f"d2_log_rho_{i}": 0. for i in range(22)})
    expected = 4*np.pi*1e-14*1e28*(1e15-1e14)/core.solar_mass
    actual = analysis.pspline_csm_mass_from_params(params, profile=profile, n_points=1000)
    assert actual == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("prior", [None, 0.5, {"kind": "beta", "a": 2., "b": 3.},
    {"kind": "loguniform", "min": 0.1, "max": 0.9},
    {"kind": "uniform", "low": 0.1, "high": 0.9}, [0.2, 0.4, 0.6]])
def test_geometry_samples_are_reproducible_and_bounded(prior):
    args = dict(spherical_mass=10., covering_fraction=prior, n_samples=100, random_state=7)
    first = analysis.sample_geometry_corrected_mass(**args)["samples"]
    second = analysis.sample_geometry_corrected_mass(**args)["samples"]
    np.testing.assert_array_equal(first, second)
    assert np.all((first >= 0) & (first <= 10))


@pytest.mark.parametrize("fraction", [-0.1, 1.1, np.nan])
def test_unphysical_geometry_rejected(fraction):
    with pytest.raises(ValueError):
        analysis.geometry_corrected_mass(1., covering_fraction=fraction)


def test_nickel_mass_mapping_and_finite_wind_integral():
    for params, expected in [(dict(mej_sn=5., esn=1.), (5., 1.)),
                             (dict(mexp_out=4., eexp_out=2.), (4., 2.)),
                             (dict(mexp=3., eexp=0.5), (3., 0.5))]:
        assert models._nickel_ejecta_mass_energy(params) == expected
    with pytest.raises(ValueError, match="ejecta"):
        models._nickel_ejecta_mass_energy({})
    assert models._finite_wind_mass_from_grid([3., 0., 1.], [2., 2., 2.]) == 6.
    assert models._finite_wind_mass_from_grid([0.], [2.]) == 0.
    # This background's density is normalized at 1e14 cm, not r_inner.
    params = dict(r_inner=2e14, r_outer=1e15, base_density=1e-14, base_index=-2.)
    expected = 4*np.pi*1e-14*1e28*8e14/core.solar_mass
    assert models._generic_density_csm_mass(params, 0) == pytest.approx(expected, rel=1e-8)


def test_optimizer_random_starts_cover_parameters_and_obey_bounds():
    names = spline_parameter_names(n_nodes=8, profile="generic", include_nickel=True)
    bounds = default_spline_bounds(n_nodes=8, profile="generic", include_nickel=True)
    start = {name: np.mean(bounds[name]) for name in names}
    args = dict(start_params=start, bounds=bounds, parameter_names=names, n_random=12, seed=9)
    first = np.asarray(make_random_starts(**args))
    np.testing.assert_array_equal(first, make_random_starts(**args))
    assert first.shape == (13, len(names))
    assert np.all(np.std(first, axis=0) > 0)
    for i, name in enumerate(names):
        assert np.all(first[:, i] >= bounds[name][0])
        assert np.all(first[:, i] <= bounds[name][1])
