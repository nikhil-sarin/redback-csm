from pathlib import Path
from types import SimpleNamespace
import shutil
import subprocess

import numpy as np
import pytest

from redback_csm import core


@pytest.fixture(scope="module")
def density_probe(tmp_path_factory):
    compiler = shutil.which("gfortran")
    if compiler is None:
        pytest.skip("gfortran needed for independent density interpolation check")
    root = Path(__file__).resolve().parents[1]
    tmp = tmp_path_factory.mktemp("density_probe")
    subprocess.run([compiler, "-O2", "-o", str(tmp/"probe"),
                    str(root/"fortran/constants.f90"), str(root/"fortran/get_vals.f90"),
                    str(root/"tests/density_probe.f90")], cwd=tmp, check=True, capture_output=True)
    return tmp/"probe"


@pytest.mark.parametrize("model", ["static_spline_csm_bpl", "generic_spline_csm_bpl",
                                  "static_pspline24_csm_bpl", "generic_pspline24_csm_bpl",
                                  "static_powerlaw_csm_bpl", "static_powerlaw_csm_exponential",
                                  "homologous_powerlaw_csm_bpl", "generic_csm_bpl"])
def test_radio_density_matches_actual_hydro_profile(model, monkeypatch, density_probe):
    kw = dict(delta_sn=1., nn_sn=10., mej_sn=10., esn=1., eff=.5,
              interval_sn=1000., radio_density_mode="hydro")
    if "pspline" in model:
        kw.update(log_r_inner=14., log_r_outer=16., log_rho_0=-16., dlog_rho_0=.1,
                  **{f"d2_log_rho_{i}": .06*np.sin(i) for i in range(22)})
        constructor = "create_static_spline_csm_density"
    elif "spline" in model:
        kw.update(log_r_inner=14., log_r_outer=16.,
                  **{f"log_rho_{i}": -16.+np.sin(i) for i in range(8)})
        constructor = "create_static_spline_csm_density"
    elif "powerlaw" in model:
        kw.update(eta=-2., r_inner=1e14, r_outer=1e16, m_csm=.1)
        constructor = "create_static_powerlaw_csm_density"
    else:
        kw.update(base_density=1e-16, base_index=-2.,
                  **{f"shell{i}_{p}": v for i in range(1, 4)
                     for p, v in [("radius", 3e14*i), ("width", 3e13), ("density", 1e-15)]})
        constructor = "create_generic_csm_density"
    captured = []
    original = getattr(core, constructor)
    def record(*args, **kwargs):
        result = original(*args, **kwargs)
        captured.append((result[0].copy(), result[-1].copy()))
        return result
    monkeypatch.setattr(core, constructor, record)
    core._call_csm(model, **kw)
    grid, rho = captured[0]  # actual input construction for the Fortran call
    profile = core._sampled_csm_profile(model, **kw)
    np.testing.assert_array_equal(profile[0], grid)
    np.testing.assert_array_equal(profile[1], rho)
    moving = core._homologous_csm_interval_sec(model, kw) is not None
    times = np.full(len(grid)-1, 123.*86400)
    radii = (grid[:-1]*.37+grid[1:]*.63) * (1+times/(1000.*86400) if moving else 1)
    state = SimpleNamespace(time=times, rshock=radii, rph=radii)
    actual = core._get_rho_csm_at_shock(model, state, **kw)
    text = f"{len(grid)} {len(radii)} {int(moving)} {1000.*86400}\n"
    text += "".join(f"{r:.17e} {d:.17e}\n" for r,d in zip(grid, rho))
    text += "".join(f"{r:.17e} {t:.17e}\n" for r,t in zip(radii, times))
    result = subprocess.run([str(density_probe)], input=text, text=True, capture_output=True, check=True)
    expected = np.fromstring(result.stdout, sep=" ")
    np.testing.assert_allclose(actual, expected, rtol=3e-14, atol=0)


def test_legacy_grid_default_and_opt_in():
    kw = dict(log_r_inner=14., log_r_outer=16.,
              **{f"log_rho_{i}": -16.+np.sin(i) for i in range(8)})
    r = np.geomspace(1e14, 1e16, 100)
    lc = SimpleNamespace(time=np.zeros(100), rshock=r, rph=r)
    old = core._rho_static_spline_at_r(r, **kw)
    np.testing.assert_array_equal(old, core._get_rho_csm_at_shock("static_spline_csm_bpl", lc, **kw))
    changed = core._get_rho_csm_at_shock("static_spline_csm_bpl", lc, radio_density_mode="hydro", **kw)
    assert not np.array_equal(old, changed)


def test_requested_epoch_density_is_evaluated_at_interpolated_radius(monkeypatch):
    from redback_csm import radio
    kw = dict(eta=-2., r_inner=1e14, r_outer=1e16, m_csm=.1, radio_density_mode="hydro")
    lc = SimpleNamespace(time=np.array([1., 10.])*86400., vshell=np.ones(2)*1e9,
                         rshock=np.array([2e14, 8e15]), rph=np.array([2e14, 8e15]))
    monkeypatch.setattr(core, "_call_csm", lambda *a, **k: lc)
    received = {}
    def record(**kwargs):
        received.update(kwargs)
        return np.ones_like(kwargs["time_days"])
    monkeypatch.setattr(radio, "synchrotron_flux_density", record)
    core._call_csm_radio("static_powerlaw_csm_bpl", redshift=0., logepsb=-2., logepse=-1.,
                         p=3., frequency=9e9, luminosity_distance_cm=1e26,
                         time_days=np.array([5.5]), **kw)
    expected = core._fortran_profile_density(np.array([4.1e15]), *core._sampled_csm_profile(
        "static_powerlaw_csm_bpl", **kw))
    np.testing.assert_array_equal(received["rho_csm_cgs"], expected)


def test_transport_wind_absorption_uses_finite_static_profile():
    kw = dict(mdot=1e-5, vwind=20., mode="transport", radio_density_mode="hydro",
              transport_wind_inner_age=1., transport_wind_age=10.)
    grid, rho = core._sampled_csm_profile("wind_bpl", **kw)
    lc = SimpleNamespace(time=np.array([10., 100.])*86400,
                         rshock=np.full(2, grid[len(grid)//2]), rph=np.ones(2))
    np.testing.assert_array_equal(core._get_csm_velocity_at_shock("wind_bpl", lc, **kw), [0., 0.])
    col = core._csm_density_column("wind_bpl", lc.rshock, lc.time, 2, **kw)
    assert col[0] == col[1] > 0
    assert core._csm_density_column("wind_bpl", grid[-1]*2, 1e6, 2, **kw) == 0


@pytest.mark.parametrize("model,extra", [
    ("wind_bpl", dict(mdot=1e-4)),
    ("gausswind_bpl", dict(t_peak=3., t_width=.5, mdot_baseline=1e-4, mdot_peak=1e-3)),
    ("boxwind_bpl", dict(t1=2., t2=4., mdot_0=1e-4, mdot_1=1e-3, mdot_2=2e-4)),
    ("triple_powerlaw_wind_bpl", dict(mdot_0=1e-4, t_break1=2., t_break2=4.,
                                     alpha1=1., alpha2=-1., alpha3=0.)),
])
def test_transport_wind_profile_matches_hydro_input(model, extra, monkeypatch):
    kw = dict(vwind=100., delta=1., nn=10., mexp=10., eexp=1., eff=.5,
              mode="transport", radio_density_mode="hydro", n_rad_zones=40, **extra)
    captured = []
    original = core._wind_history_to_static_grid
    def record(*args, **kwargs):
        result = original(*args, **kwargs)
        captured.append(result)
        return result
    monkeypatch.setattr(core, "_wind_history_to_static_grid", record)
    core._call_csm(model, **kw)
    actual = captured[0]
    reconstructed = core._sampled_csm_profile(model, **kw)
    np.testing.assert_allclose(actual[0], reconstructed[0], rtol=2e-15)
    np.testing.assert_allclose(actual[1], reconstructed[1], rtol=2e-15)
