"""Real-backend coverage of the registered configurations, without mocks."""
from types import SimpleNamespace
import subprocess
import sys

import numpy as np
import pytest

from redback_csm import core, models


def parameters(name):
    values = dict(
        mdot=1e-3, vwind=100., mexp=0.5, eexp=0.001,
        mexp_out=5., eexp_out=1., delta=1., nn=10., delta_out=1.,
        nn_out=10., interval=300., interval_sn=300., mej_sn=5., esn=1.,
        delta_sn=1., nn_sn=10., eff=0.5, t1=1., t2=3.,
        mdot_0=1e-3, mdot_1=2e-3, mdot_2=1e-3,
        t_peak=2., t_width=0.2, mdot_baseline=1e-3, mdot_peak=2e-3,
        t_break1=1., t_break2=3., alpha1=0., alpha2=-1., alpha3=-2.,
        eta=-2., r_inner=1e14, r_outer=1e15, m_csm=0.1,
        base_density=1e-14, base_index=-2., log_r_inner=14.,
        log_r_outer=15., dlog_rho_0=-0.02,
    )
    # In the wind-CSM drivers mexp/eexp describe the supernova itself.
    if "wind" in name and not name.startswith(("bpl_", "exponential_")):
        values.update(mexp=5., eexp=1.)
    for i in range(12):
        values[f"log_rho_{i}"] = -14. - 2. * i / 11.
    for i in range(94):
        values[f"d2_log_rho_{i}"] = 0.
    for i in range(1, 9):
        values.update({f"shell{i}_radius": 2e14 + i * 7e13,
                       f"shell{i}_width": 3e13, f"shell{i}_density": 1e-15})
    values["r_grid"] = np.geomspace(1e14, 1e15, 256)
    values["csm_density"] = 1e-14 * (values["r_grid"] / 1e14)**-2
    return {key: values[key] for key in core._DISPATCH[name][1]}


@pytest.mark.parametrize("name", sorted(core._DISPATCH))
def test_registered_configuration_real_backend(name):
    params = parameters(name)
    public_params = {key: value / models._AU if key.startswith("shell") and
                     key.endswith(("_radius", "_width")) else value
                     for key, value in params.items()}
    # Use identical floating-point radii after the public AU-to-cm conversion.
    params = {key: value * models._AU if key.startswith("shell") and
              key.endswith(("_radius", "_width")) else value
              for key, value in public_params.items()}
    lc = core._call_csm(name, mode="simple", kappa=0.1, **params)
    assert len(lc.time) > 10
    assert np.all(np.diff(lc.time) > 0)
    for field in (lc.lbol, lc.rshock):
        assert np.all(np.isfinite(field))
        assert np.all(field >= 0)
        assert np.max(field) > 0
    # Also exercise the public interpolation wrapper, on in-domain times.
    public = getattr(models, name + "_bolometric", None)
    if public is not None:
        indices = np.linspace(1, len(lc.time) - 2, 5, dtype=int)
        actual = public(lc.time[indices] / core.DAY, mode="simple", kappa=0.1, **public_params)
        np.testing.assert_allclose(actual, lc.lbol[indices], rtol=1e-10)


@pytest.mark.parametrize("angle", [0., 30., 90.])
def test_aspherical_solid_angle_weights_and_overlap(angle):
    a = SimpleNamespace(time=np.array([1., 2., 4.]), lbol=np.array([2., 4., 8.]))
    b = SimpleNamespace(time=np.array([2., 3., 5.]), lbol=np.array([6., 9., 15.]))
    result = core.combine_lightcurves(a, b, angle)
    weight = 1 - np.cos(np.deg2rad(angle))
    np.testing.assert_array_equal(result.time, [2., 3., 4.])
    np.testing.assert_allclose(result.lbol, (2 * weight + 3 * (1-weight)) * result.time)


def test_aspherical_nonoverlapping_curves_rejected():
    a = SimpleNamespace(time=np.array([1., 2.]), lbol=np.ones(2))
    b = SimpleNamespace(time=np.array([3., 4.]), lbol=np.ones(2))
    with pytest.raises(ValueError, match="overlapping"):
        core.combine_lightcurves(a, b, 30.)


@pytest.mark.parametrize("kind", ["bpl", "exponential"])
@pytest.mark.parametrize("kappa", [None, 0.1])
def test_multi_eruption_drivers_real_backend(kind, kappa):
    eruptions = [dict(mass_msun=0.5, energy_foe=0.001),
                 dict(mass_msun=0.3, energy_foe=0.002,
                      shell_config=dict(r_shell=1e15, shell_width=1e14))]
    options = dict(interval=300., eff=0.5, mode="simple", kappa=kappa)
    if kind == "bpl":
        lc = core._get_lc_multi_eruption_bpl_sn(
            eruptions, delta_sn=1., nn_sn=10., mej=5., esn=1., **options)
    elif kind == "exponential":
        lc = core._get_lc_multi_eruption_exponential_sn(eruptions, mej=5., esn=1., **options)
    assert np.all(np.diff(lc.time) > 0)
    assert np.all(np.isfinite(lc.lbol))
    assert np.all(lc.lbol >= 0)
    assert np.max(lc.lbol) > 0


@pytest.mark.xfail(strict=True, raises=subprocess.TimeoutExpired,
                   reason="Arbitrary sampled ejecta driver stalls for a two-eruption CSM")
def test_arbitrary_ejecta_driver_completes():
    # Isolate this Fortran call: Python signals cannot reliably interrupt it.
    code = '''
from redback_csm.core import _get_lc_multi_eruption_arbitrary_sn
lc = _get_lc_multi_eruption_arbitrary_sn(
    [dict(mass_msun=0.5, energy_foe=0.001),
     dict(mass_msun=0.3, energy_foe=0.002,
          shell_config=dict(r_shell=1e15, shell_width=1e14))],
    interval=300., eff=0.5, mode="simple",
    sn_eruption_dict=dict(mass_msun=5., energy_foe=1., profile_type="exponential"))
assert len(lc.time) > 10
'''
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, timeout=30)
