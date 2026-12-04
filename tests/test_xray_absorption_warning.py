import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from redback_csm import core, models
from redback_csm.xray import UnabsorbedCSMWarning


def fake_curve():
    return SimpleNamespace(time=np.array([1., 10.])*86400,
                           rshock=np.array([1e14, 1e15]), rph=np.array([1e14, 1e15]),
                           lbol_shock=np.array([1e43, 1e42]), vshell=np.ones(2)*1e9)


def test_warning_uses_integrated_column_without_changing_flux(monkeypatch):
    monkeypatch.setattr(core, "_call_csm", lambda *a, **k: fake_curve())
    kw = dict(redshift=.01, logepsx=-1., luminosity_distance_cm=1e26,
              mdot=.01, vwind=20.)
    with pytest.warns(UnabsorbedCSMWarning, match="integrated exterior") as caught:
        _, output = core._call_csm_xray("wind_bpl", **kw)
    assert len(caught) == 1  # not one warning per epoch
    with warnings.catch_warnings(record=True) as caught:
        _, absorbed = core._call_csm_xray("wind_bpl", absorb_csm=True, **kw)
    assert not [w for w in caught if issubclass(w.category, UnabsorbedCSMWarning)]
    assert np.any(output > 0)
    assert np.all(absorbed[output > 0] < output[output > 0])
    # Suppressing only the diagnostic must leave identical emission.
    monkeypatch.setattr(core, "_csm_density_column", lambda *a, **k: np.zeros(2))
    _, without_diagnostic = core._call_csm_xray("wind_bpl", **kw)
    np.testing.assert_array_equal(output, without_diagnostic)


def test_thin_column_no_warning_and_global_absorption_switch(monkeypatch):
    monkeypatch.setattr(core, "_call_csm", lambda *a, **k: fake_curve())
    kw = dict(redshift=.01, logepsx=-1., luminosity_distance_cm=1e26, vwind=20.)
    with warnings.catch_warnings(record=True) as caught:
        core._call_csm_xray("wind_bpl", mdot=1e-9, **kw)
    assert not [w for w in caught if issubclass(w.category, UnabsorbedCSMWarning)]
    with pytest.warns(UnabsorbedCSMWarning):
        core._call_csm_xray("wind_bpl", mdot=.01, absorb_csm=True, absorb=False, **kw)


@pytest.mark.parametrize("name", models._XRAY_MODEL_NAMES)
def test_generated_xray_wrappers_forward_absorption(name, monkeypatch):
    import inspect
    received = {}
    def capture(*args, **kwargs):
        received.update(kwargs)
        return np.array([1., 10.]), np.array([1e40, 2e40])
    monkeypatch.setattr(models, "_call_csm_xray", capture)
    fn = getattr(models, name)
    params = {key: 1. for key, value in inspect.signature(fn).parameters.items()
              if key != "time" and value.default is inspect.Parameter.empty
              and value.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)}
    params.update(absorb_csm=True, n_h_mw=1e20, n_h_host=2e21)
    fn(np.array([2.]), **params)
    assert received["absorb_csm"] is True
    assert received["n_h_mw"] == 1e20
    assert received["n_h_host"] == 2e21
