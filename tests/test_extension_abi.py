from types import SimpleNamespace

import pytest

from redback_csm import core


@pytest.mark.parametrize("lc", [SimpleNamespace(),
                              SimpleNamespace(get_build_abi_version=lambda: -1),
                              SimpleNamespace(get_build_abi_version=lambda: 1)])
def test_stale_extension_has_actionable_rebuild_error(lc):
    with pytest.raises(ImportError, match="setup_fortran.sh") as caught:
        core._validate_csm_extension(SimpleNamespace(lc_mod=lc))
    message = str(caught.value)
    assert "-m pip install --no-deps -e ." in message
    assert "Restart Python" in message
    assert "incompatible" in message


def test_fresh_extension_abi():
    module = core._get_csm()
    core._validate_csm_extension(module)
    assert module.lc_mod.get_build_abi_version() == core._FORTRAN_ABI_VERSION


def test_wrong_python_abi_file_not_selected(monkeypatch):
    import os
    monkeypatch.setattr(core, "csm", None)
    # Simulate a directory containing only a different interpreter's extension.
    monkeypatch.setattr(os.path, "isfile", lambda path: "cpython-999" in str(path))
    with pytest.raises(ImportError, match="no binary for this Python ABI"):
        core._get_csm()
