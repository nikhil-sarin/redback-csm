"""Compare the loaded f2py extension to a fresh standalone build of the sources."""
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from redback_csm import core


@pytest.fixture(scope="module")
def source_rows_probe(tmp_path_factory):
    compiler = shutil.which("gfortran")
    if compiler is None:
        pytest.skip("gfortran required for independent source/extension comparison")
    root = Path(__file__).resolve().parents[1]
    tmp = tmp_path_factory.mktemp("source_rows")
    sources = ["constants", "get_vals", "integration", "csm_runtime", "csm_transport", "csm"]
    result = subprocess.run([compiler, "-O3", "-o", str(tmp/"probe"),
                             *[str(root/"fortran"/f"{name}.f90") for name in sources],
                             str(root/"tests/source_rows_probe.f90")], cwd=tmp, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return tmp/"probe"


@pytest.mark.parametrize("mode,opacity", [(1, False), (1, True), (3, True)])
def test_extension_rows_equal_fresh_source(source_rows_probe, mode, opacity):
    grid, density = core.create_static_powerlaw_csm_density(-2., 1e14, 1e15, .5, n_points=256)
    text = f"{len(grid)} {mode} {int(opacity)}\n"
    text += "".join(f"{r:.17e} {rho:.17e}\n" for r,rho in zip(grid, density))
    result = subprocess.run([str(source_rows_probe)], input=text, text=True, capture_output=True, check=True)
    expected = np.array([[float(x) for x in line.split()] for line in result.stdout.splitlines()])
    module = core._get_csm().lc_mod
    module.set_run_mode(mode)
    module.set_efficiency_mode(0)
    module.set_diffusion_escape_mode(1)
    module.set_bpl_cutoff_ratio(3.)
    module.set_transport_parameters(40, .34)
    kwargs = {"kappa": .34} if opacity else {}
    module.lightcurve_static_bpl(density, grid, 1., 10., 1.989e34, 1e51, .5, **kwargs)
    actual = np.column_stack([module.tarray, module.rarray, module.varray, module.marray,
                              module.larray, module.ldiff if opacity else np.zeros_like(module.tarray),
                              module.rphcsmarray])
    assert actual.shape == expected.shape  # catches thinning or dropped rows
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=0)
    if mode == 1:
        assert actual[0, 4] == 0  # explicit contact row, not ten rows later
        assert actual[1, 0] < actual[0, 0]*1.00001
