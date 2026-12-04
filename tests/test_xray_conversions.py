"""Independent spectral integrals and unit conversions for thermal X-rays."""
import numpy as np
import pytest

from redback_csm.xray import thermal_bremsstrahlung_xray, freefree_emission_measure_luminosity


def evaluate(**kwargs):
    params = dict(time_days=np.array([1., 2.]), shock_luminosity_cgs=np.array([1e42, 2e42]),
                  vshell_cgs=np.array([1e8, 2e8]), redshift=0.2, logepsx=-1.,
                  luminosity_distance_cm=1e27, normalization="shock_power", absorb=False)
    params.update(kwargs)
    return thermal_bremsstrahlung_xray(**params)


@pytest.mark.parametrize("output", ["luminosity", "band_luminosity", "flux", "band_flux"])
def test_band_against_exact_exponential_integral(output):
    kt = 3/16 * 0.62 * 1.67262192369e-24 * np.array([1e8, 2e8])**2 / 1.602176634e-9
    expected = np.array([1e41, 2e41]) * (np.exp(-0.3 * 1.2 / kt) - np.exp(-10 * 1.2 / kt))
    if "flux" in output:
        expected /= 4 * np.pi * 1e54
    np.testing.assert_allclose(evaluate(output_format=output, n_energy=4096), expected, rtol=2e-6)


def test_spectral_frequency_conversion_and_absorption():
    hz_per_kev = 1.602176634e-9 / 6.62607015e-27
    energy = np.array([1., 2.])
    spectral = evaluate(output_format="spectral_luminosity", energy_kev=energy)
    flux = evaluate(output_format="flux_density", frequency=energy * hz_per_kev)
    np.testing.assert_allclose(flux, spectral / (4*np.pi*1e54) / hz_per_kev * 1e26 * 1.2)
    absorbed = evaluate(output_format="spectral_luminosity", energy_kev=energy,
                        absorb=True, n_h_host=1e22)
    np.testing.assert_allclose(absorbed / spectral, np.exp(-2.4e-22*(energy*1.2)**-2.6*1e22))


def test_emission_measure_normalization_and_energy_cap():
    mass, rho, kt = 1e30, 1e-15, 2.
    expected = 1.426e-27 * 1.2 * np.sqrt(kt*1.602176634e-9/1.380649e-16)
    expected *= mass * 4*rho / (1.18*1.30*1.67262192369e-24**2)
    assert freefree_emission_measure_luminosity(mass, rho, kt) == pytest.approx(expected)
    args = dict(normalization="emission_measure", rho_csm_cgs=np.full(2, 1e-10),
                swept_csm_mass_cgs=np.full(2, 1e34))
    capped = evaluate(**args, max_xray_efficiency=0.1)
    np.testing.assert_allclose(capped, evaluate())
    assert np.all(evaluate(**args, max_xray_efficiency=-1) > capped)


@pytest.mark.parametrize("kwargs,match", [
    ({"normalization": "unknown"}, "normalization"),
    ({"output_format": "unknown"}, "output_format"),
    ({"e_min_kev": 10., "e_max_kev": 1.}, "e_min_kev"),
    ({"output_format": "flux_density"}, "energy_kev"),
])
def test_invalid_xray_requests(kwargs, match):
    with pytest.raises(ValueError, match=match):
        evaluate(**kwargs)
