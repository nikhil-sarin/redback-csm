CSM absorption
==============

Radio free-free absorption
--------------------------

All ``*_radio`` wrappers accept ``ffa="csm"``. This is **off by default**.
It integrates the model's unshocked density from the forward shock outward,
using the current expanded snapshot for homologous CSM. Finite profiles stop
at their outer edge; simple-mode winds retain their infinite outer wind.
Finite transport-converted winds require ``radio_density_mode="hydro"`` so
the absorption and emission use the same static finite shell as the dynamics.

The radial-screen approximation uses Rybicki & Lightman (1979),
*Radiative Processes in Astrophysics*, equation 5.18b:

.. math::

   \tau_\nu = 3.692\times10^8 T_e^{-1/2}\nu^{-3}
      (1-e^{-h\nu/kT_e})\bar g_{\rm ff} \langle Z^2\rangle
      {C x^2\over\mu_e\mu_i m_p^2}\int_{R_{\rm sh}}^{R_{\rm out}}\rho^2 dr.

All quantities are cgs; frequency is source-frame. This retains stimulated
emission rather than assuming a fixed frequency exponent. In the radio limit
the opacity is proportional to ``T**(-1.5) * nu**(-2) * gaunt_factor``.
The Gaunt factor is supplied, not calculated from exact atomic data.
See the `textbook <https://www.wiley.com/en-br/radiative-processes-in-astrophysics-p-9783527618187>`_.

Options and defaults:

* ``ffa_temperature=1e4``: unshocked electron temperature (K), not shock temperature.
* ``ffa_mu_e=1.18``, ``ffa_mu_i=1.30``: mass per free electron/ion in proton
  masses for the fully ionised composition. Use both equal to one for hydrogen.
* ``ffa_ionisation_fraction=1``: common fraction ``x`` multiplying both densities.
* ``ffa_gaunt_factor=10``, ``ffa_charge_squared=1``: thermally averaged Gaunt
  factor and effective ion charge-squared. Set these consistently with composition.
* ``ffa_clumping=1``: ``C=<rho**2>/<rho>**2`` for optically thin microclumps.
  Physical microclumping has ``C>=1`` and **increases** absorption.
* ``ffa_covering_fraction=1``: transmission is ``1-f + f*exp(-tau)``.
  Partial covering is phenomenological, not angular radiative transfer.

The existing ``log_tau_ff`` time-dependent external screen remains available
and multiplies this transmission when both are enabled. No thermal radio
emission, photoionisation calculation or feedback on the dynamics is added.
This is a radial column, not an impact-parameter integration over the source.

Large depths are expected for fully ionised dense winds. For a steady wind,
``A=mdot/(4*pi*vwind)``, the density-squared column is ``A**2/(3*R_sh**3)``.
With the defaults above, ``mdot=1e-5 Msun/yr``, ``vwind=20 km/s``, and
``R_sh=1.06e15 cm``, the depth is about 90 at rest-frame 9 GHz. At day 7 this
radius corresponds to a mean shock speed of about 17500 km/s; **day alone
does not specify the depth**. A phenomenological depth of 0.3 could instead
reflect ``x~sqrt(0.3/90)=0.058``, hotter gas, or incomplete covering.
These alternatives are degenerate and need independent physical constraints.

Density-grid consistency
------------------------

Use ``radio_density_mode="hydro"`` for radio or X-ray post-processing on the
same finite density grid as the dynamics. This selects 256 points for splines
unless ``n_points`` is specified, the appropriate 200/256-point grid for finite
power laws, zero density outside finite support, and the actual static grid
for transport-converted winds. Homologous profiles retain their expansion.
It also uses zero upstream velocity for the static transport wind conversion.
At requested observation epochs, the density is evaluated at the interpolated
shock position, rather than interpolating densities between stored times.

The default ``"legacy"`` retains existing predictions: a separate 500-point
spline grid, analytic power laws, and the old wind treatment. This compatibility
default is intentional; the hydro-matched option can change radio and X-ray
predictions and should be selected explicitly when reanalysing data.

X-ray absorption defaults
-------------------------

``absorb_csm=False`` remains the default. Unabsorbed model predictions are not
necessarily observable fluxes. When the integrated exterior model column
exceeds ``N_H=1e23 cm**-2`` and CSM absorption is disabled, an
``UnabsorbedCSMWarning`` is emitted once per model call (Python's standard
warning filter controls repetition). This diagnostic uses the hydro-matched
profile and ``mu_H=1.4``; it does not change the emission.

For dense-CSM comparisons to observations, consider ``absorb_csm=True`` with
``absorb=True`` and appropriate ``n_h_mw`` and ``n_h_host`` (in cm**-2).
All generated X-ray wrappers forward these options. The existing CSM attenuation
still uses ``csm_column_factor * rho(R_sh)*R_sh/(1.4*m_p)``, exact for an infinite
steady r^-2 wind but only a local approximation for shells. The warning instead
uses an integrated column and may therefore differ from that approximation.
The photoelectric prescription assumes an absorbing composition/ionisation
state, not a self-consistent photoionisation solution; a large total column
does not uniquely specify its X-ray opacity. Compton transfer at very large
columns is not modelled. ``absorb=False`` disables all absorption regardless
of the individual column settings.
