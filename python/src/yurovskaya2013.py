"""Yurovskaya et al. (2013) short-wave saturation spectrum.

This module implements Appendix A of

    Yurovskaya, M. V., V. A. Dulov, B. Chapron, and V. N. Kudryavtsev
    (2013), Directional short wind wave spectra derived from the sea
    surface photography, JGR Oceans, 118, 4380-4394.

The equilibrium saturation spectrum is represented as

    B(k, phi) = Bw(k, phi) + Bpc(k, phi)

where Bw is the freely propagating wind-wave component and Bpc is the
bound parasitic-capillary component.  The implementation follows the
paper's Appendix A equations A1-A15 and keeps the empirical constants
visible in `ModelParams`.

Notes
-----
The paper prescribes the short-wave equilibrium range, not the full
low-wavenumber gravity-wave spectrum.  The optional Donelan/Elfouhaily
long-wave blending in equation A16 is intentionally not included here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

WIND_INPUT_YUROVSKAYA_A2 = "yurovskaya_a2"
WIND_INPUT_CP06_EQ6 = "cp06_eq6"
WIND_INPUT_MODES = (WIND_INPUT_YUROVSKAYA_A2, WIND_INPUT_CP06_EQ6)
DEFAULT_INVERSE_WAVE_AGE = 1.0


@dataclass(frozen=True)
class ModelParams:
    """Physical and empirical parameters for the Appendix A model."""

    g: float = 9.81
    rho_water: float = 1025.0
    rho_air: float = 1.225
    surface_tension: float = 0.074
    nu_water: float = 1.0e-6
    c_beta: float = 1.2e-3
    c_beta_mean: float = 0.03
    von_karman: float = 0.4
    charnock_constant: float = 0.011
    cp06_c_beta_scale: float = 2.0
    c_break: float = 4.5e-3
    ng: float = 10.0
    alpha0: float = 1.5e-3
    k_transition_factor: float = 0.25
    pc_low_factor: float = 1.5
    newton_iterations: int = 3
    rain_mixed_layer_depth: float = 0.19
    rain_eddy_constant: float = 0.2095
    rain_drop_min_diameter: float = 0.2e-3
    rain_drop_max_diameter: float = 8.0e-3
    rain_viscosity_floor: bool = True

    @property
    def gamma(self) -> float:
        """Surface tension divided by water density, m^3 s^-2."""

        return self.surface_tension / self.rho_water

    @property
    def k_star(self) -> float:
        """Wavenumber of minimum phase speed, sqrt(g/gamma)."""

        return np.sqrt(self.g / self.gamma)

    @property
    def k_break(self) -> float:
        """Transition wavenumber in A13, fixed to k_star / 4."""

        return self.k_transition_factor * self.k_star


def friction_velocity_from_u10(u10: float) -> float:
    """Neutral-drag estimate of friction velocity from U10.

    This is a convenience estimate for running the model when only U10 is
    available.  For production work, pass measured or externally modeled
    `ustar` directly to `spectrum`.
    """

    u10 = float(u10)
    cd = (0.8 + 0.065 * u10) * 1.0e-3
    return np.sqrt(cd) * u10


def wind_at_height_inverse_k(
    k: np.ndarray,
    ustar: float,
    *,
    z0: Optional[float] = None,
    kappa: float = 0.4,
) -> np.ndarray:
    """Neutral log wind at z = 1/k.

    If `z0` is not supplied, the Charnock relation with 0.011 is used.
    """

    k = np.asarray(k, dtype=float)
    if ustar <= 0.0:
        return np.zeros_like(k)
    if z0 is None:
        z0 = 0.011 * ustar**2 / 9.81
    z = 1.0 / np.maximum(k, np.finfo(float).tiny)
    return (ustar / kappa) * np.maximum(np.log(z / z0), 0.0)


def roughness_length_from_ustar(
    ustar: float,
    params: ModelParams = ModelParams(),
) -> float:
    """Charnock roughness length used when CP06 z0 is not observed."""

    if ustar <= 0.0:
        return 0.0
    return params.charnock_constant * float(ustar) ** 2 / params.g


def cp06_growth_coefficient(
    k: np.ndarray,
    ustar: float,
    params: ModelParams = ModelParams(),
    *,
    z0: Optional[float] = None,
) -> np.ndarray:
    """CP06/Stewart growth coefficient C_beta(k, z0).

    Contreras and Plant (2006) use

        C_beta = 2 (rho_air/rho_water) / kappa * ln(pi / (k z_c)),
        z_c = z0 exp(kappa c/u_*).

    The logarithm is evaluated without explicitly forming z_c to avoid
    overflow at very small friction velocity.
    """

    k = np.asarray(k, dtype=float)
    if ustar <= 0.0:
        return np.zeros_like(k)
    if z0 is None:
        z0 = roughness_length_from_ustar(ustar, params)
    if z0 <= 0.0:
        raise ValueError("z0 must be positive")
    log_pi_over_kzc = (
        np.log(np.pi / (k * float(z0)))
        - params.von_karman * phase_speed(k, params) / float(ustar)
    )
    return (
        params.cp06_c_beta_scale
        * (params.rho_air / params.rho_water)
        * log_pi_over_kzc
        / params.von_karman
    )


def cp06_direction_factor(phi: np.ndarray) -> np.ndarray:
    """CP06 Eq. 6 angular factor exp(-phi^2), with phi in [-pi, pi]."""

    phi = np.asarray(phi, dtype=float)
    wrapped = np.angle(np.exp(1j * phi))
    return np.exp(-(wrapped**2))


def omega(k: np.ndarray, params: ModelParams = ModelParams()) -> np.ndarray:
    """Gravity-capillary intrinsic frequency."""

    k = np.asarray(k, dtype=float)
    return np.sqrt(params.g * k + params.gamma * k**3)


def phase_speed(k: np.ndarray, params: ModelParams = ModelParams()) -> np.ndarray:
    return omega(k, params) / np.asarray(k, dtype=float)


def tuning_f(
    k: np.ndarray,
    cutoff: Optional[float] = None,
    params: ModelParams = ModelParams(),
) -> np.ndarray:
    """Smooth transition function used in A13 and A15."""

    k = np.asarray(k, dtype=float)
    if cutoff is None:
        cutoff = params.k_break
    return 0.5 * (1.0 + np.tanh(2.0 * (np.log(k) - np.log(cutoff))))


def n_exponent(k: np.ndarray, params: ModelParams = ModelParams()) -> np.ndarray:
    """Nonlinear dissipation exponent n(k/k*) from A12-A13."""

    f = tuning_f(k, params=params)
    inv_n = (1.0 - 1.0 / params.ng) * f + 1.0 / params.ng
    return 1.0 / inv_n


def alpha_threshold(k: np.ndarray, params: ModelParams = ModelParams()) -> np.ndarray:
    """Threshold saturation level alpha(k/k*) from A14."""

    n = n_exponent(k, params)
    return params.alpha0 * params.c_beta_mean ** (-1.0 / n)


def marshall_palmer_dsd(
    diameter: np.ndarray,
    rain_rate_mm_per_h: float,
) -> np.ndarray:
    """Marshall-Palmer drop-size distribution N(D, RR).

    Parameters
    ----------
    diameter:
        Drop diameter in meters.
    rain_rate_mm_per_h:
        Rain rate in mm/h.

    Returns
    -------
    Number concentration per unit volume per unit diameter [m^-4].

    Notes
    -----
    The standard Marshall-Palmer form is
    N(D) = 8000 exp(-Lambda D) [m^-3 mm^-1] with D in mm and
    Lambda = 4.1 RR^-0.21 [mm^-1].  This function converts it to SI.
    """

    diameter = np.asarray(diameter, dtype=float)
    rain_rate_mm_per_h = float(rain_rate_mm_per_h)
    if rain_rate_mm_per_h <= 0.0:
        return np.zeros_like(diameter)

    diameter_mm = diameter * 1.0e3
    lambda_per_mm = 4.1 * rain_rate_mm_per_h**-0.21
    return 8.0e6 * np.exp(-lambda_per_mm * diameter_mm)


def drop_terminal_velocity(diameter: np.ndarray) -> np.ndarray:
    """Raindrop terminal fall velocity W(D) [m/s].

    Atlas-type fit used in rain-sea-surface modeling, with D in meters.
    """

    diameter_mm = np.asarray(diameter, dtype=float) * 1.0e3
    return 9.43 * (1.0 - np.exp(-(diameter_mm / 1.77) ** 1.147))


def rain_layer_eddy_viscosity(
    rain_rate_mm_per_h: float,
    params: ModelParams = ModelParams(),
    *,
    num_drop_bins: int = 512,
) -> float:
    """Upper-layer rain eddy viscosity nu_e from Contreras and Plant.

    Implements their dimensional argument in equations 13-16:
    rainfall kinetic-energy flux is dissipated in a mixed layer of depth
    `rain_mixed_layer_depth`, with calibrated constant C = 0.2095.
    """

    rain_rate_mm_per_h = float(rain_rate_mm_per_h)
    if rain_rate_mm_per_h <= 0.0:
        return params.nu_water

    d = np.linspace(
        params.rain_drop_min_diameter,
        params.rain_drop_max_diameter,
        num_drop_bins,
    )
    n_d = marshall_palmer_dsd(d, rain_rate_mm_per_h)
    w = drop_terminal_velocity(d)
    energy_flux_by_diameter = n_d * (np.pi / 12.0) * params.rho_water * d**3 * w**3
    energy_length_weight = energy_flux_by_diameter * d
    velocity_scale = (
        np.trapz(energy_length_weight, d)
        / (params.rho_water * params.rain_mixed_layer_depth)
    ) ** (1.0 / 3.0)
    length_scale = np.trapz(energy_length_weight * d, d) / max(
        np.trapz(energy_length_weight, d),
        np.finfo(float).tiny,
    )
    nu_e = params.rain_eddy_constant * length_scale * velocity_scale
    if params.rain_viscosity_floor:
        return max(params.nu_water, nu_e)
    return nu_e


def rain_effective_viscosity(
    k: np.ndarray,
    rain_rate_mm_per_h: float,
    params: ModelParams = ModelParams(),
) -> np.ndarray:
    """Wave-number dependent effective viscosity nu_r(k) during rain.

    This is Nystuen's two-layer form used by Contreras and Plant
    (equations 11-12):

        nu_r = nu_e * (1 - exp(-2 k d_mix)) + nu_0 * exp(-2 k d_mix)

    where nu_e is the rain-driven upper-layer eddy viscosity and nu_0 is
    the background molecular viscosity.
    """

    k = np.asarray(k, dtype=float)
    nu_e = rain_layer_eddy_viscosity(rain_rate_mm_per_h, params)
    weight = np.exp(-2.0 * k * params.rain_mixed_layer_depth)
    return nu_e * (1.0 - weight) + params.nu_water * weight


def _viscosity_array(
    k: np.ndarray,
    params: ModelParams,
    rain_rate_mm_per_h: Optional[float],
    viscosity: Optional[np.ndarray | float],
) -> np.ndarray:
    """Resolve the viscosity used in the viscous dissipation term."""

    if viscosity is not None and rain_rate_mm_per_h is not None:
        raise ValueError("pass either viscosity or rain_rate_mm_per_h, not both")
    if viscosity is not None:
        nu = np.asarray(viscosity, dtype=float)
        if nu.ndim == 0:
            return np.full_like(k, float(nu))
        if nu.shape != k.shape:
            raise ValueError("viscosity must be scalar or have the same shape as k")
        return nu
    if rain_rate_mm_per_h is not None:
        return rain_effective_viscosity(k, rain_rate_mm_per_h, params)
    return np.full_like(k, params.nu_water)


def beta_growth(
    k: np.ndarray,
    phi: np.ndarray,
    ustar: float,
    params: ModelParams = ModelParams(),
    uk: Optional[np.ndarray] = None,
    wind_input: str = WIND_INPUT_YUROVSKAYA_A2,
) -> np.ndarray:
    """Wind growth rate beta(k, phi).

    ``wind_input='yurovskaya_a2'`` keeps the directional Yurovskaya
    Appendix A2 expression. ``wind_input='cp06_eq6'`` uses Contreras and
    Plant (2006) equation 6, including the Stewart C_beta(k, z0) and
    exp(-phi^2) directional factor.
    """

    k = np.asarray(k, dtype=float)
    phi = np.asarray(phi, dtype=float)
    wind_input = wind_input.lower()
    if wind_input not in WIND_INPUT_MODES:
        raise ValueError(f"wind_input must be one of {WIND_INPUT_MODES}")
    if uk is None:
        uk = wind_at_height_inverse_k(k, ustar)
    c = phase_speed(k, params)
    if wind_input == WIND_INPUT_CP06_EQ6:
        c_beta_cp06 = cp06_growth_coefficient(k, ustar, params)
        return (
            c_beta_cp06[..., None]
            * ustar**2
            / c[..., None] ** 2
            * cp06_direction_factor(phi)[None, :]
        )
    cos_phi = np.cos(phi)
    angular_factor = 1.0 + cos_phi**2
    beta = (
        params.c_beta
        * angular_factor
        * ustar
        * (uk[..., None] * cos_phi - c[..., None])
        / c[..., None] ** 2
    )
    return beta


def effective_beta(
    k: np.ndarray,
    phi: np.ndarray,
    ustar: float,
    params: ModelParams = ModelParams(),
    uk: Optional[np.ndarray] = None,
    viscosity: Optional[np.ndarray | float] = None,
    wind_input: str = WIND_INPUT_YUROVSKAYA_A2,
) -> np.ndarray:
    """Effective growth rate beta - 4 nu k^2 / omega in A1."""

    k = np.asarray(k, dtype=float)
    nu = params.nu_water if viscosity is None else np.asarray(viscosity, dtype=float)
    viscous = (4.0 * nu * k**2 / omega(k, params))[..., None]
    beta_wind = beta_growth(k, phi, ustar, params, uk, wind_input)
    return beta_wind - viscous


def pc_filter(k: np.ndarray, params: ModelParams = ModelParams()) -> np.ndarray:
    """Parasitic-capillary filter chi(k), equation A15."""

    kpc_low = params.pc_low_factor * params.k_star
    kpc_high = params.k_star**2 / params.k_break
    return tuning_f(k, kpc_low, params) - tuning_f(k, kpc_high, params)


def donelan_long_wave_spectrum(
    k: np.ndarray,
    phi: np.ndarray,
    *,
    u10: float,
    inverse_wave_age: float = DEFAULT_INVERSE_WAVE_AGE,
    kp_max: Optional[float] = None,
    wind_direction: float = 0.0,
    params: ModelParams = ModelParams(),
) -> dict[str, np.ndarray]:
    """Donelan et al. (1985)-style directional long-wave spectrum.

    The returned `B_long` is a directional saturation spectrum compatible
    with this module's `B(k, phi)`.  The implementation uses the Donelan
    f^-4 frequency-spectrum form with peak enhancement and a sech^2
    directional spreading.  `inverse_wave_age = U10 / cp` sets the peak
    phase speed and therefore the peak wavenumber.
    """

    k = np.asarray(k, dtype=float)
    phi = np.asarray(phi, dtype=float)
    if u10 <= 0.0:
        zeros = np.zeros((len(k), len(phi)), dtype=float)
        return {"B_long": zeros, "S_long": zeros, "B0_long": np.zeros_like(k), "kp": np.nan}

    cp = float(u10) / float(inverse_wave_age)
    kp_uncapped = params.g / cp**2
    kp = min(kp_uncapped, float(kp_max)) if kp_max is not None else kp_uncapped
    omega_p = np.sqrt(params.g * kp)
    w = np.sqrt(params.g * k)
    x = np.maximum(w / omega_p, np.finfo(float).tiny)

    alpha = 0.006 * inverse_wave_age**0.55
    gamma = np.where(
        inverse_wave_age <= 1.0,
        1.7,
        np.minimum(1.7 + 6.0 * np.log10(inverse_wave_age), 6.0),
    )
    sigma = 0.08 * (1.0 + 4.0 * inverse_wave_age**-3)
    peak_shape = np.exp(-((x - 1.0) ** 2) / (2.0 * sigma**2))
    energy_omega = (
        alpha
        * params.g**2
        / (omega_p * w**4)
        * np.exp(-(omega_p / w) ** 4)
        * gamma**peak_shape
    )

    domega_dk = 0.5 * params.g / w
    s0_k = energy_omega * domega_dk
    b0_long = k**4 * s0_k

    spread_beta = np.where(
        x < 0.95,
        2.61 * np.maximum(x, 0.56) ** 1.3,
        np.where(x < 1.6, 2.28 * x**-1.3, 1.24),
    )
    angle = np.angle(np.exp(1j * (phi[None, :] - wind_direction)))
    directional = 0.5 * spread_beta[:, None] / np.cosh(spread_beta[:, None] * angle) ** 2
    norm = np.trapz(directional, phi, axis=1)
    directional = directional / np.maximum(norm[:, None], np.finfo(float).tiny)

    b_long = b0_long[:, None] * directional
    return {
        "B_long": b_long,
        "S_long": b_long / k[:, None] ** 4,
        "B0_long": b0_long,
        "kp": kp,
        "kp_uncapped": kp_uncapped,
        "kp_max": kp_max,
    }


def blend_long_short_spectrum(
    short_out: dict[str, np.ndarray],
    *,
    u10: float,
    inverse_wave_age: float = DEFAULT_INVERSE_WAVE_AGE,
    kp_max: Optional[float] = None,
    k_cut_factor: float = 10.0,
    blend_width: float = 3.0,
    wind_direction: float = 0.0,
    params: ModelParams = ModelParams(),
) -> dict[str, np.ndarray]:
    """Blend Donelan long waves with Yurovskaya short waves.

    `B_total = W_long * B_long + (1 - W_long) * B_short`, where the
    transition is centered at `k_cut_factor * kp`.
    """

    k = short_out["k"]
    phi = short_out["phi"]
    long_out = donelan_long_wave_spectrum(
        k,
        phi,
        u10=u10,
        inverse_wave_age=inverse_wave_age,
        kp_max=kp_max,
        wind_direction=wind_direction,
        params=params,
    )
    kp = long_out["kp"]
    if np.isfinite(kp) and kp > 0.0:
        k_cut = k_cut_factor * kp
        w_long = 0.5 * (1.0 - np.tanh(blend_width * np.log(k / k_cut)))
    else:
        k_cut = np.nan
        w_long = np.zeros_like(k)

    out = dict(short_out)
    out["B_short"] = short_out["B"]
    out["B_long"] = long_out["B_long"]
    out["B_total"] = w_long[:, None] * long_out["B_long"] + (1.0 - w_long[:, None]) * short_out["B"]
    out["B"] = out["B_total"]
    out["long_weight"] = w_long
    out["kp_long"] = kp
    out["kp_long_uncapped"] = long_out["kp_uncapped"]
    out["kp_long_max"] = long_out["kp_max"]
    out["k_cut_long_short"] = k_cut
    return out


def _interp_logk(values: np.ndarray, k_grid: np.ndarray, k_target: np.ndarray) -> np.ndarray:
    """Interpolate a 2-D (k, phi) array along log(k)."""

    log_grid = np.log(k_grid)
    log_target = np.log(k_target)
    out = np.empty((len(k_target), values.shape[1]), dtype=float)
    for j in range(values.shape[1]):
        out[:, j] = np.interp(log_target, log_grid, values[:, j], left=0.0, right=0.0)
    return out


def _breaking_source_wind(
    k: np.ndarray,
    phi: np.ndarray,
    bw: np.ndarray,
    beta_eff: np.ndarray,
    params: ModelParams,
) -> np.ndarray:
    """Generation of freely propagating waves by longer breakers, A4."""

    logk = np.log(k)
    dphi = 2.0 * np.pi / len(phi)
    integrand = omega(k, params)[:, None] * np.maximum(beta_eff, 0.0) * np.maximum(bw, 0.0)
    source = np.zeros_like(bw)

    for i, ki in enumerate(k):
        upper = min(ki / 10.0, params.k_break)
        if upper <= k[0]:
            continue
        mask = k <= upper
        if np.count_nonzero(mask) < 2:
            continue
        integral = np.trapz(np.sum(integrand[mask], axis=1) * dphi, logk[mask])
        source[i, :] = params.c_break * integral / omega(ki, params)

    return source


def _solve_bw(
    k: np.ndarray,
    phi: np.ndarray,
    ustar: float,
    params: ModelParams,
    uk: Optional[np.ndarray],
    viscosity: np.ndarray,
    wind_input: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve A1 for Bw using the A6-A10 first guess and Newton steps."""

    beta_eff = effective_beta(k, phi, ustar, params, uk, viscosity, wind_input)
    n = n_exponent(k, params)[:, None]
    alpha = alpha_threshold(k, params)[:, None]

    bw = np.maximum(alpha * np.maximum(beta_eff, 0.0) ** (1.0 / n), 0.0)

    for _ in range(params.newton_iterations):
        qwb = _breaking_source_wind(k, phi, bw, beta_eff, params)

        b_down = alpha * np.maximum(beta_eff, 0.0) ** (1.0 / n)
        b_cross = alpha ** (n / (n + 1.0)) * np.maximum(qwb, 0.0) ** (1.0 / (n + 1.0))
        b_up = np.where(beta_eff < 0.0, -qwb / np.minimum(beta_eff, -1.0e-30), 0.0)
        first_guess = np.maximum(b_down, np.minimum(b_cross, b_up))

        bw = np.where(bw > 0.0, bw, first_guess)
        q = beta_eff * bw - bw * (bw / alpha) ** n + qwb
        dq = beta_eff - (n + 1.0) * (bw / alpha) ** n
        bw = np.maximum(bw - q / np.where(np.abs(dq) > 1.0e-30, dq, -1.0e-30), 0.0)

    return bw, _breaking_source_wind(k, phi, bw, beta_eff, params)


def _parasitic_source(k: np.ndarray, bw: np.ndarray, params: ModelParams) -> np.ndarray:
    """Parasitic capillary source Qpc_b(k), equation A3.

    The carrying wave is evaluated at K = k_star^2 / k.
    """

    k_carrier = params.k_star**2 / k
    bw_at_k = _interp_logk(bw, k, k_carrier)
    alpha_at_k = alpha_threshold(k_carrier, params)[:, None]
    n_at_k = n_exponent(k_carrier, params)[:, None]
    return pc_filter(k, params)[:, None] * bw_at_k * (bw_at_k / alpha_at_k) ** n_at_k


def spectrum(
    k: np.ndarray,
    *,
    phi: Optional[np.ndarray] = None,
    u10: Optional[float] = None,
    ustar: Optional[float] = None,
    uk: Optional[np.ndarray] = None,
    rain_rate_mm_per_h: Optional[float] = None,
    viscosity: Optional[np.ndarray | float] = None,
    params: ModelParams = ModelParams(),
    wind_input: str = WIND_INPUT_YUROVSKAYA_A2,
) -> dict[str, np.ndarray]:
    """Compute Bw, Bpc, and B = Bw + Bpc.

    Parameters
    ----------
    k:
        Increasing wavenumber grid [rad/m].
    phi:
        Direction angle from the downwind direction [rad].  If omitted,
        a 1-degree grid over [0, 2*pi) is used.
    u10, ustar:
        Supply either wind speed at 10 m or friction velocity.  Passing
        measured `ustar` is preferable.
    uk:
        Optional mean wind speed at z = 1/k for each k.  If omitted, a
        neutral log profile is used.
    rain_rate_mm_per_h:
        Optional rain rate [mm/h].  When supplied, the water viscosity in
        the viscous dissipation term is replaced by the Contreras and
        Plant rain-induced effective viscosity nu_r(k).
    viscosity:
        Optional scalar or k-dependent viscosity [m^2/s] to use directly
        in the viscous dissipation term.  Cannot be combined with
        `rain_rate_mm_per_h`.
    wind_input:
        Wind growth expression. ``'yurovskaya_a2'`` is the default and
        uses the directional Appendix A2 expression. ``'cp06_eq6'`` uses
        Contreras and Plant (2006) equation 6 with C_beta(k, z0) and its
        directional factor.

    Returns
    -------
    dict with keys:
        k, phi, Bw, Bpc, B, Qwb, Qpc, n, alpha, chi, viscosity
    """

    k = np.asarray(k, dtype=float)
    if np.any(k <= 0.0) or np.any(np.diff(k) <= 0.0):
        raise ValueError("k must be a strictly increasing positive array")

    if phi is None:
        phi = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    else:
        phi = np.asarray(phi, dtype=float)

    if ustar is None:
        if u10 is None:
            raise ValueError("pass either u10 or ustar")
        ustar = friction_velocity_from_u10(u10)

    if uk is not None:
        uk = np.asarray(uk, dtype=float)
        if uk.shape != k.shape:
            raise ValueError("uk must have the same shape as k")

    wind_input = wind_input.lower()
    if wind_input not in WIND_INPUT_MODES:
        raise ValueError(f"wind_input must be one of {WIND_INPUT_MODES}")

    nu = _viscosity_array(k, params, rain_rate_mm_per_h, viscosity)
    bw, qwb = _solve_bw(k, phi, float(ustar), params, uk, nu, wind_input)
    qpc = _parasitic_source(k, bw, params)
    alpha = alpha_threshold(k, params)[:, None]
    visc = (4.0 * nu * k**2 / omega(k, params))[:, None]
    bpc = 0.5 * alpha * (-visc + np.sqrt(visc**2 + 4.0 * qpc / alpha))

    return {
        "k": k,
        "phi": phi,
        "Bw": bw,
        "Bpc": bpc,
        "B": bw + bpc,
        "Qwb": qwb,
        "Qpc": qpc,
        "n": n_exponent(k, params),
        "alpha": alpha_threshold(k, params),
        "chi": pc_filter(k, params),
        "viscosity": nu,
        "wind_input": wind_input,
    }


def omnidirectional(component: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Integrate a directional saturation spectrum over direction."""

    return np.trapz(component, phi, axis=1)
