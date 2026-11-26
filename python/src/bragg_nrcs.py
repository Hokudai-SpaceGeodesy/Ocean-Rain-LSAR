"""First-order Bragg NRCS from the Yurovskaya saturation spectrum.

The functions here use the short-wave saturation spectrum from
`yurovskaya2013.spectrum` and compute a simple small-perturbation/Bragg
normalized radar cross section for a monostatic radar.

(Modified on Aug 1, 2026)
Optional long-wave tilting is included, but hydrodynamic modulation is not.
Optional rain ring waves and an empirical breaking-wave/whitecap contribution can be added to the Bragg NRCS.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import jv

from yurovskaya2013 import (
    DEFAULT_INVERSE_WAVE_AGE,
    ModelParams,
    WIND_INPUT_CP06_EQ6,
    WIND_INPUT_MODES,
    WIND_INPUT_YUROVSKAYA_A2,
    cp06_direction_factor,
    cp06_growth_coefficient,
    donelan_long_wave_spectrum,
    drop_terminal_velocity,
    marshall_palmer_dsd,
    omega,
    phase_speed,
    rain_effective_viscosity,
    wind_at_height_inverse_k,
)


@dataclass(frozen=True)
class RadarParams:
    """Radar and dielectric parameters for NRCS calculation."""

    wavelength: float = 0.23
    relative_permittivity: complex = 70.0 - 40.0j
    bragg_constant: float = 16.0 * np.pi

    @property
    def electromagnetic_wavenumber(self) -> float:
        return 2.0 * np.pi / self.wavelength


@dataclass(frozen=True)
class RingWaveParams:
    """Contreras and Plant ring-wave model parameters."""

    start_time: float = 0.2
    max_age: float = 4.0
    impulse_diameter_ratio: float = 5.5
    num_drop_bins: int = 512


@dataclass(frozen=True)
class BreakingWaveParams:
    """Empirical breaking-wave NRCS parameters.

    The added term is a non-Bragg contribution

        sigma0_break = W(U10) * sigma0_ref * cos(theta)^p

    where W follows a Monahan-style whitecap fraction.  The coefficients are
    deliberately exposed because the breaking contribution is much less
    constrained than the Bragg term and should be tuned to the frequency,
    incidence range, and data set being compared.
    """

    whitecap_coefficient: float = 3.84e-6
    whitecap_exponent: float = 3.41
    wind_threshold: float = 0.0
    max_whitecap_fraction: float = 0.5
    reference_nrcs_db: float = -5.0
    incidence_power: float = 1.0
    upwind_modulation: float = 0.0
    vv_scale: float = 1.0
    hh_scale: float = 1.0


def bragg_wavenumber(
    incidence_angle: np.ndarray | float,
    radar: RadarParams = RadarParams(),
    *,
    degrees: bool = True,
) -> np.ndarray:
    """Bragg resonant ocean wavenumber for monostatic backscatter."""

    theta = np.deg2rad(incidence_angle) if degrees else np.asarray(incidence_angle)
    return 2.0 * radar.electromagnetic_wavenumber * np.sin(theta)


def bragg_polarization_factor(
    incidence_angle: np.ndarray | float,
    polarization: str,
    radar: RadarParams = RadarParams(),
    *,
    degrees: bool = True,
) -> np.ndarray:
    """First-order electromagnetic Bragg coefficient for VV or HH."""

    theta = np.deg2rad(incidence_angle) if degrees else np.asarray(incidence_angle)
    eps = radar.relative_permittivity
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)
    root = np.sqrt(eps - sin_theta**2)

    pol = polarization.lower()
    if pol == "hh":
        return (eps - 1.0) / (cos_theta + root) ** 2
    if pol == "vv":
        numerator = (eps - 1.0) * (eps * (1.0 + sin_theta**2) - sin_theta**2)
        return numerator / (eps * cos_theta + root) ** 2
    raise ValueError("polarization must be 'VV' or 'HH'")


def whitecap_fraction(
    u10: np.ndarray | float,
    params: BreakingWaveParams = BreakingWaveParams(),
) -> np.ndarray:
    """Monahan-style whitecap fraction used for the breaking-wave term."""

    wind_excess = np.maximum(np.asarray(u10, dtype=float) - params.wind_threshold, 0.0)
    fraction = params.whitecap_coefficient * wind_excess**params.whitecap_exponent
    return np.clip(fraction, 0.0, params.max_whitecap_fraction)


def breaking_wave_nrcs(
    incidence_angle: np.ndarray | float,
    *,
    u10: np.ndarray | float,
    polarization: str,
    look_azimuth: float = 0.0,
    params: BreakingWaveParams = BreakingWaveParams(),
    degrees: bool = True,
) -> dict[str, np.ndarray]:
    """Empirical additive NRCS from breaking waves/whitecaps.

    This is a compact non-Bragg term intended for sensitivity tests.  It is
    added in linear sigma0 space by `nrcs_from_spectrum` when requested.
    """

    theta = np.deg2rad(incidence_angle) if degrees else np.asarray(incidence_angle)
    pol = polarization.lower()
    if pol == "vv":
        pol_scale = params.vv_scale
    elif pol == "hh":
        pol_scale = params.hh_scale
    else:
        raise ValueError("polarization must be 'VV' or 'HH'")

    wcap = whitecap_fraction(u10, params)
    sigma_ref = 10.0 ** (params.reference_nrcs_db / 10.0)
    incidence_shape = np.maximum(np.cos(theta), 0.0) ** params.incidence_power
    azimuth_shape = 1.0 + params.upwind_modulation * np.cos(look_azimuth) ** 2
    sigma0 = wcap * sigma_ref * incidence_shape * azimuth_shape * pol_scale
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma0_db = np.where(sigma0 > 0.0, 10.0 * np.log10(sigma0), -np.inf)

    return {
        "sigma0": sigma0,
        "sigma0_db": sigma0_db,
        "whitecap_fraction": wcap,
    }


def long_wave_slope_variance(
    spectrum_out: dict[str, np.ndarray],
    *,
    look_azimuth: float = 0.0,
    u10: float | None = None,
    inverse_wave_age: float = DEFAULT_INVERSE_WAVE_AGE,
    kp_max: float | None = None,
    max_tilt_wavenumber: float | None = 10.0,
    num_tilt_wavenumbers: int = 600,
    model_params: ModelParams = ModelParams(),
) -> float:
    """Return incidence-plane long-wave mean square slope.

    The slope component is taken in the radar look direction:

        mss_look = integral k^2 cos(phi - look_azimuth)^2 S_long(k, phi) dk dphi

    If `spectrum_out` already contains `S_long`, it is used directly.
    Otherwise a Donelan long-wave spectrum is generated from `u10` and
    `inverse_wave_age`.
    """

    phi = np.asarray(spectrum_out["phi"], dtype=float)
    if "S_long" in spectrum_out:
        k = np.asarray(spectrum_out["k"], dtype=float)
        s_long = np.asarray(spectrum_out["S_long"], dtype=float)
        if max_tilt_wavenumber is not None:
            keep = k <= float(max_tilt_wavenumber)
            k = k[keep]
            s_long = s_long[keep, :]
    else:
        if u10 is None:
            raise ValueError(
                "u10 is required for long-wave tilt when spectrum_out has no S_long"
            )
        k_upper = (
            float(max_tilt_wavenumber)
            if max_tilt_wavenumber is not None
            else float(np.max(spectrum_out["k"]))
        )
        k = np.geomspace(1.0e-3, k_upper, int(num_tilt_wavenumbers))
        long_out = donelan_long_wave_spectrum(
            k,
            phi,
            u10=u10,
            inverse_wave_age=inverse_wave_age,
            kp_max=kp_max,
            params=model_params,
        )
        s_long = long_out["S_long"]

    if k.size == 0:
        return 0.0

    angle = np.angle(np.exp(1j * (phi - look_azimuth)))
    directional_weight = np.cos(angle) ** 2
    integrand = k[:, None] ** 2 * s_long * directional_weight[None, :]
    by_k = np.trapz(integrand, phi, axis=1)
    return float(np.trapz(by_k, k))


def _gaussian_tilt_average(
    spectrum_out: dict[str, np.ndarray],
    theta: np.ndarray,
    tilt_mss: float,
    *,
    polarization: str,
    look_azimuth: float,
    component: str,
    radar: RadarParams,
    include_ring_waves: bool,
    rain_rate_mm_per_h: float,
    model_params: ModelParams,
    ring_params: RingWaveParams,
    fill_value: float,
    bragg_directions: str,
    method: str = "grid",
    num_points: int = 101,
    grid_std: float = 5.0,
) -> np.ndarray:
    """Average Bragg NRCS over a Gaussian incidence-plane slope PDF."""

    tilt_mss = max(float(tilt_mss), 0.0)
    if tilt_mss <= 0.0:
        sigma0, _, _ = _bragg_sigma0_for_theta(
            spectrum_out,
            theta,
            polarization=polarization,
            look_azimuth=look_azimuth,
            component=component,
            radar=radar,
            include_ring_waves=include_ring_waves,
            rain_rate_mm_per_h=rain_rate_mm_per_h,
            model_params=model_params,
            ring_params=ring_params,
            fill_value=fill_value,
            bragg_directions=bragg_directions,
        )
        return sigma0

    method = method.lower()
    if method == "hermite":
        nodes, weights = np.polynomial.hermite.hermgauss(int(num_points))
        slopes = np.sqrt(2.0 * tilt_mss) * nodes
        weights = weights / np.sqrt(np.pi)
    elif method == "grid":
        count = max(int(num_points), 3)
        if count % 2 == 0:
            count += 1
        slope_std = np.sqrt(tilt_mss)
        slopes = np.linspace(
            -float(grid_std) * slope_std,
            float(grid_std) * slope_std,
            count,
        )
        pdf = np.exp(-0.5 * (slopes / slope_std) ** 2)
        trapz_weights = np.ones_like(slopes)
        trapz_weights[0] = 0.5
        trapz_weights[-1] = 0.5
        delta = slopes[1] - slopes[0]
        weights = pdf * trapz_weights * delta
        weights = weights / np.sum(weights)
    else:
        raise ValueError("tilt_integration must be 'grid' or 'hermite'")

    sigma0_avg = np.zeros_like(theta, dtype=float)
    for slope, weight in zip(slopes, weights):
        local_theta = theta - slope
        sigma_local, _, _ = _bragg_sigma0_for_theta(
            spectrum_out,
            local_theta,
            polarization=polarization,
            look_azimuth=look_azimuth,
            component=component,
            radar=radar,
            include_ring_waves=include_ring_waves,
            rain_rate_mm_per_h=rain_rate_mm_per_h,
            model_params=model_params,
            ring_params=ring_params,
            fill_value=0.0,
            bragg_directions=bragg_directions,
        )
        sigma0_avg = sigma0_avg + float(weight) * np.nan_to_num(sigma_local)
    return sigma0_avg


def _combine_bragg_directions(
    spectrum_out: dict[str, np.ndarray],
    component: str,
    k_sample: np.ndarray,
    phi_target: np.ndarray,
    *,
    bragg_directions: str,
    fill_value: float,
) -> np.ndarray:
    b_forward = _interp_directional_spectrum(
        spectrum_out["k"],
        spectrum_out["phi"],
        spectrum_out[component],
        k_sample,
        phi_target,
        fill_value=fill_value,
    )
    if bragg_directions == "one_sided":
        return b_forward

    b_reverse = _interp_directional_spectrum(
        spectrum_out["k"],
        spectrum_out["phi"],
        spectrum_out[component],
        k_sample,
        phi_target + np.pi,
        fill_value=fill_value,
    )
    if bragg_directions == "two_sided_sum":
        return b_forward + b_reverse
    if bragg_directions == "two_sided_mean":
        return 0.5 * (b_forward + b_reverse)
    raise ValueError(
        "bragg_directions must be one of "
        "('one_sided', 'two_sided_sum', 'two_sided_mean')"
    )


def _bragg_sigma0_for_theta(
    spectrum_out: dict[str, np.ndarray],
    theta: np.ndarray,
    *,
    polarization: str,
    look_azimuth: float,
    component: str,
    radar: RadarParams,
    include_ring_waves: bool,
    rain_rate_mm_per_h: float,
    model_params: ModelParams,
    ring_params: RingWaveParams,
    fill_value: float,
    bragg_directions: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return Bragg sigma0, Bragg saturation, and height spectrum for theta [rad]."""

    k_bragg = bragg_wavenumber(theta, radar, degrees=False)
    valid_bragg = (k_bragg > 0.0) & (theta > 0.0) & (theta < 0.5 * np.pi)
    k_sample = np.where(valid_bragg, k_bragg, spectrum_out["k"][0])
    b_bragg = _combine_bragg_directions(
        spectrum_out,
        component,
        k_sample,
        np.full_like(k_bragg, look_azimuth, dtype=float),
        bragg_directions=bragg_directions,
        fill_value=fill_value,
    )
    b_bragg = np.where(valid_bragg, b_bragg, fill_value)
    height_spectrum = np.where(valid_bragg, b_bragg / k_bragg**4, fill_value)
    if include_ring_waves:
        height_spectrum = height_spectrum + ring_wave_height_spectrum(
            k_sample,
            rain_rate_mm_per_h,
            model_params=model_params,
            ring_params=ring_params,
        )
        height_spectrum = np.where(valid_bragg, height_spectrum, fill_value)

    g_pol = bragg_polarization_factor(theta, polarization, radar, degrees=False)
    sigma0 = (
        radar.bragg_constant
        * radar.electromagnetic_wavenumber**4
        * np.cos(theta) ** 4
        * np.abs(g_pol) ** 2
        * height_spectrum
    )
    return sigma0, b_bragg, height_spectrum


def ring_wave_height_spectrum(
    k: np.ndarray | float,
    rain_rate_mm_per_h: float,
    *,
    model_params: ModelParams = ModelParams(),
    ring_params: RingWaveParams = RingWaveParams(),
) -> np.ndarray:
    """Rain-generated ring-wave height spectrum from Contreras and Plant.

    Implements their equation 21 with the tuned limits from section 3.4:
    the age integral runs from 0.2 s to 4 s and the effective impulse
    diameter is 5.5 times the drop diameter.  The returned spectrum is an
    isotropic 2-D height spectrum contribution evaluated at wavenumber `k`.
    """

    k = np.asarray(k, dtype=float)
    rr = float(rain_rate_mm_per_h)
    if rr <= 0.0:
        return np.zeros_like(k)

    d = np.linspace(
        model_params.rain_drop_min_diameter,
        model_params.rain_drop_max_diameter,
        ring_params.num_drop_bins,
    )
    n_d = marshall_palmer_dsd(d, rr)
    w_drop = drop_terminal_velocity(d)
    rimp = ring_params.impulse_diameter_ratio
    d_impulse = rimp * d

    kd = k[..., None] * d_impulse[None, :] / 2.0
    bessel = jv(2, kd)
    impulse_factor = rimp**-4
    drop_integrand = n_d[None, :] * w_drop[None, :] * d[None, :] ** 3 * bessel**2
    drop_integral = impulse_factor * np.trapz(drop_integrand, d, axis=-1)

    nu_r = rain_effective_viscosity(k, rr, model_params)
    decay_rate = 4.0 * nu_r * k**2
    time_integral = (
        np.exp(-decay_rate * ring_params.start_time)
        - np.exp(-decay_rate * ring_params.max_age)
    ) / np.maximum(2.0 * decay_rate, np.finfo(float).tiny)

    return (
        64.0
        * omega(k, model_params) ** 2
        / (9.0 * model_params.g**2 * k**4)
        * drop_integral
        * time_integral
    )


def bragg_effective_growth_rate(
    incidence_angle: np.ndarray | float,
    *,
    ustar: float,
    rain_rate_mm_per_h: float = 0.0,
    look_azimuth: float = 0.0,
    radar: RadarParams = RadarParams(),
    model_params: ModelParams = ModelParams(),
    zero_wind_input: bool = False,
    wind_input: str = WIND_INPUT_YUROVSKAYA_A2,
    bragg_directions: str = "two_sided_mean",
    degrees: bool = True,
) -> np.ndarray:
    """Physical effective growth rate at the Bragg wavenumber [1/s].

    The Yurovskaya balance uses the dimensionless factor
    beta_eff = beta_wind - 4 nu k^2 / omega.  For a finite-time
    exponential approximation, this function returns omega * beta_eff.
    Rain enters through the Contreras and Plant effective viscosity.
    ``wind_input='cp06_eq6'`` uses Contreras and Plant (2006) equation 6,
    including C_beta(k, z0) and the exp(-phi^2) directional factor.
    The default ``bragg_directions='two_sided_mean'`` averages the effective
    growth rate for Bragg waves propagating along ``look_azimuth`` and
    ``look_azimuth + pi``.  This is a diagnostic beta-rate average; for a
    finite-time NRCS modulation, applying each directional component before
    averaging is more exact when the two spectral components differ.
    """

    theta = np.deg2rad(incidence_angle) if degrees else np.asarray(incidence_angle)
    k_bragg = bragg_wavenumber(theta, radar, degrees=False)
    valid = k_bragg > 0.0
    k_safe = np.where(valid, k_bragg, 1.0)

    wind_input = wind_input.lower()
    if wind_input not in WIND_INPUT_MODES:
        raise ValueError(f"wind_input must be one of {WIND_INPUT_MODES}")
    bragg_directions = bragg_directions.lower()
    if bragg_directions not in {"one_sided", "two_sided_mean"}:
        raise ValueError("bragg_directions must be 'one_sided' or 'two_sided_mean'")
    c = phase_speed(k_safe, model_params)
    if wind_input == WIND_INPUT_CP06_EQ6:
        cp06_base = cp06_growth_coefficient(k_safe, ustar, model_params) * ustar**2 / c**2
        if zero_wind_input:
            cp06_base = np.zeros_like(k_safe, dtype=float)
    else:
        if zero_wind_input:
            beta_wind = np.zeros_like(k_safe, dtype=float)
        else:
            uk = wind_at_height_inverse_k(k_safe, ustar)
            cos_phi = np.cos(look_azimuth)
            beta_forward = (
                model_params.c_beta
                * (1.0 + cos_phi**2)
                * ustar
                * (uk * cos_phi - c)
                / c**2
            )
            if bragg_directions == "two_sided_mean":
                cos_reverse = -cos_phi
                beta_reverse = (
                    model_params.c_beta
                    * (1.0 + cos_reverse**2)
                    * ustar
                    * (uk * cos_reverse - c)
                    / c**2
                )
                beta_wind = 0.5 * (beta_forward + beta_reverse)
            else:
                beta_wind = beta_forward
    if rain_rate_mm_per_h > 0.0:
        nu = rain_effective_viscosity(k_safe, rain_rate_mm_per_h, model_params)
    else:
        nu = model_params.nu_water
    viscous = 4.0 * nu * k_safe**2 / omega(k_safe, model_params)
    if wind_input == WIND_INPUT_CP06_EQ6:
        beta_forward = cp06_base * cp06_direction_factor(look_azimuth)
        if bragg_directions == "two_sided_mean":
            beta_reverse = cp06_base * cp06_direction_factor(look_azimuth + np.pi)
            beta_eff = 0.5 * (beta_forward + beta_reverse) - viscous
        else:
            beta_eff = beta_forward - viscous
    else:
        beta_eff = beta_wind - viscous
    return np.where(valid, omega(k_safe, model_params) * beta_eff, np.nan)


def apply_effective_time_modulation(
    sigma0: np.ndarray | float,
    beta_rate: np.ndarray | float,
    tau_eff: float,
) -> dict[str, np.ndarray]:
    """Apply sigma_mod = sigma0 * exp(beta_rate * tau_eff)."""

    sigma_mod = np.asarray(sigma0, dtype=float) * np.exp(np.asarray(beta_rate) * tau_eff)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_mod_db = np.where(sigma_mod > 0.0, 10.0 * np.log10(sigma_mod), -np.inf)
    return {"sigma0_mod": sigma_mod, "sigma0_mod_db": sigma_mod_db}


def _interp_directional_spectrum(
    k: np.ndarray,
    phi: np.ndarray,
    values: np.ndarray,
    k_target: np.ndarray,
    phi_target: np.ndarray,
    *,
    fill_value: float = np.nan,
) -> np.ndarray:
    """Interpolate a directional spectrum on log(k) and periodic phi."""

    k = np.asarray(k, dtype=float)
    phi = np.mod(np.asarray(phi, dtype=float), 2.0 * np.pi)
    values = np.asarray(values, dtype=float)
    k_target = np.asarray(k_target, dtype=float)
    phi_target = np.mod(np.asarray(phi_target, dtype=float), 2.0 * np.pi)

    order = np.argsort(phi)
    phi_sorted = phi[order]
    values_sorted = values[:, order]
    phi_extended = np.concatenate([phi_sorted, phi_sorted[:1] + 2.0 * np.pi])
    values_extended = np.concatenate([values_sorted, values_sorted[:, :1]], axis=1)

    out = np.empty(np.broadcast_shapes(k_target.shape, phi_target.shape), dtype=float)
    kt = np.broadcast_to(k_target, out.shape)
    pt = np.broadcast_to(phi_target, out.shape)

    logk = np.log(k)
    for index in np.ndindex(out.shape):
        if kt[index] < k[0] or kt[index] > k[-1]:
            out[index] = fill_value
            continue
        by_k = np.array(
            [
                np.interp(pt[index], phi_extended, row)
                for row in values_extended
            ]
        )
        out[index] = np.interp(np.log(kt[index]), logk, by_k)
    return out


def nrcs_from_spectrum(
    spectrum_out: dict[str, np.ndarray],
    incidence_angle: np.ndarray | float,
    *,
    polarization: str,
    look_azimuth: float = 0.0,
    component: str = "B",
    radar: RadarParams = RadarParams(),
    include_ring_waves: bool = False,
    rain_rate_mm_per_h: float = 0.0,
    model_params: ModelParams = ModelParams(),
    ring_params: RingWaveParams = RingWaveParams(),
    include_breaking_waves: bool = False,
    u10_breaking: float | None = None,
    breaking_params: BreakingWaveParams = BreakingWaveParams(),
    include_long_wave_tilt: bool = False,
    u10_tilt: float | None = None,
    inverse_wave_age_tilt: float = DEFAULT_INVERSE_WAVE_AGE,
    kp_max_tilt: float | None = None,
    tilt_mss: float | None = None,
    tilt_k_max: float | None = 10.0,
    tilt_num_points: int = 101,
    tilt_integration: str = "grid",
    tilt_grid_std: float = 5.0,
    degrees: bool = True,
    fill_value: float = np.nan,
    bragg_directions: str = "two_sided_mean",
) -> dict[str, np.ndarray]:
    """Compute Bragg NRCS from a Yurovskaya spectrum output.

    Parameters
    ----------
    spectrum_out:
        Result returned by `yurovskaya2013.spectrum`.
    incidence_angle:
        Radar incidence angle, degrees by default.
    polarization:
        `"VV"` or `"HH"`.
    look_azimuth:
        Radar look azimuth relative to the wind direction [rad].  The
        default `0` samples the downwind Bragg waves.
    component:
        Spectrum component to use: `"B"`, `"Bw"`, or `"Bpc"`.
    include_ring_waves:
        Add Contreras and Plant's isotropic rain-generated ring-wave
        spectrum to the Bragg height spectrum.
    rain_rate_mm_per_h:
        Rain rate used for the additive ring-wave spectrum.
    include_breaking_waves:
        Add an empirical non-Bragg breaking-wave/whitecap NRCS term.
    u10_breaking:
        10 m wind speed [m/s] used by the whitecap fraction.  Required when
        `include_breaking_waves=True`.
    include_long_wave_tilt:
        Average the Bragg contribution over a Gaussian long-wave slope PDF.
    u10_tilt:
        10 m wind speed [m/s] used to generate Donelan long waves when
        `spectrum_out` has no `S_long`.
    inverse_wave_age_tilt:
        Inverse wave age `U10/cp` used for the Donelan long-wave MSS.
        The default is 1.0.
    tilt_mss:
        Optional incidence-plane mean square slope.  If omitted it is computed
        from `S_long` or from a Donelan long-wave spectrum.
    tilt_k_max:
        Maximum wavenumber [rad/m] included in the long-wave slope variance.
        The default is 10 rad/m.
    tilt_integration:
        Gaussian slope averaging method.  `"grid"` uses a smooth equally
        spaced slope grid; `"hermite"` preserves the previous Gauss-Hermite
        quadrature.
    tilt_grid_std:
        Half-width of the grid integration range in slope standard deviations
        when `tilt_integration="grid"`.
    bragg_directions:
        Directional Bragg-wave combination. `"two_sided_mean"` (default)
        uses 0.5 * [B(k_B, phi) + B(k_B, phi + pi)]. `"one_sided"` uses
        only B(k_B, phi), while `"two_sided_sum"` adds both directions.

    Returns
    -------
    dict with linear `sigma0`, `sigma0_db`, `k_bragg`, `height_spectrum`,
    and `bragg_saturation`.
    """

    theta = np.deg2rad(incidence_angle) if degrees else np.asarray(incidence_angle)
    k_bragg = bragg_wavenumber(theta, radar, degrees=False)
    sigma0_untilted, b_bragg, height_spectrum = _bragg_sigma0_for_theta(
        spectrum_out,
        theta,
        polarization=polarization,
        look_azimuth=look_azimuth,
        component=component,
        radar=radar,
        include_ring_waves=include_ring_waves,
        rain_rate_mm_per_h=rain_rate_mm_per_h,
        model_params=model_params,
        ring_params=ring_params,
        fill_value=fill_value,
        bragg_directions=bragg_directions,
    )
    if include_long_wave_tilt:
        if tilt_mss is None:
            tilt_mss = long_wave_slope_variance(
                spectrum_out,
                look_azimuth=look_azimuth,
                u10=u10_tilt,
                inverse_wave_age=inverse_wave_age_tilt,
                kp_max=kp_max_tilt,
                max_tilt_wavenumber=tilt_k_max,
                model_params=model_params,
            )
        sigma0_bragg = _gaussian_tilt_average(
            spectrum_out,
            theta,
            tilt_mss,
            polarization=polarization,
            look_azimuth=look_azimuth,
            component=component,
            radar=radar,
            include_ring_waves=include_ring_waves,
            rain_rate_mm_per_h=rain_rate_mm_per_h,
            model_params=model_params,
            ring_params=ring_params,
            fill_value=0.0,
            bragg_directions=bragg_directions,
            method=tilt_integration,
            num_points=tilt_num_points,
            grid_std=tilt_grid_std,
        )
    else:
        tilt_mss = 0.0
        sigma0_bragg = sigma0_untilted

    if include_breaking_waves:
        if u10_breaking is None:
            raise ValueError("u10_breaking is required when include_breaking_waves=True")
        breaking = breaking_wave_nrcs(
            theta,
            u10=u10_breaking,
            polarization=polarization,
            look_azimuth=look_azimuth,
            params=breaking_params,
            degrees=False,
        )
        sigma0_breaking = breaking["sigma0"]
        whitecap = breaking["whitecap_fraction"]
    else:
        sigma0_breaking = np.zeros_like(sigma0_bragg)
        whitecap = np.zeros_like(sigma0_bragg)
    sigma0 = sigma0_bragg + sigma0_breaking

    with np.errstate(divide="ignore"):
        sigma0_db = np.where(sigma0 > 0.0, 10.0 * np.log10(sigma0), -np.inf)
        sigma0_bragg_db = np.where(
            sigma0_bragg > 0.0,
            10.0 * np.log10(sigma0_bragg),
            -np.inf,
        )
        sigma0_breaking_db = np.where(
            sigma0_breaking > 0.0,
            10.0 * np.log10(sigma0_breaking),
            -np.inf,
        )

    return {
        "sigma0": sigma0,
        "sigma0_db": sigma0_db,
        "sigma0_bragg": sigma0_bragg,
        "sigma0_bragg_db": sigma0_bragg_db,
        "sigma0_breaking": sigma0_breaking,
        "sigma0_breaking_db": sigma0_breaking_db,
        "whitecap_fraction": whitecap,
        "sigma0_untilted": sigma0_untilted,
        "tilt_mss": np.full_like(sigma0, float(tilt_mss), dtype=float),
        "k_bragg": k_bragg,
        "bragg_saturation": b_bragg,
        "height_spectrum": height_spectrum,
        "ring_height_spectrum": np.where(
            k_bragg > 0.0,
            ring_wave_height_spectrum(
                np.where(k_bragg > 0.0, k_bragg, spectrum_out["k"][0]),
                rain_rate_mm_per_h,
                model_params=model_params,
                ring_params=ring_params,
            ),
            0.0,
        )
        if include_ring_waves
        else np.zeros_like(k_bragg),
        "bragg_directions": bragg_directions,
    }


def nrcs_polarizations(
    spectrum_out: dict[str, np.ndarray],
    incidence_angle: np.ndarray | float,
    *,
    look_azimuth: float = 0.0,
    component: str = "B",
    radar: RadarParams = RadarParams(),
    include_ring_waves: bool = False,
    rain_rate_mm_per_h: float = 0.0,
    model_params: ModelParams = ModelParams(),
    ring_params: RingWaveParams = RingWaveParams(),
    include_breaking_waves: bool = False,
    u10_breaking: float | None = None,
    breaking_params: BreakingWaveParams = BreakingWaveParams(),
    include_long_wave_tilt: bool = False,
    u10_tilt: float | None = None,
    inverse_wave_age_tilt: float = DEFAULT_INVERSE_WAVE_AGE,
    kp_max_tilt: float | None = None,
    tilt_mss: float | None = None,
    tilt_k_max: float | None = 10.0,
    tilt_num_points: int = 101,
    tilt_integration: str = "grid",
    tilt_grid_std: float = 5.0,
    bragg_directions: str = "two_sided_mean",
    degrees: bool = True,
    fill_value: float = np.nan,
) -> dict[str, dict[str, np.ndarray]]:
    """Convenience wrapper returning VV and HH NRCS."""

    return {
        pol: nrcs_from_spectrum(
            spectrum_out,
            incidence_angle,
            polarization=pol,
            look_azimuth=look_azimuth,
            component=component,
            radar=radar,
            include_ring_waves=include_ring_waves,
            rain_rate_mm_per_h=rain_rate_mm_per_h,
            model_params=model_params,
            ring_params=ring_params,
            include_breaking_waves=include_breaking_waves,
            u10_breaking=u10_breaking,
            breaking_params=breaking_params,
            include_long_wave_tilt=include_long_wave_tilt,
            u10_tilt=u10_tilt,
            inverse_wave_age_tilt=inverse_wave_age_tilt,
            kp_max_tilt=kp_max_tilt,
            tilt_mss=tilt_mss,
            tilt_k_max=tilt_k_max,
            tilt_num_points=tilt_num_points,
            tilt_integration=tilt_integration,
            tilt_grid_std=tilt_grid_std,
            bragg_directions=bragg_directions,
            degrees=degrees,
            fill_value=fill_value,
        )
        for pol in ("VV", "HH")
    }
