#!/usr/bin/env python3
"""Recompute regional NRCS from full-resolution NetCDF winds, then interpolate."""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
PYTHON_DIR = SCRIPT_DIR.parent	# python
REPO_ROOT = PYTHON_DIR.parent	# Ocean-Rain-by-LSAR

from plot_nrcs_from_wind_netcdf import (  # noqa: E402
    as_time0_2d,
    db_from_sigma0,
    interp_periodic,
    nearest_indices,
    open_single_var,
    pol_factor,
    read_landsea_mask,
    tilt_weights,
    wrap_180,
)


DEFAULT_MODEL_DIR = PYTHON_DIR / "src"
DEFAULT_VIS_DIR = REPO_ROOT / "outputs" / "vis"

def target_grid(nw_lat: float, nw_lon: float, nlat: int, nlon: int, dlat: float, dlon: float):
    lat = nw_lat - np.arange(nlat, dtype=np.float64) * abs(dlat)
    lon = nw_lon + np.arange(nlon, dtype=np.float64) * abs(dlon)
    return lat, lon


def range_incidence_grid(
    lat,
    lon,
    *,
    near_incidence_deg: float,
    far_incidence_deg: float,
    range_azimuth_deg: float,
    reference_lat,
    reference_lon,
):
    """Return incidence angles varying along a geographic range direction.

    The reference grid fixes the near/far limits. This lets the slightly larger
    source-wind subset use exactly the same incidence gradient as the SAR grid.
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    reference_lat = np.asarray(reference_lat, dtype=float)
    reference_lon = np.asarray(reference_lon, dtype=float)
    lat0 = 0.5 * (float(reference_lat[0]) + float(reference_lat[-1]))
    lon0 = 0.5 * (float(reference_lon[0]) + float(reference_lon[-1]))
    azimuth = np.deg2rad(range_azimuth_deg)

    def projected_axes(grid_lat, grid_lon):
        east = (grid_lon - lon0) * np.cos(np.deg2rad(lat0))
        north = grid_lat - lat0
        return north * np.cos(azimuth), east * np.sin(azimuth)

    ref_north, ref_east = projected_axes(reference_lat, reference_lon)
    s_min = float(np.min(ref_north) + np.min(ref_east))
    s_max = float(np.max(ref_north) + np.max(ref_east))
    if not s_max > s_min:
        raise ValueError("Cannot construct an incidence gradient on a zero-size range axis.")

    north, east = projected_axes(lat, lon)
    fraction = (north[:, None] + east[None, :] - s_min) / (s_max - s_min)
    fraction = np.clip(fraction, 0.0, 1.0)
    return (
        near_incidence_deg
        + (far_incidence_deg - near_incidence_deg) * fraction
    ).astype(np.float32)


def interpolate_incidence_stack(stack, incidence_bins_deg, incidence_deg):
    """Linearly interpolate a [incidence, lat, lon] stack at each grid point."""
    stack = np.asarray(stack)
    incidence_bins_deg = np.asarray(incidence_bins_deg, dtype=float)
    if incidence_bins_deg.size == 1:
        return np.asarray(stack[0])
    upper = np.searchsorted(incidence_bins_deg, incidence_deg, side="right")
    upper = np.clip(upper, 1, incidence_bins_deg.size - 1)
    lower = upper - 1
    lo_angle = incidence_bins_deg[lower]
    hi_angle = incidence_bins_deg[upper]
    weight = (incidence_deg - lo_angle) / (hi_angle - lo_angle)
    lower_value = np.take_along_axis(stack, lower[None, ...], axis=0)[0]
    upper_value = np.take_along_axis(stack, upper[None, ...], axis=0)[0]
    return lower_value + weight * (upper_value - lower_value)


def source_slices(lat, lon, target_lat, target_lon, margin=2):
    lat_min, lat_max = float(target_lat.min()), float(target_lat.max())
    lon_min, lon_max = float(target_lon.min()), float(target_lon.max())
    ilat = np.where((lat >= lat_min) & (lat <= lat_max))[0]
    ilon = np.where((lon >= lon_min) & (lon <= lon_max))[0]
    if ilat.size == 0 and lat_min <= float(lat.max()) and lat_max >= float(lat.min()):
        ilat = np.array([int(np.argmin(np.abs(lat - 0.5 * (lat_min + lat_max))))])
    if ilon.size == 0 and lon_min <= float(lon.max()) and lon_max >= float(lon.min()):
        ilon = np.array([int(np.argmin(np.abs(lon - 0.5 * (lon_min + lon_max))))])
    if ilat.size == 0 or ilon.size == 0:
        raise ValueError("Target grid does not overlap the source NetCDF grid.")
    i0 = max(int(ilat.min()) - margin, 0)
    i1 = min(int(ilat.max()) + margin + 1, lat.size)
    j0 = max(int(ilon.min()) - margin, 0)
    j1 = min(int(ilon.max()) + margin + 1, lon.size)
    return slice(i0, i1), slice(j0, j1)


def interpolate_chunked(src_lat, src_lon, field, target_lat, target_lon, *, method="linear", rows_per_chunk=256):
    interp = RegularGridInterpolator(
        (src_lat, src_lon),
        field,
        method=method,
        bounds_error=False,
        fill_value=np.nan,
    )
    out = np.empty((target_lat.size, target_lon.size), dtype=np.float32)
    lon2_base = np.broadcast_to(target_lon[None, :], (rows_per_chunk, target_lon.size))
    for i0 in range(0, target_lat.size, rows_per_chunk):
        i1 = min(i0 + rows_per_chunk, target_lat.size)
        lat_chunk = target_lat[i0:i1]
        lon2 = lon2_base[: lat_chunk.size]
        lat2 = np.broadcast_to(lat_chunk[:, None], lon2.shape)
        points = np.column_stack([lat2.ravel(), lon2.ravel()])
        out[i0:i1] = interp(points).reshape(lat_chunk.size, target_lon.size).astype(np.float32)
    return out


def downsample_for_plot(lat, lon, arrays, max_pixels=1600):
    step = max(1, int(np.ceil(max(lat.size, lon.size) / max_pixels)))
    return lat[::step], lon[::step], [a[::step, ::step] for a in arrays], step


def percentile_limits(data):
    values = data[np.isfinite(data)]
    if values.size == 0:
        return None, None
    return tuple(np.nanpercentile(values, [2, 98]))


def add_wind_vectors(ax, source_lon, source_lat, source_speed, relative_azimuth_deg, radar_azimuth_deg):
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    lon_keep = (source_lon >= min(xlim)) & (source_lon <= max(xlim))
    lat_keep = (source_lat >= min(ylim)) & (source_lat <= max(ylim))
    if not np.any(lon_keep) or not np.any(lat_keep):
        return
    source_lon = source_lon[lon_keep]
    source_lat = source_lat[lat_keep]
    source_speed = source_speed[np.ix_(lat_keep, lon_keep)]
    relative_azimuth_deg = relative_azimuth_deg[np.ix_(lat_keep, lon_keep)]
    downwind_deg = radar_azimuth_deg - relative_azimuth_deg
    u = source_speed * np.sin(np.deg2rad(downwind_deg))
    v = source_speed * np.cos(np.deg2rad(downwind_deg))
    max_speed = np.nanmax(source_speed)
    if not np.isfinite(max_speed) or max_speed <= 0.0:
        return
    lon_spacing = np.nanmedian(np.diff(source_lon)) if source_lon.size > 1 else 0.05
    lat_spacing = np.nanmedian(np.diff(source_lat)) if source_lat.size > 1 else 0.05
    arrow_len = 0.75 * min(abs(lon_spacing), abs(lat_spacing))
    lon2, lat2 = np.meshgrid(source_lon, source_lat)
    ax.quiver(
        lon2,
        lat2,
        u / max_speed * arrow_len,
        v / max_speed * arrow_len,
        angles="xy",
        scale_units="xy",
        scale=1.0,
        width=0.0022,
        headwidth=3.5,
        headlength=4.5,
        headaxislength=4.0,
        color="black",
        alpha=0.78,
        zorder=5,
    )
    ref_speed = min(10.0, float(max_speed))
    q = ax.quiver(
        [source_lon[0]],
        [source_lat[0]],
        [ref_speed / max_speed * arrow_len],
        [0.0],
        angles="xy",
        scale_units="xy",
        scale=1.0,
        width=0.0022,
        color="black",
        alpha=0.0,
    )
    ax.quiverkey(q, 0.08, 1.03, ref_speed / max_speed * arrow_len, f"{ref_speed:.1f} m/s", coordinates="axes")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)


def beta_rate_at_bragg(
    *,
    kb: float,
    look: float,
    ustar: float,
    wind_input: str,
    params,
    phase_speed,
    wind_at_height_inverse_k,
    omega,
    cp06_direction_factor,
    cp06_growth_coefficient,
):
    c = float(phase_speed(kb, params))
    if wind_input == "cp06_eq6":
        c_beta_cp06 = float(cp06_growth_coefficient(np.asarray([kb]), ustar, params)[0])
        beta_eff = (
            c_beta_cp06 * ustar**2 / c**2 * float(cp06_direction_factor(look))
            - 4.0 * params.nu_water * kb**2 / float(omega(kb, params))
        )
    else:
        uk = float(wind_at_height_inverse_k(kb, ustar))
        cos_phi = np.cos(look)
        beta_wind = params.c_beta * (1.0 + cos_phi**2) * ustar * (uk * cos_phi - c) / c**2
        beta_eff = beta_wind - 4.0 * params.nu_water * kb**2 / float(omega(kb, params))
    return float(omega(kb, params)) * beta_eff


def build_transient_lookup(
    *,
    u10_bins: np.ndarray,
    azimuth_bins_deg: np.ndarray,
    incidence_deg: float,
    wavelength_m: float,
    model_dir: Path,
    wind_input: str,
    tau_eff: float,
    tilt_num_points: int,
    tilt_k_max: float,
    inverse_wave_age_tilt: float,
    long_wave_direction_offset_deg: float,
):
    sys.path.insert(0, str(model_dir))
    from yurovskaya2013 import (
        ModelParams,
        cp06_direction_factor,
        cp06_growth_coefficient,
        donelan_long_wave_spectrum,
        friction_velocity_from_u10,
        omega,
        phase_speed,
        spectrum,
        wind_at_height_inverse_k,
    )

    theta0 = np.deg2rad(incidence_deg)
    kem = 2.0 * np.pi / wavelength_m
    bragg_constant = 16.0 * np.pi
    params = ModelParams()
    phi = np.linspace(0.0, 2.0 * np.pi, 361)
    k = np.geomspace(2.0, 3000.0, 800)
    logk = np.log(k)
    tilt_k = np.geomspace(1.0e-3, tilt_k_max, 600)
    az_rad = np.deg2rad(azimuth_bins_deg)

    vv = np.full((u10_bins.size, azimuth_bins_deg.size), np.nan)
    hh = np.full_like(vv, np.nan)
    vv_transient = np.full_like(vv, np.nan)
    hh_transient = np.full_like(vv, np.nan)
    vv_beta_eff = np.full_like(vv, np.nan)
    hh_beta_eff = np.full_like(vv, np.nan)
    mss_lookup = np.zeros_like(vv)

    for iu, u10 in enumerate(u10_bins):
        if u10 < 0.05:
            continue
        ustar = friction_velocity_from_u10(float(u10))
        spec = spectrum(k, phi=phi, u10=float(u10), rain_rate_mm_per_h=0.0, wind_input=wind_input)
        interp_b = interp_periodic(logk, phi, spec["B"])
        long_out = donelan_long_wave_spectrum(
            tilt_k,
            phi,
            u10=float(u10),
            inverse_wave_age=inverse_wave_age_tilt,
            wind_direction=np.deg2rad(long_wave_direction_offset_deg),
            params=params,
        )
        s_long = long_out["S_long"]
        for ia, look in enumerate(az_rad):
            angle = np.angle(np.exp(1j * (phi - look)))
            integrand = tilt_k[:, None] ** 2 * s_long * np.cos(angle)[None, :] ** 2
            by_k = np.trapz(integrand, phi, axis=1)
            mss = float(np.trapz(by_k, tilt_k))
            mss_lookup[iu, ia] = mss
            slopes, weights = tilt_weights(mss, tilt_num_points)
            sigma = {"VV": 0.0, "HH": 0.0}
            sigma_transient = {"VV": 0.0, "HH": 0.0}
            for slope, weight in zip(slopes, weights):
                theta = theta0 - slope
                if theta <= 0.0 or theta >= 0.5 * np.pi:
                    continue
                kb = 2.0 * kem * np.sin(theta)
                b_forward = max(float(interp_b([[np.log(kb), np.mod(look, 2.0 * np.pi)]])[0]), 0.0)
                b_reverse = max(float(interp_b([[np.log(kb), np.mod(look + np.pi, 2.0 * np.pi)]])[0]), 0.0)
                beta_forward = beta_rate_at_bragg(
                    kb=kb,
                    look=float(look),
                    ustar=ustar,
                    wind_input=wind_input,
                    params=params,
                    phase_speed=phase_speed,
                    wind_at_height_inverse_k=wind_at_height_inverse_k,
                    omega=omega,
                    cp06_direction_factor=cp06_direction_factor,
                    cp06_growth_coefficient=cp06_growth_coefficient,
                )
                beta_reverse = beta_rate_at_bragg(
                    kb=kb,
                    look=float(look + np.pi),
                    ustar=ustar,
                    wind_input=wind_input,
                    params=params,
                    phase_speed=phase_speed,
                    wind_at_height_inverse_k=wind_at_height_inverse_k,
                    omega=omega,
                    cp06_direction_factor=cp06_direction_factor,
                    cp06_growth_coefficient=cp06_growth_coefficient,
                )
                height_forward = b_forward / kb**4
                height_reverse = b_reverse / kb**4
                for pol in ("VV", "HH"):
                    gpol = pol_factor(theta, pol)
                    common = (
                        weight
                        * bragg_constant
                        * kem**4
                        * np.cos(theta) ** 4
                        * abs(gpol) ** 2
                    )
                    sigma_forward = common * height_forward
                    sigma_reverse = common * height_reverse
                    sigma[pol] += 0.5 * (sigma_forward + sigma_reverse)
                    sigma_transient[pol] += 0.5 * (
                        sigma_forward * np.exp(beta_forward * tau_eff)
                        + sigma_reverse * np.exp(beta_reverse * tau_eff)
                    )
            vv[iu, ia] = sigma["VV"]
            hh[iu, ia] = sigma["HH"]
            vv_transient[iu, ia] = sigma_transient["VV"]
            hh_transient[iu, ia] = sigma_transient["HH"]
            if tau_eff > 0.0 and sigma["VV"] > 0.0 and sigma_transient["VV"] > 0.0:
                vv_beta_eff[iu, ia] = np.log(sigma_transient["VV"] / sigma["VV"]) / tau_eff
            if tau_eff > 0.0 and sigma["HH"] > 0.0 and sigma_transient["HH"] > 0.0:
                hh_beta_eff[iu, ia] = np.log(sigma_transient["HH"] / sigma["HH"]) / tau_eff
            if tau_eff <= 0.0:
                beta_mean = 0.5 * (
                    beta_rate_at_bragg(
                        kb=2.0 * kem * np.sin(theta0),
                        look=float(look),
                        ustar=ustar,
                        wind_input=wind_input,
                        params=params,
                        phase_speed=phase_speed,
                        wind_at_height_inverse_k=wind_at_height_inverse_k,
                        omega=omega,
                        cp06_direction_factor=cp06_direction_factor,
                        cp06_growth_coefficient=cp06_growth_coefficient,
                    )
                    + beta_rate_at_bragg(
                        kb=2.0 * kem * np.sin(theta0),
                        look=float(look + np.pi),
                        ustar=ustar,
                        wind_input=wind_input,
                        params=params,
                        phase_speed=phase_speed,
                        wind_at_height_inverse_k=wind_at_height_inverse_k,
                        omega=omega,
                        cp06_direction_factor=cp06_direction_factor,
                        cp06_growth_coefficient=cp06_growth_coefficient,
                    )
                )
                vv_beta_eff[iu, ia] = beta_mean
                hh_beta_eff[iu, ia] = beta_mean
    return vv, hh, vv_transient, hh_transient, vv_beta_eff, hh_beta_eff, mss_lookup


def make_plot(
    path,
    lon,
    lat,
    speed,
    vv_sigma0,
    hh_sigma0,
    title,
    source_lon=None,
    source_lat=None,
    source_speed=None,
    relative_azimuth_deg=None,
    radar_azimuth_deg=None,
):
    plot_lat, plot_lon, (speed_p, vv_p, hh_p), step = downsample_for_plot(
        lat, lon, [speed, vv_sigma0, hh_sigma0]
    )
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.0), constrained_layout=True)
    panels = [
        (speed_p, "U10 [m/s]", "viridis", (None, None)),
        (vv_p, "VV sigma0 [linear]", "magma", percentile_limits(vv_p)),
        (hh_p, "HH sigma0 [linear]", "magma", percentile_limits(hh_p)),
    ]
    for ax, (data, label, cmap, limits) in zip(axes, panels):
        mesh = ax.pcolormesh(
            plot_lon,
            plot_lat,
            data,
            shading="auto",
            cmap=cmap,
            vmin=limits[0],
            vmax=limits[1],
        )
        ax.set_title(label)
        ax.set_xlabel("longitude [degE]")
        ax.set_ylabel("latitude [degN]")
        ax.set_aspect("equal", adjustable="box")
        fig.colorbar(mesh, ax=ax, shrink=0.82)
    if source_lon is not None:
        add_wind_vectors(
            axes[0],
            source_lon,
            source_lat,
            source_speed,
            relative_azimuth_deg,
            float(radar_azimuth_deg),
        )
    fig.suptitle(f"{title} (plot decimation {step}x)")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def make_html(path: Path, png_path: Path, title: str):
    encoded = base64.b64encode(png_path.read_bytes()).decode("ascii")
    html = f"""<div id="nrcs-recomputed-hires-map" style="width:100%;">
  <figure style="margin:0;">
    <img alt="{title}" src="data:image/png;base64,{encoded}" style="display:block;width:100%;height:auto;border:1px solid var(--border);border-radius:8px;" />
  </figure>
</div>
"""
    path.write_text(html)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--u", type=Path, default=Path("21090715_u10.nc"))
    parser.add_argument("--v", type=Path, default=Path("21090715_v10.nc"))
    parser.add_argument("--landsea", type=Path, default=Path("LANDSEA.MSM_5K"))
    parser.add_argument(
        "--mask-land",
        action="store_true",
        help="Mask land pixels to NaN. By default land and sea are both kept.",
    )
    parser.add_argument("--nw-lat", type=float, required=True)
    parser.add_argument("--nw-lon", type=float, required=True)
    parser.add_argument("--nlat", type=int, required=True)
    parser.add_argument("--nlon", type=int, required=True)
    parser.add_argument("--dlat", type=float, required=True)
    parser.add_argument("--dlon", type=float, required=True)
    parser.add_argument("--out-prefix", type=Path, required=True)
    parser.add_argument(
        "--incidence",
        type=float,
        default=36.5,
        help="Constant incidence angle [deg], used when --incidence-mode=constant.",
    )
    parser.add_argument(
        "--incidence-mode",
        choices=("constant", "range-azimuth"),
        default="constant",
        help="Use one incidence angle or vary it from near to far along the range azimuth.",
    )
    parser.add_argument(
        "--near-incidence",
        type=float,
        help="Near-range incidence angle [deg] for --incidence-mode=range-azimuth.",
    )
    parser.add_argument(
        "--far-incidence",
        type=float,
        help="Far-range incidence angle [deg] for --incidence-mode=range-azimuth.",
    )
    parser.add_argument(
        "--range-azimuth",
        type=float,
        help="Near-to-far direction clockwise from north [deg]. Defaults to --radar-azimuth.",
    )
    parser.add_argument(
        "--incidence-samples",
        type=int,
        default=3,
        help="Number of incidence-angle LUT planes in range-azimuth mode (default: 3).",
    )
    parser.add_argument(
        "--wavelength",
        type=float,
        default=0.23,
        help="Radar wavelength [m] (default: 0.23).",
    )
    parser.add_argument("--radar-azimuth", type=float, default=77.5)
    parser.add_argument("--u10-step", type=float, default=0.25)
    parser.add_argument("--azimuth-step", type=float, default=5.0)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--vis-dir", type=Path, default=DEFAULT_VIS_DIR)
    parser.add_argument("--rows-per-chunk", type=int, default=256)
    parser.add_argument(
        "--inverse-wave-age-tilt",
        type=float,
        default=1.5,
        help="Inverse wave age used for the long-wave tilt spectrum. Default matches the previous fixed value.",
    )
    parser.add_argument(
        "--long-wave-direction-offset-deg",
        type=float,
        default=0.0,
        help="Long-wave peak propagation direction clockwise from downwind [deg]; affects tilt only (default: 0).",
    )
    parser.add_argument(
        "--tau-eff",
        type=float,
        default=0.0,
        help="Effective transient time [s]. If >0, save and plot sigma0*exp(beta_eff*tau).",
    )
    parser.add_argument(
        "--wind-input",
        choices=("yurovskaya_a2", "cp06_eq6"),
        default="cp06_eq6",
        help="Wind input beta expression used in the short-wave spectrum.",
    )
    args = parser.parse_args()
    if not np.isfinite(args.long_wave_direction_offset_deg):
        parser.error("--long-wave-direction-offset-deg must be finite")
    if args.incidence_mode == "range-azimuth":
        if args.near_incidence is None or args.far_incidence is None:
            parser.error(
                "--near-incidence and --far-incidence are required when "
                "--incidence-mode=range-azimuth"
            )
        if not 0.0 < args.near_incidence < args.far_incidence < 90.0:
            parser.error("Require 0 < --near-incidence < --far-incidence < 90")
        if args.incidence_samples < 2:
            parser.error("--incidence-samples must be at least 2 in range-azimuth mode")
    elif not 0.0 < args.incidence < 90.0:
        parser.error("--incidence must be between 0 and 90 degrees")

    range_azimuth_deg = (
        args.radar_azimuth if args.range_azimuth is None else args.range_azimuth
    )

    target_lat, target_lon = target_grid(
        args.nw_lat, args.nw_lon, args.nlat, args.nlon, args.dlat, args.dlon
    )

    uds, uname = open_single_var(args.u, "u")
    vds, vname = open_single_var(args.v, "v")
    u_da = as_time0_2d(uds[uname])
    v_da = as_time0_2d(vds[vname])
    u_da, v_da = xr.align(u_da, v_da, join="exact")
    full_lat = u_da["latitude"].values
    full_lon = u_da["longitude"].values
    lat_slice, lon_slice = source_slices(full_lat, full_lon, target_lat, target_lon, margin=2)

    src_lat = full_lat[lat_slice]
    src_lon = full_lon[lon_slice]
    u = u_da.values[lat_slice, lon_slice].astype(float)
    v = v_da.values[lat_slice, lon_slice].astype(float)
    speed = np.hypot(u, v)
    downwind_deg = (np.rad2deg(np.arctan2(u, v)) + 360.0) % 360.0
    rel_az_deg = wrap_180(args.radar_azimuth - downwind_deg)

    if args.incidence_mode == "range-azimuth":
        source_incidence_deg = range_incidence_grid(
            src_lat,
            src_lon,
            near_incidence_deg=args.near_incidence,
            far_incidence_deg=args.far_incidence,
            range_azimuth_deg=range_azimuth_deg,
            reference_lat=target_lat,
            reference_lon=target_lon,
        )
        incidence_hi = range_incidence_grid(
            target_lat,
            target_lon,
            near_incidence_deg=args.near_incidence,
            far_incidence_deg=args.far_incidence,
            range_azimuth_deg=range_azimuth_deg,
            reference_lat=target_lat,
            reference_lon=target_lon,
        )
        incidence_bins = np.linspace(
            args.near_incidence, args.far_incidence, args.incidence_samples
        )
    else:
        source_incidence_deg = np.full(speed.shape, args.incidence, dtype=np.float32)
        incidence_hi = np.full(
            (target_lat.size, target_lon.size), args.incidence, dtype=np.float32
        )
        incidence_bins = np.asarray([args.incidence], dtype=float)

    if args.mask_land:
        land_full = read_landsea_mask(args.landsea, u_da.shape, stride=1)
        valid_source_mask = ~land_full[lat_slice, lon_slice]
    else:
        valid_source_mask = np.ones_like(speed, dtype=bool)

    u10_bins = np.arange(
        0.0,
        np.ceil(np.nanmax(speed) / args.u10_step) * args.u10_step + args.u10_step,
        args.u10_step,
    )
    az_bins = np.arange(-180.0, 180.0 + args.azimuth_step, args.azimuth_step)
    iu = nearest_indices(speed, u10_bins)
    ia = nearest_indices(rel_az_deg, az_bins)
    lookup_planes = []
    source_planes = [[] for _ in range(7)]
    for incidence_bin in incidence_bins:
        plane = build_transient_lookup(
            u10_bins=u10_bins,
            azimuth_bins_deg=az_bins,
            incidence_deg=float(incidence_bin),
            wavelength_m=args.wavelength,
            model_dir=args.model_dir,
            wind_input=args.wind_input,
            tau_eff=float(args.tau_eff),
            tilt_num_points=101,
            tilt_k_max=10.0,
            inverse_wave_age_tilt=args.inverse_wave_age_tilt,
            long_wave_direction_offset_deg=args.long_wave_direction_offset_deg,
        )
        lookup_planes.append(plane)
        for field_index, lookup in enumerate(plane):
            source_planes[field_index].append(lookup[iu, ia])

    source_fields = [
        interpolate_incidence_stack(np.stack(planes), incidence_bins, source_incidence_deg)
        for planes in source_planes
    ]
    (
        vv,
        hh,
        vv_transient,
        hh_transient,
        vv_beta_eff,
        hh_beta_eff,
        _source_mss,
    ) = source_fields
    center_plane_index = int(np.argmin(np.abs(incidence_bins - np.mean(incidence_bins))))
    (
        vv_lookup,
        hh_lookup,
        vv_transient_lookup,
        hh_transient_lookup,
        vv_beta_eff_lookup,
        hh_beta_eff_lookup,
        mss_lookup,
    ) = lookup_planes[center_plane_index]
    with np.errstate(divide="ignore", invalid="ignore"):
        vv_transient_factor = np.where(vv > 0.0, vv_transient / vv, np.nan)
        hh_transient_factor = np.where(hh > 0.0, hh_transient / hh, np.nan)

    speed_hi = interpolate_chunked(
        src_lat, src_lon, speed, target_lat, target_lon, rows_per_chunk=args.rows_per_chunk
    )
    vv_hi = interpolate_chunked(
        src_lat, src_lon, vv, target_lat, target_lon, rows_per_chunk=args.rows_per_chunk
    )
    hh_hi = interpolate_chunked(
        src_lat, src_lon, hh, target_lat, target_lon, rows_per_chunk=args.rows_per_chunk
    )
    vv_beta_eff_hi = interpolate_chunked(
        src_lat,
        src_lon,
        vv_beta_eff,
        target_lat,
        target_lon,
        rows_per_chunk=args.rows_per_chunk,
    )
    hh_beta_eff_hi = interpolate_chunked(
        src_lat,
        src_lon,
        hh_beta_eff,
        target_lat,
        target_lon,
        rows_per_chunk=args.rows_per_chunk,
    )
    vv_transient_factor_hi = interpolate_chunked(
        src_lat,
        src_lon,
        vv_transient_factor,
        target_lat,
        target_lon,
        rows_per_chunk=args.rows_per_chunk,
    )
    hh_transient_factor_hi = interpolate_chunked(
        src_lat,
        src_lon,
        hh_transient_factor,
        target_lat,
        target_lon,
        rows_per_chunk=args.rows_per_chunk,
    )
    vv_transient_hi = interpolate_chunked(
        src_lat,
        src_lon,
        vv_transient,
        target_lat,
        target_lon,
        rows_per_chunk=args.rows_per_chunk,
    )
    hh_transient_hi = interpolate_chunked(
        src_lat,
        src_lon,
        hh_transient,
        target_lat,
        target_lon,
        rows_per_chunk=args.rows_per_chunk,
    )
    valid_hi = interpolate_chunked(
        src_lat,
        src_lon,
        valid_source_mask.astype(float),
        target_lat,
        target_lon,
        method="nearest",
        rows_per_chunk=args.rows_per_chunk,
    ) > 0.5

    speed_hi = np.where(valid_hi, speed_hi, np.nan).astype(np.float32)
    vv_hi = np.where(valid_hi, vv_hi, np.nan).astype(np.float32)
    hh_hi = np.where(valid_hi, hh_hi, np.nan).astype(np.float32)
    vv_beta_eff_hi = np.where(valid_hi, vv_beta_eff_hi, np.nan).astype(np.float32)
    hh_beta_eff_hi = np.where(valid_hi, hh_beta_eff_hi, np.nan).astype(np.float32)
    vv_transient_factor_hi = np.where(valid_hi, vv_transient_factor_hi, np.nan).astype(np.float32)
    hh_transient_factor_hi = np.where(valid_hi, hh_transient_factor_hi, np.nan).astype(np.float32)
    vv_transient_hi = np.where(valid_hi, vv_transient_hi, np.nan).astype(np.float32)
    hh_transient_hi = np.where(valid_hi, hh_transient_hi, np.nan).astype(np.float32)
    vv_db_hi = db_from_sigma0(vv_hi).astype(np.float32)
    hh_db_hi = db_from_sigma0(hh_hi).astype(np.float32)
    vv_transient_db_hi = db_from_sigma0(vv_transient_hi).astype(np.float32)
    hh_transient_db_hi = db_from_sigma0(hh_transient_hi).astype(np.float32)

    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    args.vis_dir.mkdir(parents=True, exist_ok=True)
    npz_path = args.out_prefix.with_suffix(".npz")
    png_path = args.out_prefix.with_suffix(".png")
    html_path = args.vis_dir / f"{args.out_prefix.name}.html"
    if args.tau_eff > 0.0:
        plot_vv = vv_transient_hi
        plot_hh = hh_transient_hi
        title = f"Recomputed 5 km wind to high-resolution L-band NRCS, exp(beta_eff tau), tau={args.tau_eff:g} s"
    else:
        plot_vv = vv_hi
        plot_hh = hh_hi
        title = "Recomputed 5 km wind to high-resolution L-band NRCS"

    np.savez_compressed(
        npz_path,
        lat=target_lat.astype(np.float64),
        lon=target_lon.astype(np.float64),
        speed=speed_hi,
        vv_sigma0=vv_hi,
        hh_sigma0=hh_hi,
        vv_sigma0_db=vv_db_hi,
        hh_sigma0_db=hh_db_hi,
        beta_eff_1_s=vv_beta_eff_hi,
        vv_beta_eff_1_s=vv_beta_eff_hi,
        hh_beta_eff_1_s=hh_beta_eff_hi,
        transient_factor=vv_transient_factor_hi,
        vv_transient_factor=vv_transient_factor_hi,
        hh_transient_factor=hh_transient_factor_hi,
        vv_sigma0_transient=vv_transient_hi,
        hh_sigma0_transient=hh_transient_hi,
        vv_sigma0_transient_db=vv_transient_db_hi,
        hh_sigma0_transient_db=hh_transient_db_hi,
        valid_mask=valid_hi,
        source_lat=src_lat,
        source_lon=src_lon,
        source_speed=speed.astype(np.float32),
        source_valid_mask=valid_source_mask,
        source_vv_sigma0=vv.astype(np.float32),
        source_hh_sigma0=hh.astype(np.float32),
        source_beta_eff_1_s=vv_beta_eff.astype(np.float32),
        source_vv_beta_eff_1_s=vv_beta_eff.astype(np.float32),
        source_hh_beta_eff_1_s=hh_beta_eff.astype(np.float32),
        source_transient_factor=vv_transient_factor.astype(np.float32),
        source_vv_transient_factor=vv_transient_factor.astype(np.float32),
        source_hh_transient_factor=hh_transient_factor.astype(np.float32),
        source_vv_sigma0_transient=vv_transient.astype(np.float32),
        source_hh_sigma0_transient=hh_transient.astype(np.float32),
        incidence_deg_map=incidence_hi,
        source_incidence_deg=source_incidence_deg,
        relative_azimuth_deg=rel_az_deg.astype(np.float32),
        u10_bins=u10_bins,
        azimuth_bins_deg=az_bins,
        incidence_bins_deg=incidence_bins,
        vv_lookup=vv_lookup.astype(np.float32),
        hh_lookup=hh_lookup.astype(np.float32),
        beta_eff_lookup=vv_beta_eff_lookup.astype(np.float32),
        vv_beta_eff_lookup=vv_beta_eff_lookup.astype(np.float32),
        hh_beta_eff_lookup=hh_beta_eff_lookup.astype(np.float32),
        vv_transient_lookup=vv_transient_lookup.astype(np.float32),
        hh_transient_lookup=hh_transient_lookup.astype(np.float32),
        tilt_mss_lookup=mss_lookup.astype(np.float32),
        vv_lookup_by_incidence=np.stack([plane[0] for plane in lookup_planes]).astype(np.float32),
        hh_lookup_by_incidence=np.stack([plane[1] for plane in lookup_planes]).astype(np.float32),
        incidence_deg=float(np.mean(incidence_bins)),
        incidence_mode=args.incidence_mode,
        near_incidence_deg=float(incidence_bins[0]),
        far_incidence_deg=float(incidence_bins[-1]),
        range_azimuth_deg=float(range_azimuth_deg),
        radar_azimuth_deg=args.radar_azimuth,
        wavelength_m=args.wavelength,
        wind_input=args.wind_input,
        cp06_c_beta_model="2*rho_air/rho_water/kappa*ln(pi/(k*zc))",
        cp06_zc_model="z0*exp(kappa*c/ustar)",
        cp06_z0_model="0.011*ustar^2/g",
        cp06_direction_factor="exp(-wrapped_phi_rad^2)",
        cp06_viscous_damping="isotropic_no_direction_factor",
        bragg_directions="two_sided_mean",
        transient_directions="two_sided_componentwise",
        tau_eff_s=args.tau_eff,
        inverse_wave_age_tilt=args.inverse_wave_age_tilt,
        long_wave_direction_offset_deg=args.long_wave_direction_offset_deg,
        dlat=args.dlat,
        dlon=args.dlon,
    )
    make_plot(
        png_path,
        target_lon,
        target_lat,
        speed_hi,
        plot_vv,
        plot_hh,
        title,
        src_lon,
        src_lat,
        speed,
        rel_az_deg,
        args.radar_azimuth,
    )
    make_html(html_path, png_path, title)

    summary = {
        "u_var": uname,
        "v_var": vname,
        "target_shape": [args.nlat, args.nlon],
        "source_shape": list(speed.shape),
        "lat_range": [float(target_lat.min()), float(target_lat.max())],
        "lon_range": [float(target_lon.min()), float(target_lon.max())],
        "source_lat_range": [float(src_lat.min()), float(src_lat.max())],
        "source_lon_range": [float(src_lon.min()), float(src_lon.max())],
        "mask_land": bool(args.mask_land),
        "wind_input": args.wind_input,
        "incidence_mode": args.incidence_mode,
        "incidence_range_deg": [float(incidence_bins[0]), float(incidence_bins[-1])],
        "incidence_samples": int(incidence_bins.size),
        "range_azimuth_deg": float(range_azimuth_deg),
        "cp06_c_beta_model": "2*rho_air/rho_water/kappa*ln(pi/(k*zc))",
        "cp06_zc_model": "z0*exp(kappa*c/ustar)",
        "cp06_z0_model": "0.011*ustar^2/g",
        "cp06_direction_factor": "exp(-wrapped_phi_rad^2)",
        "cp06_viscous_damping": "isotropic_no_direction_factor",
        "bragg_directions": "two_sided_mean",
        "transient_directions": "two_sided_componentwise",
        "tau_eff_s": float(args.tau_eff),
        "long_wave_direction_offset_deg": float(args.long_wave_direction_offset_deg),
        "valid_fraction": float(np.nanmean(valid_hi)),
        "vv_db_range": [float(np.nanmin(vv_db_hi)), float(np.nanmax(vv_db_hi))],
        "hh_db_range": [float(np.nanmin(hh_db_hi)), float(np.nanmax(hh_db_hi))],
        "vv_transient_db_range": [
            float(np.nanmin(vv_transient_db_hi)),
            float(np.nanmax(vv_transient_db_hi)),
        ],
        "hh_transient_db_range": [
            float(np.nanmin(hh_transient_db_hi)),
            float(np.nanmax(hh_transient_db_hi)),
        ],
        "vv_beta_eff_1_s_range": [
            float(np.nanmin(vv_beta_eff_hi)),
            float(np.nanmax(vv_beta_eff_hi)),
        ],
        "hh_beta_eff_1_s_range": [
            float(np.nanmin(hh_beta_eff_hi)),
            float(np.nanmax(hh_beta_eff_hi)),
        ],
        "npz": str(npz_path),
        "png": str(png_path),
        "html": str(html_path),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
