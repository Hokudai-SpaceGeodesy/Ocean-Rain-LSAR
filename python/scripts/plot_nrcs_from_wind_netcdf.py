#!/usr/bin/env python3
"""Map rain-free tilted L-band NRCS from 10 m u/v NetCDF wind fields."""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path
SCRIPT_DIR = Path(__file__).resolve().parent  # python/scripts
PYTHON_DIR = SCRIPT_DIR.parent               # python
REPO_ROOT = PYTHON_DIR.parent                # Ocean-Rain-by-LSAR

DEFAULT_MODEL_DIR = PYTHON_DIR / "src"
DEFAULT_VIS_DIR = REPO_ROOT / "outputs" / "vis"

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

def wrap_180(angle_deg: np.ndarray) -> np.ndarray:
    return (angle_deg + 180.0) % 360.0 - 180.0


def normalize_wind_coordinates(ds: xr.Dataset) -> xr.Dataset:
    """Normalize common JMA/CF coordinate aliases used by wind NetCDF files."""
    rename = {}
    available = set(ds.dims) | set(ds.coords) | set(ds.variables)
    for canonical, aliases in {
        "latitude": ("lat",),
        "longitude": ("lon",),
    }.items():
        if canonical in available:
            continue
        alias = next((name for name in aliases if name in available), None)
        if alias is not None:
            rename[alias] = canonical
    return ds.rename(rename) if rename else ds


def open_single_var(path: Path, preferred_prefix: str):
    ds = normalize_wind_coordinates(xr.open_dataset(path))
    names = list(ds.data_vars)
    aliases = {
        "u": ("u10", "UGRD_10maboveground"),
        "v": ("v10", "VGRD_10maboveground"),
    }.get(preferred_prefix.lower(), ())
    by_lower = {name.lower(): name for name in names}
    for alias in aliases:
        if alias.lower() in by_lower:
            return ds, by_lower[alias.lower()]
    if len(names) == 1:
        return ds, names[0]
    for name in names:
        if name.lower().startswith(preferred_prefix.lower()):
            return ds, name
    raise ValueError(
        f"Could not infer {preferred_prefix!r} variable from {path}; "
        f"available data variables: {names}"
    )


def as_time0_2d(da: xr.DataArray) -> xr.DataArray:
    if "time" in da.dims:
        da = da.isel(time=0)
    da = da.squeeze(drop=True)
    required = ("latitude", "longitude")
    missing = [name for name in required if name not in da.dims]
    if missing:
        raise ValueError(
            f"Wind variable {da.name!r} is missing spatial dimensions {missing}; "
            f"found dimensions {da.dims}"
        )
    extra = [name for name in da.dims if name not in required]
    if extra:
        raise ValueError(
            f"Wind variable {da.name!r} has unsupported non-spatial dimensions {extra}"
        )
    return da.transpose("latitude", "longitude")


def interp_periodic(logk: np.ndarray, phi: np.ndarray, values: np.ndarray):
    phi_mod = np.mod(phi, 2.0 * np.pi)
    order = np.argsort(phi_mod)
    phi_sorted = phi_mod[order]
    values_sorted = values[:, order]
    phi_unique, unique_idx = np.unique(phi_sorted, return_index=True)
    values_unique = values_sorted[:, unique_idx]
    phi_ext = np.concatenate([phi_unique, [phi_unique[0] + 2.0 * np.pi]])
    values_ext = np.concatenate([values_unique, values_unique[:, :1]], axis=1)
    return RegularGridInterpolator(
        (logk, phi_ext),
        values_ext,
        bounds_error=False,
        fill_value=0.0,
    )


def pol_factor(theta: np.ndarray, polarization: str, eps: complex = 70.0 - 40.0j):
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)
    root = np.sqrt(eps - sin_theta**2)
    pol = polarization.lower()
    if pol == "hh":
        return (eps - 1.0) / (cos_theta + root) ** 2
    if pol == "vv":
        numerator = (eps - 1.0) * (eps * (1.0 + sin_theta**2) - sin_theta**2)
        return numerator / (eps * cos_theta + root) ** 2
    raise ValueError("polarization must be VV or HH")


def db_from_sigma0(sigma0: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sigma0 > 0.0, 10.0 * np.log10(sigma0), np.nan)


def tilt_weights(mss: float, num_points: int = 101, grid_std: float = 5.0):
    if mss <= 0.0:
        return np.array([0.0]), np.array([1.0])
    count = max(int(num_points), 3)
    if count % 2 == 0:
        count += 1
    slope_std = np.sqrt(mss)
    slopes = np.linspace(-grid_std * slope_std, grid_std * slope_std, count)
    pdf = np.exp(-0.5 * (slopes / slope_std) ** 2)
    trapz_weights = np.ones_like(slopes)
    trapz_weights[0] = 0.5
    trapz_weights[-1] = 0.5
    weights = pdf * trapz_weights * (slopes[1] - slopes[0])
    return slopes, weights / weights.sum()


def build_lookup(
    *,
    u10_bins: np.ndarray,
    azimuth_bins_deg: np.ndarray,
    incidence_deg: float,
    wavelength_m: float,
    model_dir: Path,
    tilt_num_points: int,
    tilt_k_max: float,
    inverse_wave_age_tilt: float,
    wind_input: str = "yurovskaya_a2",
):
    sys.path.insert(0, str(model_dir))
    from yurovskaya2013 import donelan_long_wave_spectrum, spectrum

    theta0 = np.deg2rad(incidence_deg)
    kem = 2.0 * np.pi / wavelength_m
    bragg_constant = 16.0 * np.pi
    params = __import__("yurovskaya2013").ModelParams()

    phi = np.linspace(0.0, 2.0 * np.pi, 361)
    k = np.geomspace(2.0, 3000.0, 800)
    logk = np.log(k)
    tilt_k = np.geomspace(1.0e-3, tilt_k_max, 600)
    az_rad = np.deg2rad(azimuth_bins_deg)

    vv = np.full((u10_bins.size, azimuth_bins_deg.size), np.nan)
    hh = np.full_like(vv, np.nan)
    mss_lookup = np.zeros_like(vv)

    for iu, u10 in enumerate(u10_bins):
        if u10 < 0.05:
            continue
        spec = spectrum(k, phi=phi, u10=float(u10), rain_rate_mm_per_h=0.0, wind_input=wind_input)
        interp_b = interp_periodic(logk, phi, spec["B"])
        long_out = donelan_long_wave_spectrum(
            tilt_k,
            phi,
            u10=float(u10),
            inverse_wave_age=inverse_wave_age_tilt,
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
            for slope, weight in zip(slopes, weights):
                theta = theta0 - slope
                if theta <= 0.0 or theta >= 0.5 * np.pi:
                    continue
                kb = 2.0 * kem * np.sin(theta)
                b_forward = float(interp_b([[np.log(kb), np.mod(look, 2.0 * np.pi)]])[0])
                b_reverse = float(interp_b([[np.log(kb), np.mod(look + np.pi, 2.0 * np.pi)]])[0])
                b = 0.5 * (b_forward + b_reverse)
                height = max(b, 0.0) / kb**4
                for pol in ("VV", "HH"):
                    gpol = pol_factor(theta, pol)
                    sigma[pol] += (
                        weight
                        * bragg_constant
                        * kem**4
                        * np.cos(theta) ** 4
                        * abs(gpol) ** 2
                        * height
                    )
            vv[iu, ia] = sigma["VV"]
            hh[iu, ia] = sigma["HH"]
    return vv, hh, mss_lookup


def nearest_indices(values: np.ndarray, bins: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(bins, values)
    idx = np.clip(idx, 1, bins.size - 1)
    left = bins[idx - 1]
    right = bins[idx]
    return np.where(values - left <= right - values, idx - 1, idx)


def make_plot(path: Path, lon, lat, speed, vv_db, hh_db, title: str):
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.0), constrained_layout=True)
    panels = [
        (speed, "U10 [m/s]", "viridis", None, None),
        (vv_db, "VV NRCS [dB]", "magma", np.nanpercentile(vv_db, 2), np.nanpercentile(vv_db, 98)),
        (hh_db, "HH NRCS [dB]", "magma", np.nanpercentile(hh_db, 2), np.nanpercentile(hh_db, 98)),
    ]
    for ax, (data, label, cmap, vmin, vmax) in zip(axes, panels):
        mesh = ax.pcolormesh(lon, lat, data, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(label)
        ax.set_xlabel("longitude [degE]")
        ax.set_ylabel("latitude [degN]")
        ax.set_aspect("equal", adjustable="box")
        fig.colorbar(mesh, ax=ax, shrink=0.82)
    fig.suptitle(title)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def read_landsea_mask(path: Path, shape: tuple[int, int], stride: int) -> np.ndarray:
    raw = np.fromfile(path, dtype=">f4")
    if raw.size != shape[0] * shape[1]:
        raise ValueError(
            f"LANDSEA mask has {raw.size} values, expected {shape[0] * shape[1]}"
        )
    # LANDSEA.MSM_5K is stored north-to-south, while these NetCDF latitudes
    # are south-to-north.
    land_fraction = raw.reshape(shape)[::-1, :]
    return land_fraction[::stride, ::stride] > 0.5


def make_html(path: Path, png_path: Path, title: str):
    encoded = base64.b64encode(png_path.read_bytes()).decode("ascii")
    html = f"""<div id="nrcs-wind-map" style="width:100%;">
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
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--incidence", type=float, default=31.0)
    parser.add_argument("--radar-azimuth", type=float, default=77.5)
    parser.add_argument("--u10-step", type=float, default=0.25)
    parser.add_argument("--azimuth-step", type=float, default=5.0)
    parser.add_argument("--landsea", type=Path, default=Path("LANDSEA.MSM_5K"))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--outdir", type=Path, default=Path("outputs"))
    parser.add_argument("--vis-dir", type=Path, default=DEFAULT_VIS_DIR)
    parser.add_argument(
        "--wind-input",
        choices=("yurovskaya_a2", "cp06_eq6"),
        default="yurovskaya_a2",
        help="Wind input beta expression used in the short-wave spectrum.",
    )
    args = parser.parse_args()

    uds, uname = open_single_var(args.u, "u")
    vds, vname = open_single_var(args.v, "v")
    u_da = as_time0_2d(uds[uname])
    v_da = as_time0_2d(vds[vname])
    u_da, v_da = xr.align(u_da, v_da, join="exact")

    u = u_da.values[:: args.stride, :: args.stride].astype(float)
    v = v_da.values[:: args.stride, :: args.stride].astype(float)
    lat = u_da["latitude"].values[:: args.stride]
    lon = u_da["longitude"].values[:: args.stride]
    speed = np.hypot(u, v)
    downwind_deg = (np.rad2deg(np.arctan2(u, v)) + 360.0) % 360.0
    rel_az_deg = wrap_180(args.radar_azimuth - downwind_deg)

    u10_max = np.nanmax(speed)
    u10_bins = np.arange(0.0, np.ceil(u10_max / args.u10_step) * args.u10_step + args.u10_step, args.u10_step)
    az_bins = np.arange(-180.0, 180.0 + args.azimuth_step, args.azimuth_step)

    vv_lookup, hh_lookup, mss_lookup = build_lookup(
        u10_bins=u10_bins,
        azimuth_bins_deg=az_bins,
        incidence_deg=args.incidence,
        wavelength_m=0.23,
        model_dir=args.model_dir,
        tilt_num_points=101,
        tilt_k_max=10.0,
        inverse_wave_age_tilt=1.5,
        wind_input=args.wind_input,
    )

    iu = nearest_indices(speed, u10_bins)
    ia = nearest_indices(rel_az_deg, az_bins)
    vv = vv_lookup[iu, ia]
    hh = hh_lookup[iu, ia]
    vv_db = db_from_sigma0(vv)
    hh_db = db_from_sigma0(hh)
    land_mask = None
    if args.landsea is not None and args.landsea.exists():
        land_mask = read_landsea_mask(args.landsea, u_da.shape, args.stride)
        sea_mask = ~land_mask
        speed_plot = np.where(sea_mask, speed, np.nan)
        vv_db_plot = np.where(sea_mask, vv_db, np.nan)
        hh_db_plot = np.where(sea_mask, hh_db, np.nan)
    else:
        sea_mask = np.ones_like(speed, dtype=bool)
        speed_plot = speed
        vv_db_plot = vv_db
        hh_db_plot = hh_db

    args.outdir.mkdir(parents=True, exist_ok=True)
    args.vis_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_sea_masked" if land_mask is not None else ""
    wind_suffix = "" if args.wind_input == "yurovskaya_a2" else f"_{args.wind_input}"
    npz_path = args.outdir / f"nrcs_lband_japan_21090715_stride2{suffix}{wind_suffix}.npz"
    png_path = args.outdir / f"nrcs_lband_japan_21090715_stride2{suffix}{wind_suffix}.png"
    html_path = args.vis_dir / f"nrcs-lband-japan-wind{suffix.replace('_', '-')}{wind_suffix.replace('_', '-')}.html"
    title = (
        "Sea-only rain-free tilted L-band NRCS, incidence 31 deg, radar azimuth 77.5 deg"
        if land_mask is not None
        else "Rain-free tilted L-band NRCS, incidence 31 deg, radar azimuth 77.5 deg"
    )

    np.savez_compressed(
        npz_path,
        lon=lon,
        lat=lat,
        u=u,
        v=v,
        speed=speed,
        downwind_deg=downwind_deg,
        relative_azimuth_deg=rel_az_deg,
        vv_sigma0=vv,
        hh_sigma0=hh,
        vv_sigma0_db=vv_db,
        hh_sigma0_db=hh_db,
        sea_mask=sea_mask,
        u10_bins=u10_bins,
        azimuth_bins_deg=az_bins,
        vv_lookup=vv_lookup,
        hh_lookup=hh_lookup,
        tilt_mss_lookup=mss_lookup,
        wind_input=args.wind_input,
        bragg_directions="two_sided_mean",
    )
    make_plot(png_path, lon, lat, speed_plot, vv_db_plot, hh_db_plot, title)
    make_html(html_path, png_path, title)

    summary = {
        "u_var": uname,
        "v_var": vname,
        "shape": list(speed.shape),
        "time": str(u_da.get_index("time")[0]) if "time" in u_da.dims else str(uds["time"].values[0]) if "time" in uds else "",
        "u10_range": [float(np.nanmin(speed)), float(np.nanmax(speed))],
        "vv_db_range": [float(np.nanmin(vv_db)), float(np.nanmax(vv_db))],
        "hh_db_range": [float(np.nanmin(hh_db)), float(np.nanmax(hh_db))],
        "sea_only_vv_db_range": [float(np.nanmin(vv_db_plot)), float(np.nanmax(vv_db_plot))],
        "sea_only_hh_db_range": [float(np.nanmin(hh_db_plot)), float(np.nanmax(hh_db_plot))],
        "sea_fraction": float(np.mean(sea_mask)),
        "wind_input": args.wind_input,
        "bragg_directions": "two_sided_mean",
        "npz": str(npz_path),
        "png": str(png_path),
        "html": str(html_path),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
