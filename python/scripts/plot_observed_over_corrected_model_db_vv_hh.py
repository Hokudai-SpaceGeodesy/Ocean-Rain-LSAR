#!/usr/bin/env python3
"""Plot 10log10(observed/corrected model) for VV/HH sigma0."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from scipy.interpolate import RegularGridInterpolator


def read_float32(path: Path, shape: tuple[int, int], endian: str) -> np.ndarray:
    dtype = {"big": ">f4", "little": "<f4", "native": "f4"}[endian]
    arr = np.fromfile(path, dtype=dtype)
    expected = shape[0] * shape[1]
    if arr.size != expected:
        raise ValueError(f"{path} has {arr.size} float32 values; expected {expected}")
    return arr.reshape(shape)


def positive_sigma0(a: np.ndarray) -> np.ndarray:
    out = a.astype(np.float32, copy=True)
    out[(out <= 0.0) | ~np.isfinite(out)] = np.nan
    return out


def choose_model_fields(model: np.lib.npyio.NpzFile, model_kind: str) -> tuple[str, str]:
    if model_kind == "auto":
        model_kind = "transient" if "vv_sigma0_transient" in model.files else "equilibrium"
    if model_kind == "transient":
        vv_key = "vv_sigma0_transient"
        hh_key = "hh_sigma0_transient"
    elif model_kind == "equilibrium":
        vv_key = "vv_sigma0"
        hh_key = "hh_sigma0"
    else:
        raise ValueError("model_kind must be auto, equilibrium, or transient")
    for key in (vv_key, hh_key):
        if key not in model.files:
            raise KeyError(f"{key} is not present in the model NPZ")
    return vv_key, hh_key


def read_landsea_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    raw = np.fromfile(path, dtype=">f4")
    expected = shape[0] * shape[1]
    if raw.size != expected:
        raise ValueError(f"{path} has {raw.size} values; expected {expected}")
    return raw.reshape(shape[0], shape[1])[::-1, :] > 0.5


def interpolate_mask_chunked(src_lat, src_lon, mask, target_lat, target_lon, rows_per_chunk=256):
    interp = RegularGridInterpolator(
        (src_lat, src_lon),
        mask.astype(np.float32),
        method="nearest",
        bounds_error=False,
        fill_value=0.0,
    )
    out = np.empty((target_lat.size, target_lon.size), dtype=bool)
    lon2_base = np.broadcast_to(target_lon[None, :], (rows_per_chunk, target_lon.size))
    for i0 in range(0, target_lat.size, rows_per_chunk):
        i1 = min(i0 + rows_per_chunk, target_lat.size)
        lat_chunk = target_lat[i0:i1]
        lon2 = lon2_base[: lat_chunk.size]
        lat2 = np.broadcast_to(lat_chunk[:, None], lon2.shape)
        points = np.column_stack([lat2.ravel(), lon2.ravel()])
        out[i0:i1] = interp(points).reshape(lat_chunk.size, target_lon.size) > 0.5
    return out


def interpolate_field_chunked(
    src_lat, src_lon, field, target_lat, target_lon, rows_per_chunk=256
):
    interp = RegularGridInterpolator(
        (src_lat, src_lon),
        np.asarray(field, dtype=float),
        method="linear",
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


def nearest_indices(values: np.ndarray, bins: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    bins = np.asarray(bins)
    upper = np.searchsorted(bins, values, side="left")
    upper = np.clip(upper, 0, bins.size - 1)
    lower = np.clip(upper - 1, 0, bins.size - 1)
    use_lower = np.abs(values - bins[lower]) <= np.abs(values - bins[upper])
    return np.where(use_lower, lower, upper)


def scalar_text(value) -> str:
    return str(np.asarray(value).reshape(()).item())


def lookup_at_incidence(
    model: np.lib.npyio.NpzFile,
    key: str,
    center_key: str,
    reference_incidence_deg: float,
) -> np.ndarray:
    center_incidence = float(np.asarray(model["incidence_deg"]).reshape(()))
    if key not in model.files:
        if not np.isclose(reference_incidence_deg, center_incidence):
            raise ValueError(
                f"{key} is not stored in the model; reference incidence must be "
                f"the center value {center_incidence:g} deg"
            )
        return np.asarray(model[center_key], dtype=float)

    bins = np.asarray(model["incidence_bins_deg"], dtype=float).reshape(-1)
    stack = np.asarray(model[key], dtype=float)
    if reference_incidence_deg < bins[0] or reference_incidence_deg > bins[-1]:
        raise ValueError(
            f"Reference incidence {reference_incidence_deg:g} deg is outside "
            f"{bins[0]:g}..{bins[-1]:g} deg"
        )
    upper = int(np.searchsorted(bins, reference_incidence_deg, side="right"))
    upper = min(max(upper, 1), bins.size - 1)
    lower = upper - 1
    weight = (reference_incidence_deg - bins[lower]) / (bins[upper] - bins[lower])
    return stack[lower] + weight * (stack[upper] - stack[lower])


def uniform_incidence_adjustment(
    model: np.lib.npyio.NpzFile,
    model_kind: str,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
    reference_incidence_deg: float | None,
) -> tuple[np.ndarray, np.ndarray, float]:
    required = {
        "source_lat",
        "source_lon",
        "source_speed",
        "relative_azimuth_deg",
        "u10_bins",
        "azimuth_bins_deg",
        "incidence_deg",
    }
    missing = sorted(required.difference(model.files))
    if missing:
        raise ValueError(f"Model NPZ lacks incidence-adjustment fields: {missing}")

    center_incidence = float(np.asarray(model["incidence_deg"]).reshape(()))
    reference = center_incidence if reference_incidence_deg is None else reference_incidence_deg
    if model_kind == "transient":
        local_vv_key = "source_vv_sigma0_transient"
        local_hh_key = "source_hh_sigma0_transient"
        vv_lookup_key = "vv_transient_lookup_by_incidence"
        hh_lookup_key = "hh_transient_lookup_by_incidence"
        vv_center_key = "vv_transient_lookup"
        hh_center_key = "hh_transient_lookup"
    else:
        local_vv_key = "source_vv_sigma0"
        local_hh_key = "source_hh_sigma0"
        vv_lookup_key = "vv_lookup_by_incidence"
        hh_lookup_key = "hh_lookup_by_incidence"
        vv_center_key = "vv_lookup"
        hh_center_key = "hh_lookup"
    for key in (local_vv_key, local_hh_key, vv_center_key, hh_center_key):
        if key not in model.files:
            raise ValueError(f"Model NPZ lacks incidence-adjustment field {key}")

    reference_vv_lookup = lookup_at_incidence(
        model, vv_lookup_key, vv_center_key, reference
    )
    reference_hh_lookup = lookup_at_incidence(
        model, hh_lookup_key, hh_center_key, reference
    )
    iu = nearest_indices(model["source_speed"], model["u10_bins"])
    ia = nearest_indices(model["relative_azimuth_deg"], model["azimuth_bins_deg"])
    reference_vv_source = reference_vv_lookup[iu, ia]
    reference_hh_source = reference_hh_lookup[iu, ia]
    local_vv_source = np.asarray(model[local_vv_key], dtype=float)
    local_hh_source = np.asarray(model[local_hh_key], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        vv_source_ratio = np.where(
            reference_vv_source > 0.0, local_vv_source / reference_vv_source, np.nan
        )
        hh_source_ratio = np.where(
            reference_hh_source > 0.0, local_hh_source / reference_hh_source, np.nan
        )
    source_lat = np.asarray(model["source_lat"], dtype=float)
    source_lon = np.asarray(model["source_lon"], dtype=float)
    vv_adjustment = interpolate_field_chunked(
        source_lat, source_lon, vv_source_ratio, target_lat, target_lon
    )
    hh_adjustment = interpolate_field_chunked(
        source_lat, source_lon, hh_source_ratio, target_lat, target_lon
    )
    return vv_adjustment, hh_adjustment, float(reference)


def land_mask_for_grid(landsea: Path, u_nc: Path, target_lat: np.ndarray, target_lon: np.ndarray) -> np.ndarray:
    ds = xr.open_dataset(u_nc)
    try:
        lat_name = "latitude" if "latitude" in ds else "lat"
        lon_name = "longitude" if "longitude" in ds else "lon"
        src_lat = ds[lat_name].values
        src_lon = ds[lon_name].values
        land = read_landsea_mask(landsea, (src_lat.size, src_lon.size))
        if src_lat.size > 1 and src_lat[0] > src_lat[-1]:
            land = land[::-1, :]
    finally:
        ds.close()
    return interpolate_mask_chunked(src_lat, src_lon, land, target_lat, target_lon)


def downsample_for_plot(lat, lon, arrays, max_pixels):
    step = max(1, int(np.ceil(max(lat.size, lon.size) / max_pixels)))
    return lat[::step], lon[::step], [a[::step, ::step] for a in arrays], step


def symmetric_limit(arrays, percentile):
    vals = np.concatenate([a[np.isfinite(a)] for a in arrays])
    if vals.size == 0:
        return 1.0
    limit = float(np.nanpercentile(np.abs(vals), percentile))
    return limit if np.isfinite(limit) and limit > 0 else 1.0


def summary(a):
    vals = a[np.isfinite(a)]
    if vals.size == 0:
        return {"finite_fraction": 0.0}
    return {
        "finite_fraction": float(vals.size / a.size),
        "min": float(np.nanmin(vals)),
        "p2": float(np.nanpercentile(vals, 2)),
        "median": float(np.nanmedian(vals)),
        "p98": float(np.nanpercentile(vals, 98)),
        "max": float(np.nanmax(vals)),
    }


def uniform_sigma0(raw_model: np.ndarray, factor: float, valid: np.ndarray, explicit: float | None) -> float:
    if explicit is not None:
        return float(explicit)
    use = valid & np.isfinite(raw_model) & (raw_model > 0)
    return float(np.nanmedian(raw_model[use]) * factor)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--obs-vv", type=Path, default=Path("210907_VV.mli.eqa"))
    parser.add_argument("--obs-hh", type=Path, default=Path("210907_HH.mli.eqa"))
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("outputs/nrcs_hires_kyushu210907_cp06_inc365_tau25_twosided.npz"),
    )
    parser.add_argument("--vv-factor", type=float, default=1.0500)
    parser.add_argument("--hh-factor", type=float, default=1.2514)
    parser.add_argument(
        "--vv-uniform-sigma0",
        type=float,
        help="Uniform corrected VV sigma0. If omitted, median(model in valid observed sea pixels) * vv_factor is used.",
    )
    parser.add_argument(
        "--hh-uniform-sigma0",
        type=float,
        help="Uniform corrected HH sigma0. If omitted, median(model in valid observed sea pixels) * hh_factor is used.",
    )
    parser.add_argument(
        "--correction-mode",
        choices=("factor", "uniform", "both"),
        default="both",
        help="Which corrected model to use in the denominator and plot.",
    )
    parser.add_argument(
        "--uniform-incidence-mode",
        choices=("auto", "none", "model-ratio"),
        default="auto",
        help=(
            "For the uniform model, optionally retain only the modeled local/"
            "reference incidence response. Auto enables this for variable-incidence models."
        ),
    )
    parser.add_argument(
        "--uniform-reference-incidence",
        type=float,
        help="Incidence [deg] represented by the supplied uniform sigma0; default: model center incidence.",
    )
    parser.add_argument(
        "--vv-uniform-reference-response",
        type=float,
        default=1.0,
        help="Median VV incidence response in the region used to derive the uniform value.",
    )
    parser.add_argument(
        "--hh-uniform-reference-response",
        type=float,
        default=1.0,
        help="Median HH incidence response in the region used to derive the uniform value.",
    )
    parser.add_argument(
        "--model-kind",
        choices=("auto", "equilibrium", "transient"),
        default="auto",
        help="Model fields to use. Auto prefers transient fields when present.",
    )
    parser.add_argument("--endian", choices=("big", "little", "native"), default="big")
    parser.add_argument("--landsea", type=Path, default=Path("LANDSEA.MSM_5K"))
    parser.add_argument("--u", type=Path, default=Path("21090715_u10.nc"))
    parser.add_argument("--max-plot-pixels", type=int, default=1800)
    parser.add_argument("--limit-percentile", type=float, default=98.0)
    parser.add_argument("--db-limit", type=float)
    parser.add_argument("--out", type=Path, default=Path("outputs/observed_over_corrected_model_db_vv_hh.png"))
    args = parser.parse_args()
    if args.vv_uniform_reference_response <= 0.0:
        parser.error("--vv-uniform-reference-response must be positive")
    if args.hh_uniform_reference_response <= 0.0:
        parser.error("--hh-uniform-reference-response must be positive")

    model = np.load(args.model)
    lat = model["lat"]
    lon = model["lon"]
    shape = (lat.size, lon.size)

    obs_vv = positive_sigma0(read_float32(args.obs_vv, shape, args.endian))
    obs_hh = positive_sigma0(read_float32(args.obs_hh, shape, args.endian))
    vv_key, hh_key = choose_model_fields(model, args.model_kind)
    resolved_model_kind = "transient" if vv_key == "vv_sigma0_transient" else "equilibrium"
    model_vv_raw = positive_sigma0(model[vv_key])
    model_hh_raw = positive_sigma0(model[hh_key])
    model_vv_factor = positive_sigma0(model_vv_raw * args.vv_factor)
    model_hh_factor = positive_sigma0(model_hh_raw * args.hh_factor)

    land = land_mask_for_grid(args.landsea, args.u, lat, lon)
    base_valid_vv = ~land & np.isfinite(obs_vv)
    base_valid_hh = ~land & np.isfinite(obs_hh)
    vv_uniform_value = uniform_sigma0(model_vv_raw, args.vv_factor, base_valid_vv, args.vv_uniform_sigma0)
    hh_uniform_value = uniform_sigma0(model_hh_raw, args.hh_factor, base_valid_hh, args.hh_uniform_sigma0)
    saved_incidence_mode = (
        scalar_text(model["incidence_mode"]).lower()
        if "incidence_mode" in model.files
        else "constant"
    )
    if args.uniform_incidence_mode == "auto":
        uniform_incidence_mode = (
            "model-ratio"
            if saved_incidence_mode == "range-azimuth"
            and args.correction_mode in ("uniform", "both")
            else "none"
        )
    else:
        uniform_incidence_mode = args.uniform_incidence_mode

    if uniform_incidence_mode == "model-ratio":
        vv_incidence_adjustment, hh_incidence_adjustment, reference_incidence = (
            uniform_incidence_adjustment(
                model,
                resolved_model_kind,
                lat,
                lon,
                args.uniform_reference_incidence,
            )
        )
        vv_incidence_adjustment = (
            vv_incidence_adjustment / args.vv_uniform_reference_response
        ).astype(np.float32)
        hh_incidence_adjustment = (
            hh_incidence_adjustment / args.hh_uniform_reference_response
        ).astype(np.float32)
    else:
        vv_incidence_adjustment = np.ones(shape, dtype=np.float32)
        hh_incidence_adjustment = np.ones(shape, dtype=np.float32)
        reference_incidence = (
            float(np.asarray(model["incidence_deg"]).reshape(()))
            if "incidence_deg" in model.files
            else float("nan")
        )
    model_vv_uniform = positive_sigma0(
        vv_uniform_value * vv_incidence_adjustment
    )
    model_hh_uniform = positive_sigma0(
        hh_uniform_value * hh_incidence_adjustment
    )

    ratios: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    if args.correction_mode in ("factor", "both"):
        valid_vv = base_valid_vv & np.isfinite(model_vv_factor) & (model_vv_factor > 0)
        valid_hh = base_valid_hh & np.isfinite(model_hh_factor) & (model_hh_factor > 0)
        ratio_vv_db = np.full(shape, np.nan, dtype=np.float32)
        ratio_hh_db = np.full(shape, np.nan, dtype=np.float32)
        ratio_vv_db[valid_vv] = 10.0 * np.log10(obs_vv[valid_vv] / model_vv_factor[valid_vv])
        ratio_hh_db[valid_hh] = 10.0 * np.log10(obs_hh[valid_hh] / model_hh_factor[valid_hh])
        ratios.append(("factor", "model * factor", ratio_vv_db, ratio_hh_db))
    if args.correction_mode in ("uniform", "both"):
        valid_vv = base_valid_vv & np.isfinite(model_vv_uniform) & (model_vv_uniform > 0)
        valid_hh = base_valid_hh & np.isfinite(model_hh_uniform) & (model_hh_uniform > 0)
        ratio_vv_db = np.full(shape, np.nan, dtype=np.float32)
        ratio_hh_db = np.full(shape, np.nan, dtype=np.float32)
        ratio_vv_db[valid_vv] = 10.0 * np.log10(obs_vv[valid_vv] / model_vv_uniform[valid_vv])
        ratio_hh_db[valid_hh] = 10.0 * np.log10(obs_hh[valid_hh] / model_hh_uniform[valid_hh])
        uniform_label = (
            "uniform model x incidence response"
            if uniform_incidence_mode == "model-ratio"
            else "uniform model"
        )
        ratios.append(("uniform", uniform_label, ratio_vv_db, ratio_hh_db))

    all_ratio_arrays = [item for _, _, vv_db, hh_db in ratios for item in (vv_db, hh_db)]

    limit = float(args.db_limit) if args.db_limit is not None else symmetric_limit(
        all_ratio_arrays, args.limit_percentile
    )
    lat_p, lon_p, arrays_p, step = downsample_for_plot(lat, lon, all_ratio_arrays, args.max_plot_pixels)

    ncols = len(ratios)
    fig, axes = plt.subplots(2, ncols, figsize=(8.4 * ncols, 10.0), constrained_layout=True)
    axes = np.asarray(axes).reshape(2, ncols)
    panels = []
    for col, (_, label, _, _) in enumerate(ratios):
        vv_p = arrays_p[2 * col]
        hh_p = arrays_p[2 * col + 1]
        panels.append((axes[0, col], vv_p, f"10 log10(Observed / ({label})) VV [dB]"))
        panels.append((axes[1, col], hh_p, f"10 log10(Observed / ({label})) HH [dB]"))
    for ax, data, title in panels:
        mesh = ax.pcolormesh(
            lon_p,
            lat_p,
            data,
            shading="auto",
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
        )
        ax.set_title(title)
        ax.set_xlabel("longitude [degE]")
        ax.set_ylabel("latitude [degN]")
        ax.set_aspect("equal", adjustable="box")
        fig.colorbar(mesh, ax=ax, shrink=0.84, label="dB")

    fig.suptitle(f"Observed/model ratio in dB, common scale +/-{limit:.3g} dB, plot decimation {step}x")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=180)
    plt.close(fig)

    ratio_summary = {
        f"{name}_vv_db": summary(vv_db) for name, _, vv_db, _ in ratios
    }
    ratio_summary.update({
        f"{name}_hh_db": summary(hh_db) for name, _, _, hh_db in ratios
    })
    print(json.dumps({
        "png": str(args.out),
        "model": str(args.model),
        "vv_key": vv_key,
        "hh_key": hh_key,
        "correction_mode": args.correction_mode,
        "vv_factor": args.vv_factor,
        "hh_factor": args.hh_factor,
        "vv_uniform_sigma0": vv_uniform_value,
        "hh_uniform_sigma0": hh_uniform_value,
        "uniform_incidence_mode": uniform_incidence_mode,
        "uniform_reference_incidence_deg": reference_incidence,
        "vv_uniform_reference_response": args.vv_uniform_reference_response,
        "hh_uniform_reference_response": args.hh_uniform_reference_response,
        "vv_incidence_adjustment": summary(vv_incidence_adjustment),
        "hh_incidence_adjustment": summary(hh_incidence_adjustment),
        "db_color_limits": [-limit, limit],
        "valid_vv_fraction": float(np.mean(base_valid_vv)),
        "valid_hh_fraction": float(np.mean(base_valid_hh)),
        "plot_decimation": step,
        "ratios": ratio_summary,
    }, indent=2))


if __name__ == "__main__":
    main()
