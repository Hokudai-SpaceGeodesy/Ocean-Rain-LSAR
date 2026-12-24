#!/usr/bin/env python3
"""Plot 10log10(observed/corrected model) for VV/HH sigma0."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from nrcs_polarizations import model_fields, observation_paths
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


def resolve_correction_defaults(args, model) -> bool:
    gmf = (
        "nrcs_model" in model.files
        and scalar_text(model["nrcs_model"]) == "isoguchi_shimada_2009_hh_bragg_vv"
    )
    if args.vv_factor is None:
        args.vv_factor = 1.0 if gmf else 1.0500
    if args.hh_factor is None:
        args.hh_factor = 1.0 if gmf else 1.2514
    if args.correction_mode is None:
        args.correction_mode = "factor" if gmf else "both"
    return gmf


def factor_model_label(gmf: bool, vv_factor: float, hh_factor: float) -> str:
    if gmf:
        return "GMF" if vv_factor == hh_factor == 1.0 else "GMF * factor"
    return "model * factor"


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
    *,
    active=(True, True),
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
    suffix = "_transient" if model_kind == "transient" else ""
    iu = nearest_indices(model["source_speed"], model["u10_bins"])
    ia = nearest_indices(model["relative_azimuth_deg"], model["azimuth_bins_deg"])
    source_lat = np.asarray(model["source_lat"], dtype=float)
    source_lon = np.asarray(model["source_lon"], dtype=float)
    adjustments = []
    for pol, enabled in zip(("vv", "hh"), active):
        if not enabled:
            adjustments.append(np.ones((target_lat.size, target_lon.size), dtype=np.float32))
            continue
        local_key = f"source_{pol}_sigma0{suffix}"
        center_key = f"{pol}{suffix}_lookup"
        for key in (local_key, center_key):
            if key not in model.files:
                raise ValueError(f"Model NPZ lacks incidence-adjustment field {key}")
        reference_lookup = lookup_at_incidence(
            model, f"{center_key}_by_incidence", center_key, reference
        )
        reference_source = reference_lookup[iu, ia]
        local_source = np.asarray(model[local_key], dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            source_ratio = np.where(reference_source > 0, local_source / reference_source, np.nan)
        adjustments.append(interpolate_field_chunked(
            source_lat, source_lon, source_ratio, target_lat, target_lon
        ))
    return adjustments[0], adjustments[1], float(reference)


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
    parser.add_argument("--obs-vv", type=Path, help="VV observation raster; supply either or both polarizations")
    parser.add_argument("--obs-hh", type=Path, help="HH observation raster; supply either or both polarizations")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("outputs/nrcs_hires_kyushu210907_cp06_inc365_tau25_twosided.npz"),
    )
    parser.add_argument("--vv-factor", type=float, help="Default: 1 for GMF models, otherwise 1.05")
    parser.add_argument("--hh-factor", type=float, help="Default: 1 for GMF models, otherwise 1.2514")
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
    parser.add_argument("--no-land-mask", action="store_true",
                        help="Keep valid land pixels and skip the land mask inputs")
    parser.add_argument("--block", type=int, default=1,
                        help="Average valid dB values in non-overlapping N x N blocks (default: 1)")
    parser.add_argument("--geotiff-prefix", type=Path,
                        help="Write GeoTIFFs named PREFIX_FIELD.tif")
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
    gmf = resolve_correction_defaults(args, model)
    lat = model["lat"]
    lon = model["lon"]
    shape = (lat.size, lon.size)
    if not 1 <= args.block <= min(shape):
        parser.error("--block must be a positive integer that fits both grid dimensions")
    if args.geotiff_prefix is not None and min(shape) // args.block < 2:
        parser.error("GeoTIFF output requires at least two blocks along each grid axis")

    paths = observation_paths(args.obs_vv, args.obs_hh)
    active = tuple(path is not None for path in paths)
    (vv_key, hh_key), resolved_model_kind = model_fields(model, args.model_kind, active)
    missing = np.full(shape, np.nan, dtype=np.float32)
    obs_vv, obs_hh = (
        positive_sigma0(read_float32(path, shape, args.endian)) if path is not None else missing
        for path in paths
    )
    model_vv_raw, model_hh_raw = (
        positive_sigma0(model[key]) if key else missing for key in (vv_key, hh_key)
    )
    model_vv_factor = positive_sigma0(model_vv_raw * args.vv_factor)
    model_hh_factor = positive_sigma0(model_hh_raw * args.hh_factor)

    land = (np.zeros(shape, dtype=bool) if args.no_land_mask
            else land_mask_for_grid(args.landsea, args.u, lat, lon))
    base_valid_vv = ~land & np.isfinite(obs_vv)
    base_valid_hh = ~land & np.isfinite(obs_hh)
    vv_uniform_value = (
        uniform_sigma0(model_vv_raw, args.vv_factor, base_valid_vv, args.vv_uniform_sigma0)
        if active[0] else float("nan")
    )
    hh_uniform_value = (
        uniform_sigma0(model_hh_raw, args.hh_factor, base_valid_hh, args.hh_uniform_sigma0)
        if active[1] else float("nan")
    )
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
                active=active,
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
        factor_label = factor_model_label(gmf, args.vv_factor if active[0] else 1.0,
                                         args.hh_factor if active[1] else 1.0)
        ratios.append(("factor", factor_label, ratio_vv_db, ratio_hh_db))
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

    if args.block > 1:
        from plot_observed_block30_model_native_vv_hh import block_coords, block_nanmean

        averaged_ratios = []
        for mode, label, vv_db, hh_db in ratios:
            averaged = []
            for values in (vv_db, hh_db):
                finite_values = np.where(np.isfinite(values), values, np.nan)
                averaged.append(block_nanmean(finite_values, args.block)[0])
            averaged_ratios.append((mode, label, averaged[0], averaged[1]))
        ratios = averaged_ratios
        lat, lon = block_coords(lat, args.block), block_coords(lon, args.block)

    geotiffs = []
    if args.geotiff_prefix is not None:
        from write_nrcs_geotiff import write_geotiffs

        fields = {
            f"{mode}_ratio_{pol}_db": values
            for mode, _, vv_db, hh_db in ratios
            for pol, values, enabled in zip(("vv", "hh"), (vv_db, hh_db), active)
            if enabled
        }
        geotiffs = write_geotiffs(args.geotiff_prefix, lat, lon, fields)

    all_ratio_arrays = [item for _, _, vv_db, hh_db in ratios for item in (vv_db, hh_db)]

    limit = float(args.db_limit) if args.db_limit is not None else symmetric_limit(
        all_ratio_arrays, args.limit_percentile
    )
    lat_p, lon_p, arrays_p, step = downsample_for_plot(lat, lon, all_ratio_arrays, args.max_plot_pixels)

    ncols = len(ratios)
    channels = [(i, pol) for i, pol in enumerate(("VV", "HH")) if active[i]]
    fig, axes = plt.subplots(len(channels), ncols, squeeze=False,
                             figsize=(8.4 * ncols, 5.0 * len(channels)), constrained_layout=True)
    panels = []
    for col, (_, label, _, _) in enumerate(ratios):
        denominator = label if label == "GMF" else f"({label})"
        for row, (index, pol) in enumerate(channels):
            title = f"10 log10(Observed / {denominator}) {pol} [dB]"
            panels.append((axes[row, col], arrays_p[2 * col + index], title))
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

    averaging = f", {args.block}x{args.block} block mean" if args.block > 1 else ""
    fig.suptitle(
        f"Observed/model ratio in dB{averaging}, common scale +/-{limit:.3g} dB, plot decimation {step}x"
    )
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
        "geotiffs": geotiffs,
        "land_mask_applied": not args.no_land_mask,
        "model": str(args.model),
        "polarizations": [pol for _, pol in channels],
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
        "block": args.block,
        "output_shape": [lat.size, lon.size],
        "plot_decimation": step,
        "ratios": ratio_summary,
    }, indent=2))


if __name__ == "__main__":
    main()
