#!/usr/bin/env python3
"""Estimate RR using isotropic rain-viscosity damping of two-sided NRCS."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent  # python/scripts
PYTHON_DIR = SCRIPT_DIR.parent               # python
REPO_ROOT = PYTHON_DIR.parent                # Ocean-Rain-by-LSAR

DEFAULT_MODEL_DIR = PYTHON_DIR / "src"

import matplotlib.pyplot as plt
import numpy as np

from nrcs_polarizations import model_fields, observation_paths

from plot_observed_over_corrected_model_db_vv_hh import (
    downsample_for_plot,
    land_mask_for_grid,
    positive_sigma0,
    read_float32,
    resolve_correction_defaults,
    summary,
    uniform_incidence_adjustment,
    uniform_sigma0,
)

def rr_lookup(
    *,
    incidence_deg: float,
    wavelength_m: float,
    tau_eff_s: float,
    max_rr: float,
    n_rr: int,
    model_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sys.path.insert(0, str(model_dir))
    from bragg_nrcs import RadarParams, bragg_wavenumber
    from yurovskaya2013 import ModelParams, rain_effective_viscosity

    params = ModelParams()
    radar = RadarParams(wavelength=wavelength_m)
    k_bragg = float(bragg_wavenumber(incidence_deg, radar=radar, degrees=True))
    rr = np.linspace(0.0, max_rr, n_rr)
    nu0 = float(rain_effective_viscosity(np.array([k_bragg]), 0.0, params)[0])
    nu = np.array([rain_effective_viscosity(np.array([k_bragg]), r, params)[0] for r in rr])

    # beta_rate = omega*beta_wind - 4*nu*k^2. With beta_wind fixed, only the
    # rain-driven viscosity difference remains in observed/model.
    delta_beta_rate = -4.0 * (nu - nu0) * k_bragg**2
    ratio_db = 10.0 / np.log(10.0) * delta_beta_rate * tau_eff_s
    attenuation = -delta_beta_rate * tau_eff_s
    return rr, ratio_db, attenuation


def scalar_text(value) -> str:
    return str(np.asarray(value).reshape(()).item())


def validate_cp06_isotropic_model(
    model,
    *,
    incidence_deg: float | None,
    wavelength_m: float,
    tau_eff_s: float,
):
    required = {"cp06_c_beta_model", "cp06_viscous_damping"}
    missing = sorted(required.difference(model.files))
    if missing:
        raise ValueError(
            "CP06 isotropic-viscous RR inversion requires a model regenerated "
            f"with the current recompute script; missing fields: {missing}"
        )
    if not scalar_text(model["cp06_c_beta_model"]).startswith("2*rho_air"):
        raise ValueError("Model does not use the current CP06 C_beta(k,z0) implementation")
    if scalar_text(model["cp06_viscous_damping"]) != "isotropic_no_direction_factor":
        raise ValueError("Model does not use isotropic CP06 viscous damping")
    checks = [
        ("wavelength_m", wavelength_m, "wavelength"),
        ("tau_eff_s", tau_eff_s, "tau-eff"),
    ]
    if incidence_deg is not None:
        checks.insert(0, ("incidence_deg", incidence_deg, "incidence"))
    for field, requested, label in checks:
        if field in model:
            model_value = float(np.asarray(model[field]))
            if np.isclose(model_value, requested):
                continue
            raise ValueError(
                f"--{label} ({requested:g}) must match model {field} ({model_value:g}) "
                "for RR inversion"
            )


def db_to_rr(ratio_db: np.ndarray, rr_grid: np.ndarray, db_grid: np.ndarray) -> np.ndarray:
    out = np.full(ratio_db.shape, np.nan, dtype=np.float32)
    finite = np.isfinite(ratio_db)
    no_rain = finite & (ratio_db >= 0.0)
    rain = finite & (ratio_db < 0.0)
    out[no_rain] = 0.0

    # db_grid decreases monotonically from 0 with increasing RR.
    x = -db_grid
    y = rr_grid
    deficit = -ratio_db[rain]
    out[rain] = np.interp(deficit, x, y, left=0.0, right=rr_grid[-1]).astype(np.float32)
    return out


def db_to_rr_incidence_map(
    ratio_db: np.ndarray,
    rr_grid: np.ndarray,
    db_grid_by_incidence: np.ndarray,
    incidence_bins_deg: np.ndarray,
    incidence_deg_map: np.ndarray,
) -> np.ndarray:
    """Invert dB deficit using the two incidence curves surrounding each pixel."""
    ratio_db = np.asarray(ratio_db)
    incidence_deg_map = np.asarray(incidence_deg_map)
    incidence_bins_deg = np.asarray(incidence_bins_deg, dtype=float)
    db_grid_by_incidence = np.asarray(db_grid_by_incidence)
    if incidence_deg_map.shape != ratio_db.shape:
        raise ValueError(
            f"incidence_deg_map shape {incidence_deg_map.shape} does not match data {ratio_db.shape}"
        )
    if db_grid_by_incidence.shape != (incidence_bins_deg.size, rr_grid.size):
        raise ValueError("RR conversion table shape is inconsistent with incidence bins")
    if incidence_bins_deg.size == 1:
        return db_to_rr(ratio_db, rr_grid, db_grid_by_incidence[0])

    out = np.full(ratio_db.shape, np.nan, dtype=np.float32)
    finite = np.isfinite(ratio_db) & np.isfinite(incidence_deg_map)
    out[finite & (ratio_db >= 0.0)] = 0.0
    rain = finite & (ratio_db < 0.0)
    for index in range(incidence_bins_deg.size - 1):
        if index == incidence_bins_deg.size - 2:
            selected = rain & (incidence_deg_map >= incidence_bins_deg[index]) & (
                incidence_deg_map <= incidence_bins_deg[index + 1]
            )
        else:
            selected = rain & (incidence_deg_map >= incidence_bins_deg[index]) & (
                incidence_deg_map < incidence_bins_deg[index + 1]
            )
        if not np.any(selected):
            continue
        deficit = -ratio_db[selected]
        rr_lower = np.interp(
            deficit, -db_grid_by_incidence[index], rr_grid, left=0.0, right=rr_grid[-1]
        )
        rr_upper = np.interp(
            deficit,
            -db_grid_by_incidence[index + 1],
            rr_grid,
            left=0.0,
            right=rr_grid[-1],
        )
        weight = (
            incidence_deg_map[selected] - incidence_bins_deg[index]
        ) / (incidence_bins_deg[index + 1] - incidence_bins_deg[index])
        out[selected] = (rr_lower + weight * (rr_upper - rr_lower)).astype(np.float32)
    return out


def median_rr(rr_vv: np.ndarray, rr_hh: np.ndarray) -> np.ndarray:
    rr_stack = np.stack([rr_vv, rr_hh])
    valid_count = np.sum(np.isfinite(rr_stack), axis=0)
    out = np.full(rr_vv.shape, np.nan, dtype=np.float32)
    out[valid_count > 0] = np.nanmedian(rr_stack[:, valid_count > 0], axis=0).astype(np.float32)
    return out


def ratio_and_rr(
    *,
    obs_vv: np.ndarray,
    obs_hh: np.ndarray,
    model_vv: np.ndarray,
    model_hh: np.ndarray,
    base_valid_vv: np.ndarray,
    base_valid_hh: np.ndarray,
    rr_grid: np.ndarray,
    db_grid: np.ndarray,
    incidence_bins_deg: np.ndarray | None = None,
    incidence_deg_map: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    valid_vv = base_valid_vv & np.isfinite(model_vv) & (model_vv > 0)
    valid_hh = base_valid_hh & np.isfinite(model_hh) & (model_hh > 0)
    ratio_vv_db = np.full(obs_vv.shape, np.nan, dtype=np.float32)
    ratio_hh_db = np.full(obs_hh.shape, np.nan, dtype=np.float32)
    ratio_vv_db[valid_vv] = 10.0 * np.log10(obs_vv[valid_vv] / model_vv[valid_vv])
    ratio_hh_db[valid_hh] = 10.0 * np.log10(obs_hh[valid_hh] / model_hh[valid_hh])
    if incidence_deg_map is None:
        rr_vv = db_to_rr(ratio_vv_db, rr_grid, db_grid)
        rr_hh = db_to_rr(ratio_hh_db, rr_grid, db_grid)
    else:
        rr_vv = db_to_rr_incidence_map(
            ratio_vv_db, rr_grid, db_grid, incidence_bins_deg, incidence_deg_map
        )
        rr_hh = db_to_rr_incidence_map(
            ratio_hh_db, rr_grid, db_grid, incidence_bins_deg, incidence_deg_map
        )
    return ratio_vv_db, ratio_hh_db, rr_vv, rr_hh, median_rr(rr_vv, rr_hh)


def plot_rr(path: Path, lon, lat, rr_sets, vmax, step, *, active=(True, True), block=1):
    ncols = len(rr_sets)
    selected = (*active, all(active))
    nrows = sum(selected)
    fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                             figsize=(8.6 * ncols, 13.0 * nrows / 3), constrained_layout=True)
    panels = []
    for col, (_, label, rr_vv, rr_hh, rr_median) in enumerate(rr_sets):
        rows = (
            (rr_vv, f"RR from VV NRCS decrease ({label}) [mm/h]"),
            (rr_hh, f"RR from HH NRCS decrease ({label}) [mm/h]"),
            (rr_median, f"Median RR from VV/HH ({label}) [mm/h]"),
        )
        for row, (data, title) in enumerate(item for item, enabled in zip(rows, selected) if enabled):
            panels.append((axes[row, col], data, title))
    for ax, data, title in panels:
        mesh = ax.pcolormesh(
            lon,
            lat,
            data,
            shading="auto",
            cmap="turbo",
            vmin=0.0,
            vmax=vmax,
        )
        ax.set_title(title)
        ax.set_xlabel("longitude [degE]")
        ax.set_ylabel("latitude [degN]")
        ax.set_aspect("equal", adjustable="box")
        fig.colorbar(mesh, ax=ax, shrink=0.84, label="mm/h")
    averaging = f", {block}x{block} block mean" if block > 1 else ""
    fig.suptitle(f"Rain-rate estimate from negative observed/model NRCS ratio{averaging}, plot decimation {step}x")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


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
        help="Which corrected model to use before converting observed/model deficit to RR.",
    )
    parser.add_argument(
        "--uniform-incidence-mode",
        choices=("auto", "none", "model-ratio"),
        default="auto",
        help=(
            "For the uniform denominator, retain only the modeled local/reference "
            "incidence response. Auto enables this for variable-incidence models."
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
    parser.add_argument(
        "--wind-input",
        choices=("auto", "yurovskaya_a2", "cp06_eq6"),
        default="auto",
        help="RR damping model. Auto reads wind_input from the model file.",
    )
    parser.add_argument(
        "--incidence-mode",
        choices=("auto", "constant", "model-map"),
        default="auto",
        help=(
            "RR conversion incidence handling. Auto uses --incidence when supplied, "
            "otherwise incidence_deg_map from the model when available."
        ),
    )
    parser.add_argument(
        "--incidence",
        type=float,
        help="Constant incidence [deg]. Supplying this in auto mode selects constant mode.",
    )
    parser.add_argument("--wavelength", type=float, help="Default: wavelength_m stored in model, else 0.23")
    parser.add_argument("--tau-eff", type=float, help="Default: tau_eff_s stored in model, else 25")
    parser.add_argument("--max-rr", type=float, default=150.0)
    parser.add_argument("--n-rr", type=int, default=2001)
    parser.add_argument("--rr-vmax", type=float, default=100.0)
    parser.add_argument("--endian", choices=("big", "little", "native"), default="big")
    parser.add_argument("--no-land-mask", action="store_true",
                        help="Keep valid land pixels and skip the land mask inputs")
    parser.add_argument("--block", type=int, default=1,
                        help="Average estimated rain rates in non-overlapping N x N blocks (default: 1)")
    parser.add_argument("--geotiff-prefix", type=Path,
                        help="Write GeoTIFFs named PREFIX_FIELD.tif")
    parser.add_argument("--landsea", type=Path, default=Path("LANDSEA.MSM_5K"))
    parser.add_argument("--u", type=Path, default=Path("21090715_u10.nc"))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--max-plot-pixels", type=int, default=1800)
    parser.add_argument("--out", type=Path, default=Path("outputs/rr_from_nrcs_decrease_vv_hh.png"))
    parser.add_argument("--npz", type=Path, default=Path("outputs/rr_from_nrcs_decrease_vv_hh.npz"))
    args = parser.parse_args()
    if args.vv_uniform_reference_response <= 0.0:
        parser.error("--vv-uniform-reference-response must be positive")
    if args.hh_uniform_reference_response <= 0.0:
        parser.error("--hh-uniform-reference-response must be positive")

    model = np.load(args.model)
    resolve_correction_defaults(args, model)
    gmf = (
        "nrcs_model" in model.files
        and scalar_text(model["nrcs_model"]) == "isoguchi_shimada_2009_hh_bragg_vv"
    )
    lat = model["lat"]
    lon = model["lon"]
    shape = (lat.size, lon.size)
    if not 1 <= args.block <= min(shape):
        parser.error("--block must be a positive integer that fits both grid dimensions")
    if args.geotiff_prefix is not None and min(shape) // args.block < 2:
        parser.error("GeoTIFF output requires at least two blocks along each grid axis")
    stored_incidence_mode = (
        scalar_text(model["incidence_mode"]).lower()
        if "incidence_mode" in model.files
        else "unknown"
    )
    stored_incidence_bins = (
        np.asarray(model["incidence_bins_deg"]).reshape(-1)
        if "incidence_bins_deg" in model.files
        else np.asarray([])
    )
    has_variable_incidence = (
        "incidence_deg_map" in model.files
        and stored_incidence_bins.size > 1
        and stored_incidence_mode in ("range-azimuth", "sar-pixel", "unknown")
    )
    if args.incidence_mode == "auto":
        if args.incidence is not None:
            incidence_mode = "constant"
        elif has_variable_incidence:
            incidence_mode = "model-map"
        else:
            incidence_mode = "constant"
    else:
        incidence_mode = args.incidence_mode

    incidence = args.incidence if args.incidence is not None else (
        float(np.asarray(model["incidence_deg"])) if "incidence_deg" in model else 36.5
    )
    if incidence_mode == "model-map":
        if args.incidence is not None:
            parser.error("--incidence cannot be combined with --incidence-mode model-map")
        if "incidence_deg_map" not in model or "incidence_bins_deg" not in model:
            parser.error(
                "--incidence-mode model-map requires incidence_deg_map and "
                "incidence_bins_deg in --model"
            )
        incidence_deg_map = np.asarray(model["incidence_deg_map"], dtype=np.float32)
        incidence_bins_deg = np.asarray(model["incidence_bins_deg"], dtype=float).reshape(-1)
        if incidence_deg_map.shape != shape:
            parser.error(
                f"model incidence_deg_map shape {incidence_deg_map.shape} does not match {shape}"
            )
        if incidence_bins_deg.size < 2 or np.any(np.diff(incidence_bins_deg) <= 0.0):
            parser.error("model incidence_bins_deg must contain at least two increasing angles")
    else:
        if not 0.0 < incidence < 90.0:
            parser.error("--incidence must be between 0 and 90 degrees")
        incidence_deg_map = None
        incidence_bins_deg = np.asarray([incidence], dtype=float)
    wavelength = args.wavelength if args.wavelength is not None else (
        float(np.asarray(model["wavelength_m"])) if "wavelength_m" in model else 0.23
    )
    tau_eff = args.tau_eff if args.tau_eff is not None else (
        float(np.asarray(model["tau_eff_s"])) if "tau_eff_s" in model else 25.0
    )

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
    if args.wind_input == "auto":
        if "wind_input" not in model:
            raise ValueError("--wind-input auto requires wind_input in the model file")
        wind_input = scalar_text(model["wind_input"]).lower()
    else:
        wind_input = args.wind_input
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
        vv_incidence_adjustment, hh_incidence_adjustment, uniform_reference_incidence = (
            uniform_incidence_adjustment(
                model,
                resolved_model_kind,
                lat,
                lon,
                args.uniform_reference_incidence,
                **({"active": active} if not all(active) else {}),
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
        uniform_reference_incidence = incidence
    model_vv_uniform = positive_sigma0(vv_uniform_value * vv_incidence_adjustment)
    model_hh_uniform = positive_sigma0(hh_uniform_value * hh_incidence_adjustment)

    conversion_tables = [
        rr_lookup(
            incidence_deg=float(angle),
            wavelength_m=wavelength,
            tau_eff_s=tau_eff,
            max_rr=args.max_rr,
            n_rr=args.n_rr,
            model_dir=args.model_dir,
        )
        for angle in incidence_bins_deg
    ]
    rr_grid = conversion_tables[0][0]
    db_grid_by_incidence = np.stack([table[1] for table in conversion_tables])
    attenuation_by_incidence = np.stack([table[2] for table in conversion_tables])
    if incidence_mode == "constant":
        db_grid = db_grid_by_incidence[0]
        attenuation_grid = attenuation_by_incidence[0]
    else:
        db_grid = db_grid_by_incidence
        attenuation_grid = attenuation_by_incidence
    rr_conversion = "direction_independent"
    if wind_input == "cp06_eq6":
        validate_cp06_isotropic_model(
            model,
            incidence_deg=incidence if incidence_mode == "constant" else None,
            wavelength_m=wavelength,
            tau_eff_s=tau_eff,
        )
        rr_conversion = "cp06_two_sided_isotropic_viscous_damping"
    if incidence_mode == "model-map":
        rr_conversion += "_incidence_map"
    rr_sets = []
    save_arrays = {}
    if args.correction_mode in ("factor", "both"):
        ratio_vv_db, ratio_hh_db, rr_vv, rr_hh, rr_median = ratio_and_rr(
            obs_vv=obs_vv,
            obs_hh=obs_hh,
            model_vv=model_vv_factor,
            model_hh=model_hh_factor,
            base_valid_vv=base_valid_vv,
            base_valid_hh=base_valid_hh,
            rr_grid=rr_grid,
            db_grid=db_grid,
            incidence_bins_deg=incidence_bins_deg,
            incidence_deg_map=incidence_deg_map,
        )
        factor_label = "model * factor"
        if gmf:
            unit_vv = not active[0] or args.vv_factor == 1.0
            unit_hh = not active[1] or args.hh_factor == 1.0
            factor_label = "GMF" if unit_vv and unit_hh else "GMF * factor"
        if not all(active):
            rr_median = missing
        rr_sets.append(("factor", factor_label, rr_vv, rr_hh, rr_median))
        save_arrays.update({
            "factor_ratio_vv_db": ratio_vv_db,
            "factor_ratio_hh_db": ratio_hh_db,
            "factor_rr_vv": rr_vv,
            "factor_rr_hh": rr_hh,
            "factor_rr_median": rr_median,
        })
    if args.correction_mode in ("uniform", "both"):
        ratio_vv_db, ratio_hh_db, rr_vv, rr_hh, rr_median = ratio_and_rr(
            obs_vv=obs_vv,
            obs_hh=obs_hh,
            model_vv=model_vv_uniform,
            model_hh=model_hh_uniform,
            base_valid_vv=base_valid_vv,
            base_valid_hh=base_valid_hh,
            rr_grid=rr_grid,
            db_grid=db_grid,
            incidence_bins_deg=incidence_bins_deg,
            incidence_deg_map=incidence_deg_map,
        )
        uniform_label = (
            "uniform model x incidence response"
            if uniform_incidence_mode == "model-ratio"
            else "uniform model"
        )
        if not all(active):
            rr_median = missing
        rr_sets.append(("uniform", uniform_label, rr_vv, rr_hh, rr_median))
        save_arrays.update({
            "uniform_ratio_vv_db": ratio_vv_db,
            "uniform_ratio_hh_db": ratio_hh_db,
            "uniform_rr_vv": rr_vv,
            "uniform_rr_hh": rr_hh,
            "uniform_rr_median": rr_median,
        })

    output_lat, output_lon = lat, lon
    output_sets = rr_sets
    if args.block > 1:
        from plot_observed_block30_model_native_vv_hh import block_coords, block_nanmean

        output_lat = block_coords(lat, args.block)
        output_lon = block_coords(lon, args.block)
        output_sets = []
        for mode, label, rr_vv, rr_hh, rr_median in rr_sets:
            averaged = []
            for values in (rr_vv, rr_hh, rr_median):
                averaged.append(block_nanmean(values, args.block)[0])
            output_sets.append((mode, label, *averaged))

    geotiffs = []
    if args.geotiff_prefix is not None:
        from write_nrcs_geotiff import write_geotiffs

        fields = {
            f"{mode}_rr_{pol}": values
            for mode, _, rr_vv, rr_hh, rr_median in output_sets
            for pol, values, enabled in zip(
                ("vv", "hh", "median"), (rr_vv, rr_hh, rr_median), (*active, all(active))
            )
            if enabled
        }
        geotiffs = write_geotiffs(args.geotiff_prefix, output_lat, output_lon, fields)

    rr_plot_arrays = [a for _, _, rr_vv, rr_hh, rr_median in output_sets for a in (rr_vv, rr_hh, rr_median)]
    lat_p, lon_p, arrays_p, step = downsample_for_plot(output_lat, output_lon, rr_plot_arrays, args.max_plot_pixels)
    rr_sets_p = []
    for i, (name, label, _, _, _) in enumerate(output_sets):
        rr_sets_p.append((name, label, arrays_p[3 * i], arrays_p[3 * i + 1], arrays_p[3 * i + 2]))
    plot_rr(args.out, lon_p, lat_p, rr_sets_p, args.rr_vmax, step, active=active, block=args.block)

    args.npz.parent.mkdir(parents=True, exist_ok=True)
    incidence_save = {
        "incidence_mode": incidence_mode,
        "incidence_bins_deg": incidence_bins_deg,
        "uniform_incidence_mode": uniform_incidence_mode,
        "uniform_reference_incidence_deg": uniform_reference_incidence,
        "vv_uniform_reference_response": args.vv_uniform_reference_response,
        "hh_uniform_reference_response": args.hh_uniform_reference_response,
    }
    if incidence_deg_map is not None:
        incidence_save["incidence_deg_map"] = incidence_deg_map
    np.savez_compressed(
        args.npz,
        lat=lat,
        lon=lon,
        **save_arrays,
        polarizations=[pol for pol, enabled in zip(("VV", "HH"), active) if enabled],
        rr_lookup=rr_grid,
        ratio_db_lookup=db_grid,
        attenuation_lookup=attenuation_grid,
        valid_vv=base_valid_vv,
        valid_hh=base_valid_hh,
        vv_factor=args.vv_factor,
        hh_factor=args.hh_factor,
        vv_uniform_sigma0=vv_uniform_value,
        hh_uniform_sigma0=hh_uniform_value,
        vv_uniform_incidence_adjustment=vv_incidence_adjustment,
        hh_uniform_incidence_adjustment=hh_incidence_adjustment,
        correction_mode=args.correction_mode,
        vv_key=vv_key,
        hh_key=hh_key,
        incidence_deg=incidence,
        **incidence_save,
        wavelength_m=wavelength,
        tau_eff_s=tau_eff,
        wind_input=wind_input,
        rr_conversion=rr_conversion,
    )

    rr_summary = {}
    for name, _, rr_vv, rr_hh, rr_median in rr_sets:
        rr_summary[f"{name}_rr_vv"] = summary(rr_vv)
        rr_summary[f"{name}_rr_hh"] = summary(rr_hh)
        rr_summary[f"{name}_rr_median"] = summary(rr_median)
        rr_summary[f"{name}_negative_vv_fraction"] = float(np.nanmean(save_arrays[f"{name}_ratio_vv_db"] < 0.0))
        rr_summary[f"{name}_negative_hh_fraction"] = float(np.nanmean(save_arrays[f"{name}_ratio_hh_db"] < 0.0))

    base_db_at_max_rr = np.asarray(db_grid)[..., -1]
    print(json.dumps({
        "png": str(args.out),
        "geotiffs": geotiffs,
        "block": args.block,
        "output_shape": [output_lat.size, output_lon.size],
        "land_mask_applied": not args.no_land_mask,
        "npz": str(args.npz),
        "model": str(args.model),
        "vv_key": vv_key,
        "hh_key": hh_key,
        "correction_mode": args.correction_mode,
        "vv_factor": args.vv_factor,
        "hh_factor": args.hh_factor,
        "vv_uniform_sigma0": vv_uniform_value,
        "hh_uniform_sigma0": hh_uniform_value,
        "uniform_incidence_mode": uniform_incidence_mode,
        "uniform_reference_incidence_deg": uniform_reference_incidence,
        "vv_uniform_reference_response": args.vv_uniform_reference_response,
        "hh_uniform_reference_response": args.hh_uniform_reference_response,
        "vv_uniform_incidence_adjustment": summary(vv_incidence_adjustment),
        "hh_uniform_incidence_adjustment": summary(hh_incidence_adjustment),
        "incidence_mode": incidence_mode,
        "incidence_range_deg": [
            float(incidence_bins_deg[0]),
            float(incidence_bins_deg[-1]),
        ],
        "base_db_at_max_rr_range": [
            float(np.min(base_db_at_max_rr)),
            float(np.max(base_db_at_max_rr)),
        ],
        "wind_input": wind_input,
        "rr_conversion": rr_conversion,
        "results": rr_summary,
        "rr_vmax": args.rr_vmax,
    }, indent=2))


if __name__ == "__main__":
    main()
