#!/usr/bin/env python3
"""Plot original, multiplicatively corrected, and uniform-corrected sigma0 maps."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def block_mean(a: np.ndarray, block: int) -> np.ndarray:
    nr = a.shape[0] // block * block
    nc = a.shape[1] // block * block
    x = a[:nr, :nc].reshape(nr // block, block, nc // block, block)
    count = np.isfinite(x).sum(axis=(1, 3))
    total = np.nansum(x, axis=(1, 3))
    out = np.full(count.shape, np.nan, dtype=np.float32)
    np.divide(total, count, out=out, where=count > 0)
    return out


def median_factor(obs: np.ndarray, model: np.ndarray, mask: np.ndarray) -> float:
    valid = np.isfinite(obs) & np.isfinite(model) & (obs > 0) & (model > 0) & mask
    return float(np.nanmedian(obs[valid] / model[valid]))


def masked_median(a: np.ndarray, mask: np.ndarray) -> float:
    valid = np.isfinite(a) & (a > 0) & mask
    return float(np.nanmedian(a[valid]))


def color_limits(*arrays: np.ndarray) -> tuple[float, float]:
    x = np.concatenate([a[np.isfinite(a)] for a in arrays])
    lo, hi = np.nanpercentile(x, [1.0, 99.0])
    return float(max(0.0, lo)), float(hi)


def choose_model_fields(model: np.lib.npyio.NpzFile, model_kind: str) -> tuple[str, str, str]:
    if model_kind == "auto":
        model_kind = "transient" if "vv_sigma0_transient" in model.files else "equilibrium"
    if model_kind == "transient":
        vv_key = "vv_sigma0_transient"
        hh_key = "hh_sigma0_transient"
        label = "transient"
    elif model_kind == "equilibrium":
        vv_key = "vv_sigma0"
        hh_key = "hh_sigma0"
        label = "equilibrium"
    else:
        raise ValueError("model_kind must be auto, equilibrium, or transient")
    for key in (vv_key, hh_key):
        if key not in model.files:
            raise KeyError(f"{key} is not present in the model NPZ")
    return vv_key, hh_key, label


def add_panel(ax, data: np.ndarray, title: str, extent, vmin: float, vmax: float):
    im = ax.imshow(
        data,
        origin="upper",
        extent=extent,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
        aspect="auto",
    )
    ax.set_title(title)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    return im


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-npz", default="outputs/nrcs_hires_kyushu210907_cp06_inc365_tau25_twosided.npz")
    parser.add_argument(
        "--comparison-npz",
        default="outputs/observed_block10_model_cp06_native_vv_hh_linear_outline.npz",
    )
    parser.add_argument(
        "--model-kind",
        choices=("auto", "equilibrium", "transient"),
        default="auto",
        help="Model fields to plot. Auto prefers transient fields when present.",
    )
    parser.add_argument("--vv-factor", type=float)
    parser.add_argument("--hh-factor", type=float)
    parser.add_argument(
        "--vv-uniform-sigma0",
        type=float,
        help="Uniform corrected VV sigma0. If omitted, median(block-mean model VV in observed domain) * vv_factor is used.",
    )
    parser.add_argument(
        "--hh-uniform-sigma0",
        type=float,
        help="Uniform corrected HH sigma0. If omitted, median(block-mean model HH in observed domain) * hh_factor is used.",
    )
    parser.add_argument("--out", default="outputs/model_cp06_corrected_vv_hh_linear.png")
    args = parser.parse_args()

    model = np.load(args.model_npz)
    comp = np.load(args.comparison_npz)
    block = int(comp["block"])
    vv_key, hh_key, model_label = choose_model_fields(model, args.model_kind)

    vv = model[vv_key].astype(np.float32)
    hh = model[hh_key].astype(np.float32)

    vv_block = block_mean(vv, block)
    hh_block = block_mean(hh, block)
    domain_mask = comp["observed_domain_mask"].astype(bool)

    if args.vv_factor is None:
        args.vv_factor = median_factor(comp["observed_vv_mean"], vv_block, domain_mask)
    if args.hh_factor is None:
        args.hh_factor = median_factor(comp["observed_hh_mean"], hh_block, domain_mask)

    vv_corr = vv * args.vv_factor
    hh_corr = hh * args.hh_factor
    vv_uniform_value = (
        float(args.vv_uniform_sigma0)
        if args.vv_uniform_sigma0 is not None
        else masked_median(vv_block, domain_mask) * args.vv_factor
    )
    hh_uniform_value = (
        float(args.hh_uniform_sigma0)
        if args.hh_uniform_sigma0 is not None
        else masked_median(hh_block, domain_mask) * args.hh_factor
    )
    vv_uniform = np.full_like(vv, vv_uniform_value, dtype=np.float32)
    hh_uniform = np.full_like(hh, hh_uniform_value, dtype=np.float32)

    lat = model["lat"]
    lon = model["lon"]
    extent = [float(np.nanmin(lon)), float(np.nanmax(lon)), float(np.nanmin(lat)), float(np.nanmax(lat))]
    vv_vmin, vv_vmax = color_limits(vv, vv_corr, vv_uniform)
    hh_vmin, hh_vmax = color_limits(hh, hh_corr, hh_uniform)

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.0), constrained_layout=True)
    im = add_panel(axes[0, 0], vv, "VV model before correction", extent, vv_vmin, vv_vmax)
    fig.colorbar(im, ax=axes[0, 0], label="VV sigma0 linear")
    im = add_panel(
        axes[0, 1],
        vv_corr,
        f"VV model corrected x {args.vv_factor:.6g}",
        extent,
        vv_vmin,
        vv_vmax,
    )
    fig.colorbar(im, ax=axes[0, 1], label="VV sigma0 linear")
    im = add_panel(
        axes[0, 2],
        vv_uniform,
        f"VV uniform corrected = {vv_uniform_value:.6g}",
        extent,
        vv_vmin,
        vv_vmax,
    )
    fig.colorbar(im, ax=axes[0, 2], label="VV sigma0 linear")
    im = add_panel(axes[1, 0], hh, "HH model before correction", extent, hh_vmin, hh_vmax)
    fig.colorbar(im, ax=axes[1, 0], label="HH sigma0 linear")
    im = add_panel(
        axes[1, 1],
        hh_corr,
        f"HH model corrected x {args.hh_factor:.6g}",
        extent,
        hh_vmin,
        hh_vmax,
    )
    fig.colorbar(im, ax=axes[1, 1], label="HH sigma0 linear")
    im = add_panel(
        axes[1, 2],
        hh_uniform,
        f"HH uniform corrected = {hh_uniform_value:.6g}",
        extent,
        hh_vmin,
        hh_vmax,
    )
    fig.colorbar(im, ax=axes[1, 2], label="HH sigma0 linear")

    tau_eff = float(model["tau_eff_s"]) if "tau_eff_s" in model.files else 0.0
    fig.suptitle(
        f"CP06 {model_label} model sigma0 before/after linear and uniform bias correction, tau={tau_eff:g} s",
        y=1.02,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(out)
    print(f"vv_factor={args.vv_factor:.12g}")
    print(f"hh_factor={args.hh_factor:.12g}")
    print(f"vv_uniform_sigma0={vv_uniform_value:.12g}")
    print(f"hh_uniform_sigma0={hh_uniform_value:.12g}")


if __name__ == "__main__":
    main()
