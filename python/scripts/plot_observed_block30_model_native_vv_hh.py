#!/usr/bin/env python3
"""Plot observed and modeled VV/HH sigma0, including transient fields when available."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent  # python/scripts
PYTHON_DIR = SCRIPT_DIR.parent               # python
REPO_ROOT = PYTHON_DIR.parent                # Ocean-Rain-by-LSAR

DEFAULT_VIS_DIR = REPO_ROOT / "outputs" / "vis"

import matplotlib.pyplot as plt
import numpy as np

def read_float32(path: Path, shape: tuple[int, int], endian: str) -> np.ndarray:
    dtype = {"big": ">f4", "little": "<f4", "native": "f4"}[endian]
    arr = np.fromfile(path, dtype=dtype)
    expected = shape[0] * shape[1]
    if arr.size != expected:
        raise ValueError(f"{path} has {arr.size} float32 values; expected {expected}")
    return arr.reshape(shape)


def positive_sigma0(arr: np.ndarray) -> np.ndarray:
    out = arr.astype(np.float32, copy=True)
    out[(out <= 0.0) | ~np.isfinite(out)] = np.nan
    return out


def block_nanmean(arr: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray]:
    nrows = arr.shape[0] // block * block
    ncols = arr.shape[1] // block * block
    cropped = arr[:nrows, :ncols]
    reshaped = cropped.reshape(nrows // block, block, ncols // block, block)
    finite = np.isfinite(reshaped)
    count = finite.sum(axis=(1, 3)).astype(np.float32)
    summed = np.nansum(reshaped, axis=(1, 3), dtype=np.float64)
    mean = np.full(count.shape, np.nan, dtype=np.float32)
    np.divide(summed, count, out=mean, where=count > 0)
    return mean, count


def block_coords(values: np.ndarray, block: int) -> np.ndarray:
    n = values.size // block * block
    return values[:n].reshape(n // block, block).mean(axis=1)


def combined_limits(
    obs: np.ndarray,
    model: np.ndarray,
    model_transient: np.ndarray | None,
    percentiles: tuple[float, float],
) -> tuple[float, float]:
    arrays = (obs, model, model_transient)
    vals = np.concatenate([arr[np.isfinite(arr)] for arr in arrays if arr is not None])
    if vals.size == 0:
        return 0.0, 1.0
    lo, hi = np.nanpercentile(vals, percentiles)
    if np.isclose(lo, hi):
        pad = max(abs(float(lo)) * 0.05, 1.0e-6)
        return float(lo - pad), float(hi + pad)
    return float(lo), float(hi)


def summary(arr: np.ndarray) -> dict[str, float]:
    vals = arr[np.isfinite(arr)]
    if vals.size == 0:
        return {
            "finite_fraction": 0.0,
            "min": float("nan"),
            "p2": float("nan"),
            "median": float("nan"),
            "p98": float("nan"),
            "max": float("nan"),
        }
    return {
        "finite_fraction": float(vals.size / arr.size),
        "min": float(np.min(vals)),
        "p2": float(np.percentile(vals, 2)),
        "median": float(np.median(vals)),
        "p98": float(np.percentile(vals, 98)),
        "max": float(np.max(vals)),
    }


def plot_panel(
    ax,
    lon,
    lat,
    data,
    title: str,
    lim: tuple[float, float],
    *,
    outline_lon: np.ndarray | None = None,
    outline_lat: np.ndarray | None = None,
    outline_mask: np.ndarray | None = None,
):
    mesh = ax.pcolormesh(lon, lat, data, shading="auto", cmap="viridis", vmin=lim[0], vmax=lim[1])
    if outline_mask is not None:
        mask = np.asarray(outline_mask, dtype=float)
        if np.nanmax(mask) > 0.5 and np.nanmin(mask) < 0.5:
            ax.contour(outline_lon, outline_lat, mask, levels=[0.5], colors="black", linewidths=2.8, zorder=8)
            ax.contour(outline_lon, outline_lat, mask, levels=[0.5], colors="white", linewidths=1.7, zorder=9)
    ax.set_title(title)
    ax.set_xlabel("longitude [degE]")
    ax.set_ylabel("latitude [degN]")
    ax.set_aspect("equal", adjustable="box")
    return mesh


def make_plot(
    path: Path,
    obs_lon: np.ndarray,
    obs_lat: np.ndarray,
    model_lon: np.ndarray,
    model_lat: np.ndarray,
    obs_vv: np.ndarray,
    obs_hh: np.ndarray,
    model_vv: np.ndarray,
    model_hh: np.ndarray,
    model_vv_transient: np.ndarray | None,
    model_hh_transient: np.ndarray | None,
    vv_lim: tuple[float, float],
    hh_lim: tuple[float, float],
    block: int,
    model_label: str,
    tau_eff: float,
    observed_domain_mask: np.ndarray,
):
    has_transient = model_vv_transient is not None
    columns = 3 if has_transient else 2
    fig, axes = plt.subplots(2, columns, figsize=(6.1 * columns, 9.2), constrained_layout=True)
    baseline = "equilibrium model" if has_transient else "model"
    panels = [
        (axes[0, 0], obs_lon, obs_lat, obs_vv, f"Observed VV {block}x{block} mean [linear]", vv_lim, False),
        (axes[0, 1], model_lon, model_lat, model_vv, f"VV {baseline} ({model_label}) [linear]", vv_lim, True),
        (axes[1, 0], obs_lon, obs_lat, obs_hh, f"Observed HH {block}x{block} mean [linear]", hh_lim, False),
        (axes[1, 1], model_lon, model_lat, model_hh, f"HH {baseline} ({model_label}) [linear]", hh_lim, True),
    ]
    if has_transient:
        panels.extend([
            (axes[0, 2], model_lon, model_lat, model_vv_transient,
             f"Modeled VV transient native grid (tau={tau_eff:g} s) [linear]", vv_lim, True),
            (axes[1, 2], model_lon, model_lat, model_hh_transient,
             f"Modeled HH transient native grid (tau={tau_eff:g} s) [linear]", hh_lim, True),
        ])
    for ax, lon, lat, data, title, lim, show_outline in panels:
        if show_outline:
            mesh = plot_panel(
                ax,
                lon,
                lat,
                data,
                title,
                lim,
                outline_lon=obs_lon,
                outline_lat=obs_lat,
                outline_mask=observed_domain_mask,
            )
        else:
            mesh = plot_panel(ax, lon, lat, data, title, lim)
        fig.colorbar(mesh, ax=ax, shrink=0.84)
    modeled = "equilibrium and transient models" if has_transient else "model"
    fig.suptitle(f"Observed {block}x{block} mean and {modeled} ({model_label}), linear scale")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def make_html(path: Path, png_path: Path, block: int):
    encoded = base64.b64encode(png_path.read_bytes()).decode("ascii")
    html = f"""<div id="observed-block{block}-model-native-vv-hh-outline" style="width:100%;">
  <figure style="margin:0;">
    <img alt="Observed block averages and modeled VV and HH sigma0 in linear scale" src="data:image/png;base64,{encoded}" style="display:block;width:100%;height:auto;border:1px solid var(--border);border-radius:8px;" />
  </figure>
</div>
"""
    path.write_text(html)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obs-hh", type=Path, default=Path("210907_HH.mli.eqa"))
    parser.add_argument("--obs-vv", type=Path, default=Path("210907_VV.mli.eqa"))
    parser.add_argument("--model", type=Path, default=Path("outputs/nrcs_hires_kyushu210907.npz"))
    parser.add_argument("--endian", choices=("big", "little", "native"), default="big")
    parser.add_argument("--block", type=int, default=30)
    parser.add_argument("--png", type=Path, default=Path("outputs/observed_block30_model_native_vv_hh_linear.png"))
    parser.add_argument("--npz", type=Path, default=Path("outputs/observed_block30_model_native_vv_hh_linear.npz"))
    parser.add_argument("--vis-dir", type=Path, default=DEFAULT_VIS_DIR)
    parser.add_argument("--html-name", default="observed-block30-model-native-vv-hh-linear.html")
    args = parser.parse_args()

    model = np.load(args.model)
    model_lat = model["lat"]
    model_lon = model["lon"]
    shape = (model_lat.size, model_lon.size)

    obs_hh = positive_sigma0(read_float32(args.obs_hh, shape, args.endian))
    obs_vv = positive_sigma0(read_float32(args.obs_vv, shape, args.endian))
    model_hh = positive_sigma0(model["hh_sigma0"])
    model_vv = positive_sigma0(model["vv_sigma0"])
    required_transient = ("vv_sigma0_transient", "hh_sigma0_transient")
    missing_transient = [key for key in required_transient if key not in model.files]
    if len(missing_transient) == 1:
        raise KeyError(f"Model NPZ has an incomplete transient VV/HH pair: missing {missing_transient[0]}")
    has_transient = not missing_transient
    model_vv_transient = positive_sigma0(model[required_transient[0]]) if has_transient else None
    model_hh_transient = positive_sigma0(model[required_transient[1]]) if has_transient else None
    tau_eff = float(np.asarray(model["tau_eff_s"]).reshape(())) if "tau_eff_s" in model.files else 0.0
    model_label = str(model["wind_input"]) if "wind_input" in model.files else "model"

    obs_hh_mean, obs_hh_count = block_nanmean(obs_hh, args.block)
    obs_vv_mean, obs_vv_count = block_nanmean(obs_vv, args.block)
    obs_lat = block_coords(model_lat, args.block)
    obs_lon = block_coords(model_lon, args.block)
    observed_domain_mask = np.isfinite(obs_vv_mean) & np.isfinite(obs_hh_mean)

    vv_lim = combined_limits(obs_vv_mean, model_vv, model_vv_transient, (2, 98))
    hh_lim = combined_limits(obs_hh_mean, model_hh, model_hh_transient, (2, 98))

    args.png.parent.mkdir(parents=True, exist_ok=True)
    args.vis_dir.mkdir(parents=True, exist_ok=True)
    make_plot(
        args.png,
        obs_lon,
        obs_lat,
        model_lon,
        model_lat,
        obs_vv_mean,
        obs_hh_mean,
        model_vv,
        model_hh,
        model_vv_transient,
        model_hh_transient,
        vv_lim,
        hh_lim,
        args.block,
        model_label,
        tau_eff,
        observed_domain_mask,
    )
    html_path = args.vis_dir / args.html_name
    make_html(html_path, args.png, args.block)

    np.savez_compressed(
        args.npz,
        observed_lat=obs_lat,
        observed_lon=obs_lon,
        model_lat=model_lat,
        model_lon=model_lon,
        block=args.block,
        observed_vv_mean=obs_vv_mean,
        observed_hh_mean=obs_hh_mean,
        observed_vv_count=obs_vv_count,
        observed_hh_count=obs_hh_count,
        observed_domain_mask=observed_domain_mask,
        vv_color_limits=np.array(vv_lim, dtype=np.float32),
        hh_color_limits=np.array(hh_lim, dtype=np.float32),
        endian=args.endian,
        model=str(args.model),
        model_wind_input=model_label,
        model_has_transient=has_transient,
        tau_eff_s=tau_eff,
    )

    result = {
        "input_shape": list(shape),
        "observed_block": args.block,
        "observed_block_shape": list(obs_vv_mean.shape),
        "model_shape": list(model_vv.shape),
        "endian": args.endian,
        "model_wind_input": model_label,
        "vv_color_limits": list(vv_lim),
        "hh_color_limits": list(hh_lim),
        "observed_vv_valid_pixel_fraction": float(np.isfinite(obs_vv).sum() / obs_vv.size),
        "observed_hh_valid_pixel_fraction": float(np.isfinite(obs_hh).sum() / obs_hh.size),
        "observed_vv_mean": summary(obs_vv_mean),
        "observed_hh_mean": summary(obs_hh_mean),
        "modeled_vv_native": summary(model_vv),
        "modeled_hh_native": summary(model_hh),
        "model_has_transient": has_transient,
        "tau_eff_s": tau_eff,
        "png": str(args.png),
        "npz": str(args.npz),
        "html": str(html_path),
    }
    if has_transient:
        result["modeled_vv_transient_native"] = summary(model_vv_transient)
        result["modeled_hh_transient_native"] = summary(model_hh_transient)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
