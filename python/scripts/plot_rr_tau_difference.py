"""Plot two rain-rate differences relative to the midpoint of the input times."""
import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MaxNLocator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs=2, type=Path, metavar="NPZ",
                        help="Two RR files with identical bias factors and observations for the selected polarization")
    parser.add_argument("--polarization", choices=("hh", "vv", "median"), default="hh",
                        help="HH (default), VV, or the pixelwise median of HH and VV")
    parser.add_argument("--scripts-dir", type=Path,
                        default=Path.home() / "Documents/Codex/Ocean-Rain-LSAR/python/scripts")
    parser.add_argument("--out", type=Path, default=Path("rr_tau_difference.png"))
    parser.add_argument("--block", type=int, default=5)
    parser.add_argument("--limit", type=float,
                        help="Fixed symmetric color limit in mm/h (default: autoscale both panels)")
    args = parser.parse_args()
    if args.block < 1:
        parser.error("Block size must be positive")
    if args.limit is not None and (not np.isfinite(args.limit) or args.limit <= 0):
        parser.error("Color limit must be finite and positive")
    sys.path.insert(0, str(args.scripts_dir.resolve()))
    from estimate_rr_from_observed_over_model_db import db_to_rr_incidence_map, median_rr
    from plot_observed_block30_model_native_vv_hh import block_coords, block_nanmean

    with np.load(args.files[0]) as first, np.load(args.files[1]) as second:
        short, long = sorted((first, second), key=lambda data: data["tau_eff_s"].item())
        times = [float(data["tau_eff_s"]) for data in (short, long)]
        if not np.isfinite(times).all() or not 0 < times[0] < times[1]:
            parser.error("The files must have distinct, positive tau_eff_s values")
        reference_time = sum(times) / 2
        lat, lon = short["lat"], short["lon"]
        if min(lat.size, lon.size) < 2 * args.block:
            parser.error("At least two complete blocks are needed per axis")
        channels = ("hh", "vv") if args.polarization == "median" else (args.polarization,)
        rr_key = f"factor_rr_{args.polarization}"
        for data in (short, long):
            if rr_key not in data or any(f"factor_ratio_{pol}_db" not in data for pol in channels):
                parser.error(f"{args.polarization} rainfall data are missing from an input file.")
            if "polarizations" in data and not all(pol.upper() in data["polarizations"] for pol in channels):
                parser.error(f"Both input files must contain the requested {args.polarization} data.")
        keys = ["lat", "lon", "incidence_deg_map", "incidence_bins_deg", "rr_lookup"]
        for pol in channels:
            keys.extend([f"{pol}_factor", f"factor_ratio_{pol}_db"])
        for key in keys:
            if not np.array_equal(short[key], long[key], equal_nan=True):
                parser.error(f"Input files differ in {key}. Use the same model and bias factors.")

        # The estimator's dB lookup is linear in tau. Scale it before inversion
        # so the reference uses the same incidence interpolation and RR limit.
        reference_lookup = short["ratio_db_lookup"] * (reference_time / times[0])
        if not np.allclose(reference_lookup, long["ratio_db_lookup"] * (reference_time / times[1])):
            parser.error("The two dB lookups are inconsistent after scaling by tau.")
        rates = []
        for pol in channels:
            rates.append(db_to_rr_incidence_map(
                short[f"factor_ratio_{pol}_db"], short["rr_lookup"], reference_lookup,
                short["incidence_bins_deg"], short["incidence_deg_map"],
            ))
        reference = median_rr(*rates) if args.polarization == "median" else rates[0]
        label = "HH/VV median" if args.polarization == "median" else args.polarization.upper()
        factors = ", ".join(f"{pol.upper()} {short[pol + '_factor'].item():g}" for pol in channels)
        maps = [data[rr_key] - reference for data in (short, long)]

    # Use the displayed block means, including the extrema of both panels.
    averages = [block_nanmean(diff, args.block)[0] for diff in maps]
    extrema = [np.max(np.abs(avg[np.isfinite(avg)])) for avg in averages
               if np.isfinite(avg).any()]
    if not extrema:
        parser.error("No valid rain-rate differences to plot")
    peak = max(extrema)
    if args.limit is None:
        bound = peak if peak > 0 else 1.0
        ticks = MaxNLocator(nbins=10, symmetric=True).tick_values(-bound, bound)
        limit = max(bound, ticks[-1])
        ticks[0], ticks[-1] = -limit, limit
    else:
        limit = args.limit
        ticks = np.linspace(-limit, limit, 11)
    print(f"Displayed maximum absolute difference: {peak:g} mm/h; color limits: ±{limit:g} mm/h")

    lat_b, lon_b = block_coords(lat, args.block), block_coords(lon, args.block)
    dx, dy = abs(lon_b[1] - lon_b[0]), abs(lat_b[1] - lat_b[0])
    extent = (lon_b.min() - dx/2, lon_b.max() + dx/2, lat_b.min() - dy/2, lat_b.max() + dy/2)
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 6.1), sharex=True, sharey=True)
    fig.subplots_adjust(left=.095, right=.875, bottom=.15, top=.81, wspace=.14)
    fig.suptitle(f"Rain-rate difference relative to {reference_time:g} s",
                 x=.095, y=.965, ha="left", fontsize=18, weight="bold")
    fig.text(.095, .903, f"{label}   ·   Fixed bias factor: {factors}", fontsize=11)
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#d9dde2")
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    for ax, tau, diff, avg in zip(axes, times, maps, averages):
        print(f"{label} | {tau:g} s − {reference_time:g} s: median / p5 / p95 (mm/h)",
              np.nanpercentile(diff, [50, 5, 95]))
        image = ax.imshow(avg, extent=extent, origin="upper" if lat[0] > lat[-1] else "lower",
                          interpolation="none", cmap=cmap, norm=norm,
                          aspect=1/np.cos(np.deg2rad(lat.mean())))
        change = 100 * (tau - reference_time) / reference_time
        ax.set_title(f"RR({tau:g} s) − RR({reference_time:g} s)   ({change:+g}% in τ)",
                     loc="left", fontsize=11, pad=9)
        ax.locator_params(axis="both", nbins=5)
        ax.tick_params(labelsize=9, length=3)
        ax.set_xlabel("Longitude (°E)")
    axes[0].set_ylabel("Latitude (°N)")
    cb = fig.colorbar(image, cax=fig.add_axes([.906, .18, .019, .60]),
                      extend="both" if peak > limit else "neither")
    cb.set_ticks(ticks)
    cb.set_label("Rain-rate difference (mm/h)")
    fig.text(.095, .035, f"{args.block} × {args.block} pixel means   ·   Gray: no valid estimate",
             fontsize=10)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=230)
    plt.close(fig)


if __name__ == "__main__":
    main()
