"""Plot two rain-rate differences relative to the midpoint of the input times."""
import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs=2, type=Path, metavar="NPZ",
                        help="Two RR files with identical bias factors, observation and grid")
    parser.add_argument("--scripts-dir", type=Path,
                        default=Path.home() / "Documents/Codex/Ocean-Rain-LSAR/python/scripts")
    parser.add_argument("--out", type=Path, default=Path("rr_tau_difference.png"))
    parser.add_argument("--block", type=int, default=5)
    parser.add_argument("--limit", type=float, default=20)
    args = parser.parse_args()
    if args.block < 1 or not np.isfinite(args.limit) or args.limit <= 0:
        parser.error("Block size and color limit must be positive")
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
        for key in ("lat", "lon", "incidence_deg_map", "incidence_bins_deg", "rr_lookup",
                    "hh_factor", "vv_factor", "factor_ratio_hh_db", "factor_ratio_vv_db"):
            if not np.array_equal(short[key], long[key], equal_nan=True):
                parser.error(f"Input files differ in {key}. Use the same model and bias factors.")

        # The estimator's dB lookup is linear in tau. Scale it before inversion
        # so the reference uses the same incidence interpolation and RR limit.
        reference_lookup = short["ratio_db_lookup"] * (reference_time / times[0])
        if not np.allclose(reference_lookup, long["ratio_db_lookup"] * (reference_time / times[1])):
            parser.error("The two dB lookups are inconsistent after scaling by tau.")
        rates = []
        for pol in ("vv", "hh"):
            rates.append(db_to_rr_incidence_map(
                short[f"factor_ratio_{pol}_db"], short["rr_lookup"], reference_lookup,
                short["incidence_bins_deg"], short["incidence_deg_map"],
            ))
        reference = median_rr(*rates)
        factors = (float(short["hh_factor"]), float(short["vv_factor"]))
        maps = [data["factor_rr_median"] - reference for data in (short, long)]

    lat_b, lon_b = block_coords(lat, args.block), block_coords(lon, args.block)
    dx, dy = abs(lon_b[1] - lon_b[0]), abs(lat_b[1] - lat_b[0])
    extent = (lon_b.min() - dx/2, lon_b.max() + dx/2, lat_b.min() - dy/2, lat_b.max() + dy/2)
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 6.1), sharex=True, sharey=True)
    fig.subplots_adjust(left=.095, right=.875, bottom=.15, top=.81, wspace=.14)
    fig.suptitle(f"Rain-rate difference relative to {reference_time:g} s",
                 x=.095, y=.965, ha="left", fontsize=18, weight="bold")
    fig.text(.095, .903, f"VV/HH median   ·   Fixed factors: HH {factors[0]:g}, VV {factors[1]:g}",
             fontsize=11)
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#d9dde2")
    norm = TwoSlopeNorm(vmin=-args.limit, vcenter=0, vmax=args.limit)
    for ax, tau, diff in zip(axes, times, maps):
        avg = block_nanmean(diff, args.block)[0]
        print(f"{tau:g} s − {reference_time:g} s: median / p5 / p95 (mm/h)",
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
    cb = fig.colorbar(image, cax=fig.add_axes([.906, .18, .019, .60]), extend="both")
    cb.set_label("Rain-rate difference (mm/h)")
    fig.text(.095, .035, f"{args.block} × {args.block} pixel means   ·   Gray: no valid estimate",
             fontsize=10)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=230)
    plt.close(fig)


if __name__ == "__main__":
    main()
