#!/usr/bin/env python3
"""Export and plot the RR-to-observed/model NRCS dB conversion lookup."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def scalar_value(data, key: str, default):
    if key not in data:
        return default
    return np.asarray(data[key]).reshape(()).item()


def conversion_at_incidence(
    ratio_db_by_incidence: np.ndarray,
    incidence_bins_deg: np.ndarray,
    incidence_deg: float,
) -> np.ndarray:
    if incidence_deg < incidence_bins_deg[0] or incidence_deg > incidence_bins_deg[-1]:
        raise ValueError(
            f"Requested incidence {incidence_deg:g} deg is outside the saved range "
            f"{incidence_bins_deg[0]:g}..{incidence_bins_deg[-1]:g} deg"
        )
    upper = int(np.searchsorted(incidence_bins_deg, incidence_deg, side="right"))
    upper = min(max(upper, 1), incidence_bins_deg.size - 1)
    lower = upper - 1
    weight = (incidence_deg - incidence_bins_deg[lower]) / (
        incidence_bins_deg[upper] - incidence_bins_deg[lower]
    )
    return ratio_db_by_incidence[lower] + weight * (
        ratio_db_by_incidence[upper] - ratio_db_by_incidence[lower]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/rr_from_nrcs_decrease_vv_hh_170818_cp06.npz"),
        help="RR-estimation NPZ containing rr_lookup and ratio_db_lookup.",
    )
    parser.add_argument(
        "--out-prefix",
        type=Path,
        default=Path("outputs/rr_db_conversion_170818_cp06"),
    )
    parser.add_argument(
        "--incidence-mode",
        choices=("auto", "constant", "model-map"),
        default="auto",
        help=(
            "Auto plots all saved incidence-bin curves when present. Constant plots "
            "one curve, optionally interpolated at --incidence."
        ),
    )
    parser.add_argument(
        "--incidence",
        type=float,
        help="Incidence angle [deg] for a single interpolated curve.",
    )
    args = parser.parse_args()

    with np.load(args.input) as data:
        rr = np.asarray(data["rr_lookup"], dtype=float)
        ratio_db = np.asarray(data["ratio_db_lookup"], dtype=float)
        incidence = float(scalar_value(data, "incidence_deg", np.nan))
        incidence_bins = np.asarray(
            data["incidence_bins_deg"] if "incidence_bins_deg" in data else [incidence],
            dtype=float,
        ).reshape(-1)
        saved_incidence_mode = str(scalar_value(data, "incidence_mode", "constant"))
        wavelength = float(scalar_value(data, "wavelength_m", np.nan))
        tau_eff = float(scalar_value(data, "tau_eff_s", np.nan))
        wind_input = str(scalar_value(data, "wind_input", "unknown"))
        conversion = str(scalar_value(data, "rr_conversion", "unknown"))

    if rr.ndim != 1:
        raise ValueError("rr_lookup must be a 1-D array")
    if ratio_db.ndim == 1:
        ratio_db = ratio_db[None, :]
    if ratio_db.ndim != 2 or ratio_db.shape[1] != rr.size:
        raise ValueError("ratio_db_lookup must have shape [incidence, RR]")
    if incidence_bins.size != ratio_db.shape[0]:
        raise ValueError("incidence_bins_deg does not match ratio_db_lookup")
    if np.any(np.diff(rr) <= 0) or np.any(np.diff(ratio_db, axis=1) > 1e-12):
        raise ValueError("Conversion lookup is not monotonic")

    if args.incidence_mode == "auto":
        plot_mode = "constant" if args.incidence is not None else (
            "model-map" if incidence_bins.size > 1 else "constant"
        )
    else:
        plot_mode = args.incidence_mode

    if plot_mode == "model-map":
        if args.incidence is not None:
            parser.error("--incidence cannot be combined with --incidence-mode model-map")
        if incidence_bins.size < 2:
            parser.error("The input contains only one incidence-angle conversion curve")
        plotted_incidence = incidence_bins
        plotted_ratio_db = ratio_db
    else:
        selected_incidence = incidence if args.incidence is None else args.incidence
        if ratio_db.shape[0] == 1:
            if args.incidence is not None and np.isfinite(incidence) and not np.isclose(
                args.incidence, incidence
            ):
                parser.error(
                    "The input has only one conversion curve; --incidence must match "
                    f"its angle ({incidence:g} deg)"
                )
            selected_ratio_db = ratio_db[0]
        else:
            selected_ratio_db = conversion_at_incidence(
                ratio_db, incidence_bins, selected_incidence
            )
        plotted_incidence = np.asarray([selected_incidence], dtype=float)
        plotted_ratio_db = selected_ratio_db[None, :]

    linear_ratio = 10.0 ** (plotted_ratio_db / 10.0)
    attenuation_exponent = -np.log(linear_ratio)
    csv_path = args.out_prefix.with_suffix(".csv")
    png_path = args.out_prefix.with_suffix(".png")
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        if plot_mode == "model-map":
            writer.writerow([
                "incidence_deg",
                "RR_mm_per_h",
                "10log10_Obs_over_Model_correct_dB",
                "Obs_over_Model_correct_linear",
                "attenuation_exponent_A",
            ])
            for index, angle in enumerate(plotted_incidence):
                writer.writerows(
                    zip(
                        np.full(rr.shape, angle),
                        rr,
                        plotted_ratio_db[index],
                        linear_ratio[index],
                        attenuation_exponent[index],
                    )
                )
        else:
            writer.writerow([
                "RR_mm_per_h",
                "10log10_Obs_over_Model_correct_dB",
                "Obs_over_Model_correct_linear",
                "attenuation_exponent_A",
            ])
            writer.writerows(
                zip(rr, plotted_ratio_db[0], linear_ratio[0], attenuation_exponent[0])
            )

    fig, ax = plt.subplots(figsize=(8.2, 5.4), constrained_layout=True)
    colors = plt.get_cmap("viridis")(np.linspace(0.12, 0.88, plotted_incidence.size))
    for index, (angle, color) in enumerate(zip(plotted_incidence, colors)):
        ax.plot(
            rr,
            plotted_ratio_db[index],
            color=color,
            linewidth=2.2,
            label=f"{angle:g} deg",
        )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.grid(True, color="#c8c8c8", linewidth=0.7, alpha=0.7)
    ax.set_xlabel("Rain rate RR [mm/h]")
    ax.set_ylabel(r"$10\log_{10}(\mathrm{Obs}/\mathrm{Model}_{correct})$ [dB]")
    if plot_mode == "model-map":
        incidence_title = (
            f"incidence={plotted_incidence[0]:g}..{plotted_incidence[-1]:g} deg"
        )
    else:
        incidence_title = f"incidence={plotted_incidence[0]:g} deg"
    ax.set_title(
        f"RR to NRCS-change conversion\n{incidence_title}, "
        f"wavelength={wavelength:g} m, tau_eff={tau_eff:g} s"
    )
    ax.legend(title="Incidence", frameon=False)
    fig.savefig(png_path, dpi=180)
    plt.close(fig)

    print(f"input: {args.input}")
    print(f"wind input: {wind_input}")
    print(f"conversion: {conversion}")
    print(f"saved incidence mode: {saved_incidence_mode}")
    print(f"plot incidence mode: {plot_mode}")
    print(f"incidence bins [deg]: {plotted_incidence.tolist()}")
    print(f"CSV: {csv_path}")
    print(f"PNG: {png_path}")


if __name__ == "__main__":
    main()
