"""Compute Isoguchi & Shimada (2009) L-band HH NRCS on the native MSM subset."""
import argparse
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

import numpy as np


# Table II coefficients as supplied in run_GMF_MSM.m, grouped by equation.
COEFFICIENTS = np.array([
    [-24.6132, -6.31709, 1.46319],
    [2.92734, -0.894306, -0.130262],
    [-0.317086, 0.0231062, 0.0618355],
    [0.0141954, 0.00217386, -0.00432962],
    [-0.019147773, -0.090174967, 0.047353601],
    [0.0071883901, 0.019573817, -0.0055066932],
    [1.0295942, -0.93111517, 0.32195023],
    [-0.35496953, 0.20427109, 0.0072836811],
    [0.026917075, -0.011457193, -0.0014194834],
    [-0.87121872, -0.98821035, 0.94378859],
    [0.15922271, 0.0051449332, -0.012543578],
])

# Wakayama case coordinates for the headerless 13th_inc_deg raster.
WAKAYAMA_LAT = 33.65 - np.arange(3423) * 0.000278
WAKAYAMA_LON = 135.1 + np.arange(3353) * 0.000278
WAKAYAMA_REGION = np.array([
    [135.39, 32.80], [135.92, 32.92], [135.74, 33.52],
    [135.21, 33.41], [135.39, 32.80],
])


def coordinate_axis(values, name):
    axis = np.asarray(values, dtype=float)
    if axis.ndim != 1 or not axis.size or not np.isfinite(axis).all():
        raise ValueError(f"{name} must be a nonempty finite 1-D coordinate axis")
    delta = np.diff(axis)
    if not (np.all(delta > 0) or np.all(delta < 0)):
        raise ValueError(f"{name} must be strictly monotonic")
    return axis


def nearest_axis_indices(axis, query):
    # argmin keeps the first index on ties, as in MATLAB, even on descending axes.
    indices = np.abs(query[:, None] - axis).argmin(axis=1)
    half_spacing = np.median(np.abs(np.diff(axis))) / 2 if axis.size > 1 else np.inf
    inside = (query >= axis.min() - half_spacing) & (query <= axis.max() + half_spacing)
    return indices, inside


def aggregate_incidence(incidence, sar_lat, sar_lon, lat, lon):
    """Average finite SAR angles in (0, 90) assigned to each MSM cell."""
    if incidence.shape != (sar_lat.size, sar_lon.size):
        raise ValueError("Incidence raster shape does not match the SAR coordinate axes")
    row, inside_row = nearest_axis_indices(lat, sar_lat)
    col, inside_col = nearest_axis_indices(lon, sar_lon)
    shape = (lat.size, lon.size)
    sums = np.zeros(lat.size * lon.size)
    counts = np.zeros(sums.size, dtype=np.int64)
    for start in range(0, sar_lat.size, 256):
        rows = slice(start, start + 256)
        angles = incidence[rows]
        valid = (np.isfinite(angles) & (angles > 0) & (angles < 90)
                 & inside_row[rows, None] & inside_col[None, :])
        cell = (row[rows, None] * lon.size + col[None, :])[valid]
        sums += np.bincount(cell, weights=angles[valid], minlength=sums.size)
        counts += np.bincount(cell, minlength=counts.size)
    mean = np.full(sums.shape, np.nan)
    np.divide(sums, counts, out=mean, where=counts > 0)
    return mean.reshape(shape), counts.reshape(shape)


def isoguchi_shimada_2009(speed, incidence_deg, phi_deg):
    """Evaluate the supplied MATLAB GMF equations on in-range inputs."""
    x = (incidence_deg - 30) / 15
    constant, linear, quadratic = COEFFICIENTS.T[:, :, None]
    terms = constant + linear * x + quadratic * x**2
    a0, a1, a2, a3, a1_base, a1_slope, b0, b1, b2, b3, b4 = terms
    w = 10 * np.log10(speed)
    angle = np.deg2rad(phi_deg)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        A0 = 10 ** ((a0 + a1*w + a2*w**2 + a3*w**3) / 10)
        A1 = a1_base + a1_slope * speed
        A2 = (b0 + b1*speed + b2*speed**2) / (1 + np.exp(b3 + b4*speed))
        sigma0 = A0 * (1 + A1*np.cos(angle) + A2*np.cos(2*angle))
    sigma0 = np.where(np.isfinite(sigma0) & (sigma0 > 0), sigma0, np.nan)
    return sigma0, 10 * np.log10(sigma0), A0, A1, A2


def calculate(wind_path, incidence_path=None, radar_azimuth=None, *, sar_grid=False, direct=None, polarization="both"):
    source = str(wind_path.resolve()) if direct is None else direct["wind_source"]
    data_context = np.load(wind_path, allow_pickle=False) if direct is None else nullcontext(direct)
    with data_context as data:
        lat = coordinate_axis(data["source_lat"], "source_lat")
        lon = coordinate_axis(data["source_lon"], "source_lon")
        sar_lat = coordinate_axis(data["lat"], "lat")
        sar_lon = coordinate_axis(data["lon"], "lon")
        speed = np.asarray(data["source_speed"], dtype=float)
        relative_azimuth = np.asarray(data["relative_azimuth_deg"], dtype=float)
        rr_metadata = {key: data[key] for key in ("tau_eff_s", "wavelength_m")
                       if key in data}
        source_radar = float(data["radar_azimuth_deg"].item())
        if incidence_path is None:
            raster = data["incidence_deg_map"]
            incidence_source = "NPZ incidence_deg_map" if direct is None else "Near/far range-angle gradient"
            incidence_mode = str(data["incidence_mode"].item()) if "incidence_mode" in data else "unspecified"
        else:
            if direct is None and (
                sar_lat.shape != WAKAYAMA_LAT.shape or sar_lon.shape != WAKAYAMA_LON.shape
                or not np.allclose(sar_lat, WAKAYAMA_LAT, rtol=0, atol=1e-7)
                or not np.allclose(sar_lon, WAKAYAMA_LON, rtol=0, atol=1e-7)
            ):
                raise ValueError("--incidence-raw requires the Wakayama SAR grid specified in case13th_config.json")
            expected_bytes = 4 * sar_lat.size * sar_lon.size
            if incidence_path.stat().st_size != expected_bytes:
                raise ValueError(f"Expected exactly {expected_bytes} bytes in {incidence_path}")
            raster = np.fromfile(incidence_path, dtype=">f4").reshape(sar_lat.size, sar_lon.size)
            incidence_source = str(incidence_path.resolve())
            incidence_mode = "SAR raw big-endian float32"

    shape = (lat.size, lon.size)
    if speed.shape != shape or relative_azimuth.shape != shape:
        raise ValueError("source_speed and relative_azimuth_deg must match (source_lat, source_lon)")
    radar = source_radar if radar_azimuth is None else radar_azimuth
    if not np.isfinite([source_radar, radar]).all():
        raise ValueError("Radar azimuth must be finite")

    incidence, counts = aggregate_incidence(raster, sar_lat, sar_lon, lat, lon)
    # NPZ stores wrap_180(source radar azimuth - downwind direction).
    wind_to = (source_radar - relative_azimuth) % 360
    wind_from = (wind_to + 180) % 360
    phi = (wind_from - radar) % 360
    u = speed * np.sin(np.deg2rad(wind_to))
    v = speed * np.cos(np.deg2rad(wind_to))
    valid = ((speed > 0) & (speed < 20) & (incidence > 17) & (incidence < 43)
             & np.isfinite(phi))
    names = ("hh_sigma0", "hh_sigma0_db", "A0_map", "A1_map", "A2_map")
    result = {name: np.full(shape, np.nan) for name in names}
    values = isoguchi_shimada_2009(speed[valid], incidence[valid], phi[valid])
    for name, value in zip(names, values):
        result[name][valid] = value
    result.update(
        lat=lat, lon=lon, speed=speed, U=u, V=v, wind_dir_to=wind_to,
        wind_dir_from=wind_from, incidence_deg_map=incidence, count_msm=counts,
        phi=phi, valid_mask=np.isfinite(result["hh_sigma0"]), gmf_domain_mask=valid,
        radar_azimuth_deg=radar, wind_source=source,
        incidence_source=incidence_source, incidence_mode=incidence_mode,
        sar_extent_deg=[sar_lon.min(), sar_lon.max(), sar_lat.min(), sar_lat.max()],
    )
    if sar_grid:
        return project_to_sar(result, raster, sar_lat, sar_lon, rr_metadata, polarization)
    return result


def project_to_sar(msm, raster, sar_lat, sar_lon, rr_metadata, polarization):
    """Evaluate HH at each SAR incidence using the nearest native MSM wind."""
    from bragg_nrcs import RadarParams, bragg_polarization_factor

    radar = RadarParams(wavelength=float(rr_metadata.get("wavelength_m", 0.23)))
    def polarization_ratio(angle):
        g_hh = bragg_polarization_factor(angle, "HH", radar)
        g_vv = bragg_polarization_factor(angle, "VV", radar)
        return np.abs(g_vv / g_hh)**2

    row, inside_row = nearest_axis_indices(msm["lat"], sar_lat)
    col, inside_col = nearest_axis_indices(msm["lon"], sar_lon)
    shape = raster.shape
    hh = np.full(shape, np.nan, dtype=np.float32)
    vv = np.full(shape, np.nan, dtype=np.float32) if polarization != "hh" else None
    incidence = np.full(shape, np.nan, dtype=np.float32)
    for start in range(0, sar_lat.size, 128):
        rows = slice(start, start + 128)
        index = np.ix_(row[rows], col)
        speed, phi = msm["speed"][index], msm["phi"][index]
        theta = raster[rows]
        usable = (
            inside_row[rows, None] & inside_col[None, :]
            & (theta > 17) & (theta < 43)
            & (speed > 0) & (speed < 20) & np.isfinite(phi)
        )
        angle = theta[usable].astype(float)
        hh_linear = isoguchi_shimada_2009(speed[usable], angle, phi[usable])[0]
        hh[rows][usable] = hh_linear
        if vv is not None:
            vv[rows][usable] = hh_linear * polarization_ratio(angle)
        incidence[rows][usable] = angle

    valid = np.isfinite(hh) & (hh > 0)
    if vv is not None:
        valid &= np.isfinite(vv) & (vv > 0)
    if not valid.any():
        raise ValueError("No valid NRCS pixels on the SAR grid")
    near, far = float(np.nanmin(incidence)), float(np.nanmax(incidence))
    source = {
        f"source_{key}": msm[key]
        for key in ("lat", "lon", "speed", "count_msm", "hh_sigma0", "valid_mask")
    }
    fields = {}
    if polarization != "vv":
        fields.update(hh_sigma0=hh, hh_sigma0_db=10 * np.log10(hh))
    else:
        source.pop("source_hh_sigma0")
    if vv is not None:
        source_valid = msm["valid_mask"]
        source_vv = np.full(msm["speed"].shape, np.nan)
        source_vv[source_valid] = (
            msm["hh_sigma0"][source_valid]
            * polarization_ratio(msm["incidence_deg_map"][source_valid])
        )
        fields.update(source_vv_sigma0=source_vv, vv_sigma0=vv, vv_sigma0_db=10 * np.log10(vv))
    return dict(
        **rr_metadata, **source, **fields, lat=sar_lat, lon=sar_lon,
        wind_input="gmf_msm",
        valid_mask=valid, source_incidence_deg=msm["incidence_deg_map"],
        incidence_deg_map=incidence, incidence_deg=(near + far) / 2,
        incidence_bins_deg=np.linspace(near, far, 5) if far > near else [near],
        incidence_mode="sar-pixel" if far > near else "constant",
        radar_azimuth_deg=msm["radar_azimuth_deg"], wind_source=msm["wind_source"],
        incidence_source=msm["incidence_source"], incidence_source_mode=msm["incidence_mode"],
        nrcs_model="isoguchi_shimada_2009_hh_bragg_vv",
        bragg_relative_permittivity=radar.relative_permittivity,
    )


def save_csv(path, result):
    lon, lat = np.meshgrid(result["lon"], result["lat"])
    keys = ("speed", "wind_dir_from", "incidence_deg_map", "phi",
            "hh_sigma0_db", "count_msm", "valid_mask")
    rows = [lon, lat, *(result[key] for key in keys)]
    # MATLAB exports in column-major order.
    np.savetxt(path, np.column_stack([array.ravel(order="F") for array in rows]),
               delimiter=",", comments="", fmt=["%.10g"] * 7 + ["%d", "%d"],
               header="Longitude,Latitude,WindSpeed,WindDirectionFrom,IncidenceAngle,"
                      "RelativeWindDirection,HH_NRCS_dB,IncidencePixelCount,Valid")


def save_plots(out_dir, result, wakayama):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lon, lat = result["lon"], result["lat"]
    west, east, south, north = result["sar_extent_deg"]
    layers = [
        ("01_MSM_wind", "speed", "MSM 10-m wind", "Wind speed [m/s]", "jet", (0, 15)),
        ("02_incidence_angle", "incidence_deg_map", "MSM-cell mean incidence angle",
         "Incidence angle [deg]", "turbo", None),
        ("04_GMF_HH_NRCS", "hh_sigma0_db", "Isoguchi & Shimada (2009) HH GMF",
         "HH NRCS [dB]", "turbo", (-25, 10)),
    ]
    for filename, key, title, label, cmap, limits in layers:
        fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
        style = dict(vmin=limits[0], vmax=limits[1]) if limits else {}
        mesh = ax.pcolormesh(lon, lat, result[key], shading="nearest", cmap=cmap, **style)
        fig.colorbar(mesh, ax=ax, label=label)
        if key == "speed":
            sample = np.s_[::2, ::2]
            speed = result["speed"][sample]
            safe_speed = np.where(speed > 0, speed, np.nan)
            ax.quiver(lon[::2], lat[::2], result["U"][sample] / safe_speed,
                      result["V"][sample] / safe_speed, pivot="mid", width=0.003)
        if wakayama:
            ax.plot(*WAKAYAMA_REGION.T, color="red", linewidth=1.5)
        ax.set(xlim=(west, east), ylim=(south, north), aspect="equal",
               xlabel="Longitude [deg]", ylabel="Latitude [deg]", title=title)
        ax.grid(alpha=0.25)
        fig.savefig(out_dir / f"{filename}.png", dpi=200)
        plt.close(fig)


def read_netcdf_inputs(args):
    import xarray as xr
    from recompute_and_interpolate_nrcs_from_netcdf import (
        as_time0_2d, open_single_var, range_incidence_grid, source_slices, target_grid,
    )

    lat, lon = target_grid(args.nw_lat, args.nw_lon, args.nlat, args.nlon, args.dlat, args.dlon)
    radar = args.radar_azimuth
    u_ds, u_key = open_single_var(args.u, "u")
    with u_ds:
        v_ds, v_key = open_single_var(args.v, "v")
        with v_ds:
            u, v = xr.align(as_time0_2d(u_ds[u_key]), as_time0_2d(v_ds[v_key]), join="exact")
            full_lat, full_lon = u["latitude"].values, u["longitude"].values
            rows, cols = source_slices(full_lat, full_lon, lat, lon)
            u_values = u.values[rows, cols].astype(float)
            v_values = v.values[rows, cols].astype(float)
    downwind = np.rad2deg(np.arctan2(u_values, v_values)) % 360
    data = dict(
        source_lat=full_lat[rows], source_lon=full_lon[cols], lat=lat, lon=lon,
        source_speed=np.hypot(u_values, v_values),
        relative_azimuth_deg=(radar - downwind + 180) % 360 - 180,
        radar_azimuth_deg=np.asarray(radar),
        wind_source=f"{args.u.resolve()} | {args.v.resolve()}",
        tau_eff_s=args.tau_eff, wavelength_m=args.wavelength,
    )
    if args.incidence_raw is None:
        data["incidence_deg_map"] = range_incidence_grid(
            lat, lon, near_incidence_deg=args.near_incidence,
            far_incidence_deg=args.far_incidence,
            range_azimuth_deg=radar if args.range_azimuth is None else args.range_azimuth,
            reference_lat=lat, reference_lon=lon,
        )
        data["incidence_mode"] = np.asarray("range-azimuth")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wind_npz", type=Path, nargs="?", help="Existing nrcs_hires_*.npz")
    parser.add_argument("--u", type=Path, help="MSM U-component NetCDF")
    parser.add_argument("--v", type=Path, help="MSM V-component NetCDF")
    parser.add_argument("--nw-lat", type=float, default=33.65)
    parser.add_argument("--nw-lon", type=float, default=135.10)
    parser.add_argument("--nlat", type=int, default=3423)
    parser.add_argument("--nlon", type=int, default=3353)
    parser.add_argument("--dlat", type=float, default=0.000278)
    parser.add_argument("--dlon", type=float, default=0.000278)
    parser.add_argument("--near-incidence", type=float)
    parser.add_argument("--far-incidence", type=float)
    parser.add_argument("--range-azimuth", type=float, help="Near-to-far azimuth; defaults to radar azimuth")
    parser.add_argument("--wavelength", type=float, default=0.23, help="NetCDF mode radar wavelength [m]")
    parser.add_argument("--tau-eff", type=float, default=25.0,
                        help="NetCDF mode RR conversion time [s], stored as metadata")
    parser.add_argument("--geotiff-prefix", type=Path,
                        help="Write SAR-grid NRCS GeoTIFFs named PREFIX_FIELD.tif")
    parser.add_argument("--out-prefix", type=Path, help="SAR output path without the .npz suffix")
    parser.add_argument("--incidence-raw", type=Path,
                        help="Headerless big-endian float32 raster; in NPZ mode requires the Wakayama grid")
    parser.add_argument("--radar-azimuth", type=float,
                        help="GMF radar azimuth [deg]. Default: input NPZ value or 255.8 in NetCDF mode")
    parser.add_argument("--out-dir", type=Path, default=Path("output_gmf"))
    parser.add_argument("--no-plots", action="store_true", help="Save only NPZ and CSV")
    parser.add_argument("--polarization", choices=("hh", "vv", "both"), default="both",
                        help="SAR-grid model outputs; defaults to both HH and VV")
    parser.add_argument("--sar-grid", action="store_true",
                        help="Write a full-resolution HH/VV model NPZ for the SAR comparison scripts")
    parser.add_argument("--bragg-src", type=Path, default=(
        Path.home() / "Documents/Codex/Ocean-Rain-LSAR/python/src"
    ), help="Directory containing the existing bragg_nrcs.py implementation")
    args = parser.parse_args()
    netcdf_mode = args.wind_npz is None
    if netcdf_mode:
        if args.u is None or args.v is None:
            parser.error("Supply both --u and --v, or one input NPZ")
        if args.radar_azimuth is None:
            args.radar_azimuth = 255.8
        angles = (args.near_incidence, args.far_incidence)
        if args.incidence_raw is None:
            if None in angles or not 0 < angles[0] < angles[1] < 90:
                parser.error("Supply --incidence-raw or 0 < --near-incidence < --far-incidence < 90")
        elif any(angle is not None for angle in angles):
            parser.error("Use either --incidence-raw or the near/far incidence options")
        if min(args.nlat, args.nlon) < 1 or not (
            np.isfinite([args.nw_lat, args.nw_lon, args.dlat, args.dlon]).all()
            and args.dlat > 0 and args.dlon > 0
        ):
            parser.error("The SAR grid dimensions and spacings must be positive and coordinates finite")
        if not (np.isfinite([args.wavelength, args.tau_eff]).all()
                and args.wavelength > 0 and args.tau_eff > 0):
            parser.error("--wavelength and --tau-eff must be finite and positive")
        if args.range_azimuth is not None and not np.isfinite(args.range_azimuth):
            parser.error("--range-azimuth must be finite")
    elif args.u is not None or args.v is not None:
        parser.error("Choose either input NPZ or --u and --v")

    if args.polarization != "both" and not args.sar_grid:
        parser.error("--polarization requires --sar-grid")
    if args.geotiff_prefix is not None and not args.sar_grid:
        parser.error("--geotiff-prefix requires --sar-grid")
    if args.out_prefix is not None and not args.sar_grid:
        parser.error("--out-prefix requires --sar-grid")
    if args.sar_grid:
        filename = "nrcs_hires_gmf.npz" if netcdf_mode else args.wind_npz.name
        path = (args.out_dir / filename if args.out_prefix is None
                else args.out_prefix.with_suffix(".npz"))
        if not netcdf_mode and path.resolve() == args.wind_npz.resolve():
            parser.error("Choose a different path from the input NPZ")
    if args.sar_grid or netcdf_mode:
        sys.path.insert(0, str(args.bragg_src))
    if netcdf_mode or args.geotiff_prefix is not None:
        sys.path.insert(0, str(args.bragg_src.parent / "scripts"))
    try:
        direct = read_netcdf_inputs(args) if netcdf_mode else None
        result = calculate(args.wind_npz, args.incidence_raw, args.radar_azimuth,
                           sar_grid=args.sar_grid, direct=direct, polarization=args.polarization)
    except (ImportError, OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    output_dir = path.parent if args.sar_grid else args.out_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.sar_grid:
        with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
            staged = Path(temporary) / path.name
            np.savez_compressed(staged, **result)
            staged.replace(path)
        if args.geotiff_prefix is not None:
            from write_nrcs_geotiff import write_geotiffs

            keys = ("hh_sigma0", "hh_sigma0_db", "vv_sigma0", "vv_sigma0_db")
            fields = {key: result[key] for key in keys if key in result}
            for filename in write_geotiffs(args.geotiff_prefix, result["lat"], result["lon"], fields):
                print(f"GeoTIFF: {filename}")
        print(f"Incidence: {result['incidence_source']} ({result['incidence_source_mode']})")
        print(f"Valid SAR pixels: {np.count_nonzero(result['valid_mask'])}")
        print(f"Output: {path.resolve()}")
        return
    np.savez_compressed(args.out_dir / "GMF_HH_results.npz", **result)
    save_csv(args.out_dir / "GMF_HH_results.csv", result)
    if not args.no_plots:
        wakayama_extent = [WAKAYAMA_LON.min(), WAKAYAMA_LON.max(),
                           WAKAYAMA_LAT.min(), WAKAYAMA_LAT.max()]
        wakayama = np.allclose(result["sar_extent_deg"], wakayama_extent, rtol=0, atol=1e-7)
        save_plots(args.out_dir, result, wakayama)
    print(f"Incidence: {result['incidence_source']} ({result['incidence_mode']})")
    print(f"MSM grid: {result['speed'].shape}; "
          f"incidence cells: {np.count_nonzero(result['count_msm'])}; "
          f"valid HH NRCS cells: {np.count_nonzero(result['valid_mask'])}")
    print(f"Output: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
