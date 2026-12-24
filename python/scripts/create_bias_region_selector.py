#!/usr/bin/env python3
"""Create an inline HTML tool for selecting a bias-correction region."""

from __future__ import annotations

import argparse
import base64
import html
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent  # python/scripts
PYTHON_DIR = SCRIPT_DIR.parent               # python
REPO_ROOT = PYTHON_DIR.parent                # Ocean-Rain-by-LSAR

DEFAULT_VIS_DIR = REPO_ROOT / "outputs" / "vis"

from uuid import uuid4

import numpy as np
from scipy.io import loadmat

from plot_observed_over_corrected_model_db_vv_hh import uniform_incidence_adjustment

def block_mean(a: np.ndarray, block: int) -> np.ndarray:
    nr = a.shape[0] // block * block
    nc = a.shape[1] // block * block
    x = a[:nr, :nc].reshape(nr // block, block, nc // block, block)
    count = np.isfinite(x).sum(axis=(1, 3))
    total = np.nansum(x, axis=(1, 3))
    out = np.full(count.shape, np.nan, dtype=np.float32)
    np.divide(total, count, out=out, where=count > 0)
    return out


def block_nanmean(a: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray]:
    nr = a.shape[0] // block * block
    nc = a.shape[1] // block * block
    x = a[:nr, :nc].reshape(nr // block, block, nc // block, block)
    finite = np.isfinite(x)
    count = finite.sum(axis=(1, 3)).astype(np.float32)
    total = np.nansum(x, axis=(1, 3), dtype=np.float64)
    out = np.full(count.shape, np.nan, dtype=np.float32)
    np.divide(total, count, out=out, where=count > 0)
    return out, count


def block_coords(values: np.ndarray, block: int) -> np.ndarray:
    n = values.size // block * block
    return values[:n].reshape(n // block, block).mean(axis=1)


def read_float32(path: Path, shape: tuple[int, int], endian: str) -> np.ndarray:
    dtype = {"big": ">f4", "little": "<f4", "native": "f4"}[endian]
    arr = np.fromfile(path, dtype=dtype)
    expected = shape[0] * shape[1]
    if arr.size != expected:
        raise ValueError(f"{path} has {arr.size} float32 values; expected {expected}")
    return arr.reshape(shape)


def positive_sigma0(a: np.ndarray) -> np.ndarray:
    out = np.asarray(a, dtype=np.float32).copy()
    out[(out <= 0.0) | ~np.isfinite(out)] = np.nan
    return out


def b64_bytes(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def js_string_chunks(text: str, chunk_size: int = 12000) -> str:
    chunks = [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]
    return " +\n    ".join(f'"{chunk}"' for chunk in chunks)


def encode_log_ratio(obs: np.ndarray, model: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, float, float, int]:
    valid = np.isfinite(obs) & np.isfinite(model) & (obs > 0) & (model > 0) & mask
    log_ratio = np.full(obs.shape, np.nan, dtype=np.float32)
    log_ratio[valid] = np.log10(obs[valid] / model[valid])
    finite = np.isfinite(log_ratio)
    vmin = float(np.nanmin(log_ratio[finite]))
    vmax = float(np.nanmax(log_ratio[finite]))
    code = np.full(obs.shape, 65535, dtype="<u2")
    if np.isclose(vmin, vmax):
        code[finite] = 32767
    else:
        scaled = np.rint((log_ratio[finite] - vmin) / (vmax - vmin) * 65534.0)
        code[finite] = np.clip(scaled, 0, 65534).astype("<u2")
    return code, vmin, vmax, int(finite.sum())


def encode_log_value(values: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, float, float]:
    valid = np.isfinite(values) & (values > 0) & mask
    log_value = np.full(values.shape, np.nan, dtype=np.float32)
    log_value[valid] = np.log10(values[valid])
    finite = np.isfinite(log_value)
    vmin = float(np.nanmin(log_value[finite]))
    vmax = float(np.nanmax(log_value[finite]))
    code = np.full(values.shape, 65535, dtype="<u2")
    if np.isclose(vmin, vmax):
        code[finite] = 32767
    else:
        scaled = np.rint((log_value[finite] - vmin) / (vmax - vmin) * 65534.0)
        code[finite] = np.clip(scaled, 0, 65534).astype("<u2")
    return code, vmin, vmax


def encode_optional_log_value(
    values: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, float, float]:
    valid = np.isfinite(values) & (values > 0) & mask
    if not np.any(valid):
        return np.full(values.shape, 65535, dtype="<u2"), 0.0, 0.0
    return encode_log_value(values, mask)


def encode_display(model_vv: np.ndarray) -> tuple[np.ndarray, float, float]:
    finite = np.isfinite(model_vv) & (model_vv > 0)
    log_v = np.full(model_vv.shape, np.nan, dtype=np.float32)
    log_v[finite] = np.log10(model_vv[finite])
    lo, hi = np.nanpercentile(log_v[finite], [2.0, 98.0])
    code = np.full(model_vv.shape, 255, dtype=np.uint8)
    if np.isclose(lo, hi):
        code[finite] = 127
    else:
        scaled = np.rint((log_v[finite] - lo) / (hi - lo) * 254.0)
        code[finite] = np.clip(scaled, 0, 254).astype(np.uint8)
    return code, float(lo), float(hi)


def model_keys(model: object) -> set[str]:
    if isinstance(model, np.lib.npyio.NpzFile):
        return set(model.files)
    return {key for key in vars(model) if not key.startswith("_")}


def model_get(model: object, key: str) -> object:
    if isinstance(model, np.lib.npyio.NpzFile):
        return model[key]
    return getattr(model, key)


def model_has(model: object, key: str) -> bool:
    return key in model_keys(model)


def load_model_mat(path: Path) -> object:
    loaded = loadmat(path, squeeze_me=True, struct_as_record=False)
    if "result" in loaded:
        return loaded["result"]
    if "comparison" in loaded:
        return loaded["comparison"]

    class SimpleStruct:
        pass

    out = SimpleStruct()
    for key, value in loaded.items():
        if not key.startswith("__"):
            setattr(out, key, value)
    return out


def choose_model_fields(model: object, model_kind: str) -> tuple[str, str, str]:
    if model_kind == "auto":
        model_kind = "transient" if model_has(model, "vv_sigma0_transient") else "equilibrium"
    if model_kind == "transient":
        vv_key = "vv_sigma0_transient"
        hh_key = "hh_sigma0_transient"
        label = "transient sigma0"
    elif model_kind == "equilibrium":
        vv_key = "vv_sigma0"
        hh_key = "hh_sigma0"
        label = "equilibrium sigma0"
    else:
        raise ValueError("model_kind must be auto, equilibrium, or transient")
    for key in (vv_key, hh_key):
        if not model_has(model, key):
            raise KeyError(f"{key} is not present in the model file")
    return vv_key, hh_key, label


def scalar_string(value: object) -> str:
    arr = np.asarray(value)
    if arr.shape == ():
        return str(arr.item())
    return str(value)


def wind_input_from_model(model: object, requested: str) -> str:
    requested = requested.lower()
    stored = "unknown"
    if model_has(model, "wind_input"):
        stored = scalar_string(model_get(model, "wind_input")).lower()
    elif model_has(model, "model_wind_input"):
        stored = scalar_string(model_get(model, "model_wind_input")).lower()
    if requested == "auto":
        return stored
    if stored != "unknown" and stored != requested:
        raise ValueError(
            f"--wind-input={requested} conflicts with wind_input={stored!r} stored in the model. "
            "Regenerate or select the matching model file."
        )
    return requested


def wind_input_label(wind_input: str) -> str:
    labels = {
        "gmf_msm": "GMF",
        "cp06_eq6": "CP06 Eq.6",
        "yurovskaya_a2": "Yurovskaya A2",
        "unknown": "unknown wind input",
    }
    return labels.get(wind_input.lower(), wind_input)


def load_model(args: argparse.Namespace) -> object:
    if args.input_format == "raw_mat":
        return load_model_mat(args.model_mat)
    return np.load(args.model_npz)


def build_comparison_from_raw(args: argparse.Namespace, model: object) -> dict[str, object]:
    block = int(args.block)
    if block < 1:
        raise ValueError("block must be a positive integer")
    lat = np.asarray(model_get(model, "lat"), dtype=np.float64).ravel()
    lon = np.asarray(model_get(model, "lon"), dtype=np.float64).ravel()
    shape = (lat.size, lon.size)
    obs_vv = positive_sigma0(read_float32(args.obs_vv, shape, args.endian))
    obs_hh = positive_sigma0(read_float32(args.obs_hh, shape, args.endian))
    obs_vv_mean, obs_vv_count = block_nanmean(obs_vv, block)
    obs_hh_mean, obs_hh_count = block_nanmean(obs_hh, block)
    return {
        "observed_lat": block_coords(lat, block).astype(np.float64),
        "observed_lon": block_coords(lon, block).astype(np.float64),
        "model_lat": lat,
        "model_lon": lon,
        "block": np.asarray(block),
        "observed_vv_mean": obs_vv_mean,
        "observed_hh_mean": obs_hh_mean,
        "observed_vv_count": obs_vv_count,
        "observed_hh_count": obs_hh_count,
        "observed_domain_mask": np.isfinite(obs_vv_mean) & np.isfinite(obs_hh_mean),
        "endian": args.endian,
        "model": str(args.model_mat if args.input_format == "raw_mat" else args.model_npz),
        "model_wind_input": wind_input_from_model(model, args.wind_input),
    }


def load_comparison(args: argparse.Namespace, model: object) -> dict[str, object]:
    if args.input_format == "comparison_npz":
        obs = np.load(args.comparison_npz)
        return {key: obs[key] for key in obs.files}
    return build_comparison_from_raw(args, model)


def make_html(args: argparse.Namespace) -> str:
    model = load_model(args)
    obs = load_comparison(args, model)
    if args.save_comparison_npz and args.input_format != "comparison_npz":
        save_path = Path(args.save_comparison_npz)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_path, **obs)
    block = int(np.asarray(obs["block"]).item())
    vv_key, hh_key, model_label = choose_model_fields(model, args.model_kind)
    wind_input = wind_input_from_model(model, args.wind_input)
    if "model_wind_input" in obs:
        comparison_wind_input = scalar_string(obs["model_wind_input"]).lower()
        if comparison_wind_input not in ("unknown", wind_input):
            raise ValueError(
                f"Comparison wind_input={comparison_wind_input!r} does not match model "
                f"wind_input={wind_input!r}. Regenerate the comparison NPZ."
            )
    wind_label = wind_input_label(wind_input)

    model_vv = block_mean(np.asarray(model_get(model, vv_key), dtype=np.float32), block)
    model_hh = block_mean(np.asarray(model_get(model, hh_key), dtype=np.float32), block)
    resolved_model_kind = "transient" if vv_key == "vv_sigma0_transient" else "equilibrium"
    incidence_native_shape = np.asarray(model_get(model, vv_key)).shape
    incidence_block = np.full(model_vv.shape, np.nan, dtype=np.float32)
    vv_incidence_response = np.full(model_vv.shape, np.nan, dtype=np.float32)
    hh_incidence_response = np.full(model_hh.shape, np.nan, dtype=np.float32)
    incidence_available = isinstance(model, np.lib.npyio.NpzFile) and model_has(
        model, "incidence_deg_map"
    )
    if incidence_available:
        incidence_native = np.asarray(model_get(model, "incidence_deg_map"), dtype=np.float32)
        if incidence_native.shape != incidence_native_shape:
            raise ValueError(
                f"incidence_deg_map shape {incidence_native.shape} does not match model "
                f"shape {incidence_native_shape}"
            )
        incidence_block = block_mean(incidence_native, block)
        # GMF stores pixel-specific NRCS but has no CP06 reference-response LUT.
        if wind_input != "gmf_msm":
            model_lat_native = np.asarray(model_get(model, "lat"), dtype=float).ravel()
            model_lon_native = np.asarray(model_get(model, "lon"), dtype=float).ravel()
            vv_response_native, hh_response_native, _ = uniform_incidence_adjustment(
                model,
                resolved_model_kind,
                model_lat_native,
                model_lon_native,
                None,
            )
            vv_incidence_response = block_mean(vv_response_native, block)
            hh_incidence_response = block_mean(hh_response_native, block)
    domain_mask = obs["observed_domain_mask"].astype(bool)
    expected_shape = np.asarray(obs["observed_vv_mean"]).shape
    shapes = {
        "observed HH": np.asarray(obs["observed_hh_mean"]).shape,
        "observed mask": domain_mask.shape,
        "model VV after block mean": model_vv.shape,
        "model HH after block mean": model_hh.shape,
        "incidence after block mean": incidence_block.shape,
        "VV incidence response after block mean": vv_incidence_response.shape,
        "HH incidence response after block mean": hh_incidence_response.shape,
    }
    mismatched = {name: shape for name, shape in shapes.items() if shape != expected_shape}
    if mismatched:
        details = ", ".join(f"{name}={shape}" for name, shape in mismatched.items())
        raise ValueError(f"Comparison/model grid mismatch: observed VV={expected_shape}, {details}")

    vv_code, vv_min, vv_max, vv_n = encode_log_ratio(obs["observed_vv_mean"], model_vv, domain_mask)
    hh_code, hh_min, hh_max, hh_n = encode_log_ratio(obs["observed_hh_mean"], model_hh, domain_mask)
    vv_obs_code, vv_obs_min, vv_obs_max = encode_log_value(obs["observed_vv_mean"], domain_mask)
    vv_model_code, vv_model_min, vv_model_max = encode_log_value(model_vv, domain_mask)
    hh_obs_code, hh_obs_min, hh_obs_max = encode_log_value(obs["observed_hh_mean"], domain_mask)
    hh_model_code, hh_model_min, hh_model_max = encode_log_value(model_hh, domain_mask)
    incidence_code, incidence_min, incidence_max = encode_optional_log_value(
        incidence_block, domain_mask
    )
    vv_response_code, vv_response_min, vv_response_max = encode_optional_log_value(
        vv_incidence_response, domain_mask
    )
    hh_response_code, hh_response_min, hh_response_max = encode_optional_log_value(
        hh_incidence_response, domain_mask
    )
    display_code, display_min, display_max = encode_display(model_vv)
    mask_bits = np.packbits(domain_mask.ravel().astype(np.uint8))

    lat = obs["observed_lat"].astype(np.float64)
    lon = obs["observed_lon"].astype(np.float64)
    h, w = vv_code.shape
    mask_rows, mask_cols = np.where(domain_mask)
    if mask_rows.size:
        bbox_i0 = int(mask_rows.min())
        bbox_i1 = int(mask_rows.max())
        bbox_j0 = int(mask_cols.min())
        bbox_j1 = int(mask_cols.max())
    else:
        bbox_i0 = bbox_i1 = bbox_j0 = bbox_j1 = -1
    tau_eff = float(np.asarray(model_get(model, "tau_eff_s")).item()) if model_has(model, "tau_eff_s") else 0.0
    title = f"Bias Region Selector: Observed / {wind_label} Model ({model_label}, tau={tau_eff:g} s)"
    instance_id = f"bias-selector-{uuid4().hex[:12]}"
    canvas_id = f"{instance_id}-map"
    clear_id = f"{instance_id}-clear"
    stats_id = f"{instance_id}-stats"
    copy_id = f"{instance_id}-copy"

    return f"""<div id="{instance_id}" lang="en">
<style>
#{instance_id} {{
  font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  color: #172026;
  background: #f6f8fa;
  border: 1px solid #d8dee4;
  border-radius: 8px;
  padding: 14px;
  max-width: 1120px;
}}
#{instance_id} .layout {{
  display: grid;
  grid-template-columns: minmax(320px, 1fr) 300px;
  gap: 14px;
  align-items: start;
}}
#{instance_id} canvas {{
  width: 100%;
  aspect-ratio: {w} / {h};
  display: block;
  background: #101820;
  border: 1px solid #9aa4ad;
  border-radius: 6px;
  touch-action: none;
}}
#{instance_id} h3 {{
  margin: 0 0 10px;
  font-size: 17px;
}}
#{instance_id} .panel {{
  background: #fff;
  border: 1px solid #d8dee4;
  border-radius: 8px;
  padding: 12px;
}}
#{instance_id} .hint {{
  color: #57606a;
  font-size: 13px;
  line-height: 1.45;
  margin: 8px 0 0;
}}
#{instance_id} dl {{
  display: grid;
  grid-template-columns: 110px 1fr;
  gap: 7px 10px;
  margin: 10px 0 0;
  font-size: 13px;
}}
#{instance_id} dt {{
  color: #57606a;
}}
#{instance_id} dd {{
  margin: 0;
  font-variant-numeric: tabular-nums;
}}
#{instance_id} button {{
  border: 1px solid #8c959f;
  background: #f6f8fa;
  border-radius: 6px;
  padding: 7px 10px;
  cursor: pointer;
}}
#{instance_id} textarea {{
  box-sizing: border-box;
  width: 100%;
  height: 76px;
  margin-top: 10px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 12px;
}}
@media (max-width: 760px) {{
  #{instance_id} .layout {{ grid-template-columns: 1fr; }}
}}
</style>
<h3>{html.escape(title)}</h3>
<div class="layout">
  <div>
    <canvas id="{canvas_id}" width="{w}" height="{h}" aria-label="Modeled VV NRCS map"></canvas>
    <p class="hint">Correction factor: median of observed-to-modeled ratios in the selected region ({block} x {block} pixel averages).</p>
  </div>
  <div class="panel">
    <button id="{clear_id}" type="button">Clear selection</button>
    <dl id="{stats_id}"></dl>
    <textarea id="{copy_id}" readonly></textarea>
    <p class="hint">Background: modeled VV ({block} x {block} pixel averages). White outline: observation coverage.</p>
  </div>
</div>
<script>
(() => {{
  const W = {w}, H = {h};
  const lon0 = {float(lon[0])}, lon1 = {float(lon[-1])};
  const lat0 = {float(lat[0])}, lat1 = {float(lat[-1])};
  const obsBox = {{i0: {bbox_i0}, i1: {bbox_i1}, j0: {bbox_j0}, j1: {bbox_j1}}};
  const vvMin = {vv_min:.12g}, vvMax = {vv_max:.12g};
  const hhMin = {hh_min:.12g}, hhMax = {hh_max:.12g};
  const vvObsMin = {vv_obs_min:.12g}, vvObsMax = {vv_obs_max:.12g};
  const vvModelMin = {vv_model_min:.12g}, vvModelMax = {vv_model_max:.12g};
  const hhObsMin = {hh_obs_min:.12g}, hhObsMax = {hh_obs_max:.12g};
  const hhModelMin = {hh_model_min:.12g}, hhModelMax = {hh_model_max:.12g};
  const incidenceMin = {incidence_min:.12g}, incidenceMax = {incidence_max:.12g};
  const vvResponseMin = {vv_response_min:.12g}, vvResponseMax = {vv_response_max:.12g};
  const hhResponseMin = {hh_response_min:.12g}, hhResponseMax = {hh_response_max:.12g};
  const displayMin = {display_min:.12g}, displayMax = {display_max:.12g};
  const initialCounts = {{vv: {vv_n}, hh: {hh_n}}};
  const b64 = {{
    vv: {js_string_chunks(b64_bytes(vv_code))},
    hh: {js_string_chunks(b64_bytes(hh_code))},
    vvObs: {js_string_chunks(b64_bytes(vv_obs_code))},
    vvModel: {js_string_chunks(b64_bytes(vv_model_code))},
    hhObs: {js_string_chunks(b64_bytes(hh_obs_code))},
    hhModel: {js_string_chunks(b64_bytes(hh_model_code))},
    incidence: {js_string_chunks(b64_bytes(incidence_code))},
    vvResponse: {js_string_chunks(b64_bytes(vv_response_code))},
    hhResponse: {js_string_chunks(b64_bytes(hh_response_code))},
    display: {js_string_chunks(b64_bytes(display_code))},
    mask: {js_string_chunks(b64_bytes(mask_bits))}
  }};

  function decodeBytes(s) {{
    const bin = atob(s);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }}
  const display = decodeBytes(b64.display);
  const maskPacked = decodeBytes(b64.mask);
  const lazyArrays = {{}};
  function valueArray(name) {{
    if (!lazyArrays[name]) lazyArrays[name] = new Uint16Array(decodeBytes(b64[name]).buffer);
    return lazyArrays[name];
  }}

  function maskAt(idx) {{
    return ((maskPacked[idx >> 3] >> (7 - (idx & 7))) & 1) === 1;
  }}
  function palette(t) {{
    t = Math.max(0, Math.min(1, t));
    const stops = [
      [27, 45, 72], [39, 104, 116], [70, 150, 107],
      [160, 184, 92], [238, 205, 89], [251, 245, 183]
    ];
    const x = t * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(x));
    const f = x - i;
    const a = stops[i], b = stops[i + 1];
    return [
      Math.round(a[0] + (b[0] - a[0]) * f),
      Math.round(a[1] + (b[1] - a[1]) * f),
      Math.round(a[2] + (b[2] - a[2]) * f)
    ];
  }}
  function decodeFactor(code, vmin, vmax) {{
    if (code === 65535) return NaN;
    if (vmin === vmax) return Math.pow(10, vmin);
    return Math.pow(10, vmin + code / 65534 * (vmax - vmin));
  }}
  function median(values) {{
    if (!values.length) return NaN;
    values.sort((a, b) => a - b);
    const mid = Math.floor(values.length / 2);
    return values.length % 2 ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
  }}
  function fmt(x, digits = 5) {{
    return Number.isFinite(x) ? x.toPrecision(digits) : "NaN";
  }}
  function dB(x) {{
    return Number.isFinite(x) && x > 0 ? 10 * Math.log10(x) : NaN;
  }}
  function gridLon(j) {{
    return lon0 + (lon1 - lon0) * j / (W - 1);
  }}
  function gridLat(i) {{
    return lat0 + (lat1 - lat0) * i / (H - 1);
  }}

  const canvas = document.getElementById("{canvas_id}");
  const ctx = canvas.getContext("2d");
  const stats = document.getElementById("{stats_id}");
  const copyText = document.getElementById("{copy_id}");
  let selection = null;
  let dragging = false;
  let anchor = null;

  const base = document.createElement("canvas");
  base.width = W;
  base.height = H;
  const bctx = base.getContext("2d");
  const image = bctx.createImageData(W, H);
  for (let idx = 0; idx < W * H; idx++) {{
    const p = idx * 4;
    if (display[idx] === 255) {{
      image.data[p] = 248; image.data[p + 1] = 249; image.data[p + 2] = 250; image.data[p + 3] = 255;
    }} else {{
      const rgb = palette(display[idx] / 254);
      image.data[p] = rgb[0]; image.data[p + 1] = rgb[1]; image.data[p + 2] = rgb[2]; image.data[p + 3] = 255;
    }}
  }}
  bctx.putImageData(image, 0, 0);
  bctx.save();
  bctx.fillStyle = "rgba(255,255,255,0.96)";
  for (let i = 1; i < H - 1; i++) {{
    for (let j = 1; j < W - 1; j++) {{
      const idx = i * W + j;
      if (!maskAt(idx)) continue;
      if (!maskAt(idx - 1) || !maskAt(idx + 1) || !maskAt(idx - W) || !maskAt(idx + W)) {{
        for (const off of [0, 1, -1, W, -W]) {{
          const pidx = idx + off;
          if (pidx >= 0 && pidx < W * H) bctx.fillRect(pidx % W, Math.floor(pidx / W), 1, 1);
        }}
      }}
    }}
  }}
  if (obsBox.i0 >= 0) {{
    bctx.strokeStyle = "rgba(0,0,0,0.9)";
    bctx.lineWidth = 3;
    bctx.strokeRect(obsBox.j0 + 0.5, obsBox.i0 + 0.5, obsBox.j1 - obsBox.j0, obsBox.i1 - obsBox.i0);
    bctx.strokeStyle = "rgba(255,255,255,1)";
    bctx.lineWidth = 1;
    bctx.strokeRect(obsBox.j0 + 0.5, obsBox.i0 + 0.5, obsBox.j1 - obsBox.j0, obsBox.i1 - obsBox.i0);
  }}
  bctx.restore();

  function draw() {{
    ctx.clearRect(0, 0, W, H);
    ctx.drawImage(base, 0, 0);
    if (selection) {{
      const x = Math.min(selection.x0, selection.x1);
      const y = Math.min(selection.y0, selection.y1);
      const ww = Math.abs(selection.x1 - selection.x0);
      const hh = Math.abs(selection.y1 - selection.y0);
      ctx.save();
      ctx.fillStyle = "rgba(255,255,255,0.13)";
      ctx.strokeStyle = "rgba(0,0,0,0.85)";
      ctx.lineWidth = 3;
      ctx.fillRect(x, y, ww, hh);
      ctx.strokeRect(x + 0.5, y + 0.5, ww, hh);
      ctx.strokeStyle = "rgba(255,255,255,0.98)";
      ctx.lineWidth = 1;
      ctx.strokeRect(x + 0.5, y + 0.5, ww, hh);
      ctx.restore();
    }}
  }}

  function canvasPoint(ev) {{
    const r = canvas.getBoundingClientRect();
    return {{
      x: Math.max(0, Math.min(W - 1, (ev.clientX - r.left) / r.width * W)),
      y: Math.max(0, Math.min(H - 1, (ev.clientY - r.top) / r.height * H))
    }};
  }}
  function summarize(sel) {{
    if (!sel) {{
      stats.innerHTML = `
        <dt>Selection</dt><dd>None</dd>
        <dt>Total valid cells</dt><dd>VV ${{initialCounts.vv.toLocaleString()}} / HH ${{initialCounts.hh.toLocaleString()}}</dd>
        <dt>Display range</dt><dd>log10(VV) ${{displayMin.toFixed(3)}} ... ${{displayMax.toFixed(3)}}</dd>`;
      copyText.value = "";
      return;
    }}
    let j0 = Math.floor(Math.min(sel.x0, sel.x1));
    let j1 = Math.ceil(Math.max(sel.x0, sel.x1));
    let i0 = Math.floor(Math.min(sel.y0, sel.y1));
    let i1 = Math.ceil(Math.max(sel.y0, sel.y1));
    j0 = Math.max(0, Math.min(W - 1, j0)); j1 = Math.max(0, Math.min(W - 1, j1));
    i0 = Math.max(0, Math.min(H - 1, i0)); i1 = Math.max(0, Math.min(H - 1, i1));
    const vv = [], hh = [];
    const vvObsVals = [], vvModelVals = [], hhObsVals = [], hhModelVals = [];
    const incidenceVals = [], vvResponseVals = [], hhResponseVals = [];
    const vvRatio = valueArray("vv");
    const hhRatio = valueArray("hh");
    const vvObs = valueArray("vvObs");
    const vvModel = valueArray("vvModel");
    const hhObs = valueArray("hhObs");
    const hhModel = valueArray("hhModel");
    const incidence = valueArray("incidence");
    const vvResponse = valueArray("vvResponse");
    const hhResponse = valueArray("hhResponse");
    for (let i = i0; i <= i1; i++) {{
      for (let j = j0; j <= j1; j++) {{
        const idx = i * W + j;
        const fv = decodeFactor(vvRatio[idx], vvMin, vvMax);
        const fh = decodeFactor(hhRatio[idx], hhMin, hhMax);
        if (Number.isFinite(fv)) vv.push(fv);
        if (Number.isFinite(fh)) hh.push(fh);
        const ovv = decodeFactor(vvObs[idx], vvObsMin, vvObsMax);
        const mvv = decodeFactor(vvModel[idx], vvModelMin, vvModelMax);
        const ohh = decodeFactor(hhObs[idx], hhObsMin, hhObsMax);
        const mhh = decodeFactor(hhModel[idx], hhModelMin, hhModelMax);
        const inc = decodeFactor(incidence[idx], incidenceMin, incidenceMax);
        const rvv = decodeFactor(vvResponse[idx], vvResponseMin, vvResponseMax);
        const rhh = decodeFactor(hhResponse[idx], hhResponseMin, hhResponseMax);
        if (Number.isFinite(ovv)) vvObsVals.push(ovv);
        if (Number.isFinite(mvv)) vvModelVals.push(mvv);
        if (Number.isFinite(ohh)) hhObsVals.push(ohh);
        if (Number.isFinite(mhh)) hhModelVals.push(mhh);
        if (Number.isFinite(inc)) incidenceVals.push(inc);
        if (Number.isFinite(rvv)) vvResponseVals.push(rvv);
        if (Number.isFinite(rhh)) hhResponseVals.push(rhh);
      }}
    }}
    const vvMed = median(vv);
    const hhMed = median(hh);
    const vvObsMed = median(vvObsVals);
    const vvModelMed = median(vvModelVals);
    const hhObsMed = median(hhObsVals);
    const hhModelMed = median(hhModelVals);
    const incidenceMed = median(incidenceVals);
    const vvResponseMed = median(vvResponseVals);
    const hhResponseMed = median(hhResponseVals);
    const vvUniform = vvModelMed * vvMed;
    const hhUniform = hhModelMed * hhMed;
    const latA = gridLat(i0), latB = gridLat(i1);
    const lonA = gridLon(j0), lonB = gridLon(j1);
    const latMin = Math.min(latA, latB), latMax = Math.max(latA, latB);
    const lonMin = Math.min(lonA, lonB), lonMax = Math.max(lonA, lonB);
    stats.innerHTML = `
      <dt>Grid bounds</dt><dd>row ${{i0}}-${{i1}}, col ${{j0}}-${{j1}}</dd>
      <dt>Latitude range</dt><dd>${{latMin.toFixed(6)}} ... ${{latMax.toFixed(6)}}</dd>
      <dt>Longitude range</dt><dd>${{lonMin.toFixed(6)}} ... ${{lonMax.toFixed(6)}}</dd>
      <dt>Valid cells</dt><dd>VV ${{vv.length.toLocaleString()}} / HH ${{hh.length.toLocaleString()}}</dd>
      <dt>VV factor</dt><dd>${{fmt(vvMed)}} (${{fmt(dB(vvMed), 4)}} dB)</dd>
      <dt>HH factor</dt><dd>${{fmt(hhMed)}} (${{fmt(dB(hhMed), 4)}} dB)</dd>
      <dt>VV uniform value</dt><dd>${{fmt(vvUniform)}}</dd>
      <dt>HH uniform value</dt><dd>${{fmt(hhUniform)}}</dd>
      <dt>Median incidence</dt><dd>${{fmt(incidenceMed)}} deg</dd>
      <dt>VV ref. response</dt><dd>${{fmt(vvResponseMed)}}</dd>
      <dt>HH ref. response</dt><dd>${{fmt(hhResponseMed)}}</dd>`;
    copyText.value =
      `lat_min=${{latMin.toFixed(8)}} lat_max=${{latMax.toFixed(8)}} ` +
      `lon_min=${{lonMin.toFixed(8)}} lon_max=${{lonMax.toFixed(8)}}\\n` +
      `# 1) spatially varying multiplicative correction: model_corrected = model * factor\\n` +
      `vv_factor=${{fmt(vvMed, 8)}} vv_offset_db=${{fmt(dB(vvMed), 8)}}\\n` +
      `hh_factor=${{fmt(hhMed, 8)}} hh_offset_db=${{fmt(dB(hhMed), 8)}}\\n` +
      `# 2) spatially uniform corrected model: model_uniform = median(model) * factor\\n` +
      `vv_model_median=${{fmt(vvModelMed, 8)}} vv_observed_median=${{fmt(vvObsMed, 8)}} vv_uniform_sigma0=${{fmt(vvUniform, 8)}}\\n` +
      `hh_model_median=${{fmt(hhModelMed, 8)}} hh_observed_median=${{fmt(hhObsMed, 8)}} hh_uniform_sigma0=${{fmt(hhUniform, 8)}}\\n` +
      `incidence_median_deg=${{fmt(incidenceMed, 8)}}\\n` +
      `vv_incidence_response_median=${{fmt(vvResponseMed, 8)}}\\n` +
      `hh_incidence_response_median=${{fmt(hhResponseMed, 8)}}\\n` +
      `vv_count=${{vv.length}} hh_count=${{hh.length}}`;
  }}
  canvas.addEventListener("pointerdown", ev => {{
    canvas.setPointerCapture(ev.pointerId);
    const p = canvasPoint(ev);
    dragging = true;
    anchor = p;
    selection = {{x0: p.x, y0: p.y, x1: p.x, y1: p.y}};
    summarize(selection);
    draw();
  }});
  canvas.addEventListener("pointermove", ev => {{
    if (!dragging) return;
    const p = canvasPoint(ev);
    selection = {{x0: anchor.x, y0: anchor.y, x1: p.x, y1: p.y}};
    summarize(selection);
    draw();
  }});
  canvas.addEventListener("pointerup", ev => {{
    dragging = false;
    const p = canvasPoint(ev);
    selection = {{x0: anchor.x, y0: anchor.y, x1: p.x, y1: p.y}};
    summarize(selection);
    draw();
  }});
  document.getElementById("{clear_id}").addEventListener("click", () => {{
    selection = null;
    summarize(null);
    draw();
  }});
  summarize(null);
  draw();
}})();
</script>
</div>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-format",
        choices=("raw_npz", "raw_mat", "comparison_npz"),
        default="raw_npz",
        help=(
            "raw_npz/raw_mat read model plus observed binary files and make block means. "
            "comparison_npz keeps the older precomputed-comparison workflow."
        ),
    )
    parser.add_argument("--obs-vv", type=Path, default=Path("210907_VV.mli.eqa"))
    parser.add_argument("--obs-hh", type=Path, default=Path("210907_HH.mli.eqa"))
    parser.add_argument("--endian", choices=("big", "little", "native"), default="big")
    parser.add_argument("--block", type=int, default=10)
    parser.add_argument(
        "--comparison-npz",
        default="outputs/observed_block10_model_cp06_native_vv_hh_linear_outline.npz",
    )
    parser.add_argument(
        "--model-npz",
        default="outputs/nrcs_hires_kyushu210907_cp06_inc365_tau25_twosided.npz",
    )
    parser.add_argument(
        "--model-mat",
        type=Path,
        default=Path("outputs/nrcs_hires_kyushu210907_cp06_inc365_tau25_twosided.mat"),
    )
    parser.add_argument(
        "--save-comparison-npz",
        type=Path,
        help="Optionally save the internally computed block-mean comparison grids.",
    )
    parser.add_argument(
        "--model-kind",
        choices=("auto", "equilibrium", "transient"),
        default="auto",
        help="Model fields to compare against observations. Auto prefers transient fields when present.",
    )
    parser.add_argument(
        "--wind-input",
        choices=("auto", "yurovskaya_a2", "cp06_eq6"),
        default="auto",
        help="Wind input label to show. Auto reads wind_input from the model file.",
    )
    parser.add_argument(
        "--out",
        default="outputs/bias-region-selector.html",
    )
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(make_html(args), encoding="utf-8")
    print(out)
    print(f"{out.stat().st_size / 1024:.1f} KiB")


if __name__ == "__main__":
    main()
