"""Select the observation channels and matching NRCS model fields."""
from pathlib import Path


def observation_paths(vv, hh):
    if vv is None and hh is None:
        return Path("210907_VV.mli.eqa"), Path("210907_HH.mli.eqa")
    return vv, hh


def model_fields(model, kind, active):
    if kind == "auto":
        use_transient = all(
            f"{pol}_sigma0_transient" in model.files
            for pol, enabled in zip(("vv", "hh"), active) if enabled
        )
        kind = "transient" if use_transient else "equilibrium"
    suffix = "_transient" if kind == "transient" else ""
    keys = tuple(
        f"{pol}_sigma0{suffix}" if enabled else ""
        for pol, enabled in zip(("vv", "hh"), active)
    )
    for key in keys:
        if key and key not in model.files:
            raise KeyError(f"{key} is not present in the model NPZ")
    return keys, kind
