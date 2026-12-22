from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np
import yaml


@cache
def physics():
    return yaml.safe_load(Path(__file__).with_name("physics.yaml").read_text())


def _set(array, index, values):
    """Write values only where they differ (bit-for-bit no-op when equal)."""
    values = np.asarray(values, dtype=array.dtype)
    if not np.array_equal(array[index], values):
        array[index] = values


def apply(model, *, balls, cushions):
    p = physics()
    if abs(float(model.opt.timestep)-float(p["timestep"])) > 1e-12:
        raise RuntimeError(f"billiards physics timestep {p['timestep']} != model timestep {model.opt.timestep}: "
                           "the engine fixes the physics step (MujocoEngine)")
    b = p["ball"]
    for g in balls:
        _set(model.geom_solref, g, b["solref"])
        _set(model.geom_solimp, (g, slice(0, 2)), b["solimp"])
    c = p["cushion"]
    for g in cushions:
        _set(model.geom_solref, g, [c["timeconst"], c["zeta"]])
        _set(model.geom_friction, g, [c["mu"], 0.005, c["rolling"]])
        _set(model.geom_solimp, (g, slice(0, 2)), c["solimp"])
