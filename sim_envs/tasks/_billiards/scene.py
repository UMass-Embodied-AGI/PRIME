"""Billiards layouts and poses.

A seed selects ``seed % n`` among the n fixed layouts of the task's level in layouts.json. The layout id reaches the
layout entrypoint and the logic as the instruction value ``layout_id``.
"""
from __future__ import annotations

from functools import cache
import json
import math
from pathlib import Path

from scipy.spatial.transform import Rotation

from . import geometry as G

TABLE_ROLE = "pool_table"

# Pocket names (table frame, see geometry.POCKET_HOLES) -> words in the robot base frame. The table's +X runs along
# base +y and its +Y along base -x (TABLE_YAW = +90 deg), so table -Y is the far (+x) side.
POCKET_WORDS = {
    "cpn": "the far-left corner pocket (the corner at larger base x and larger base y)",
    "cnn": "the far-right corner pocket (the corner at larger base x and smaller base y)",
    "cpp": "the near-left corner pocket (the corner at smaller base x and larger base y)",
    "cnp": "the near-right corner pocket (the corner at smaller base x and smaller base y)",
    "sn": "the far side pocket (the pocket in the middle of the long cushion farther from the robot)",
    "sp": "the near side pocket (the pocket in the middle of the long cushion nearer the robot)",
}


@cache
def all_layouts():
    return json.loads(Path(__file__).with_name("layouts.json").read_text())


def layout_by_id(layout_id):
    for layout in all_layouts():
        if layout["id"] == layout_id:
            return layout
    raise KeyError(layout_id)


def table_to_base(xy):
    c, s = math.cos(G.TABLE_YAW), math.sin(G.TABLE_YAW)
    x, y = xy
    return (G.TABLE_POSITION[0]+c*x-s*y, G.TABLE_POSITION[1]+s*x+c*y)


def base_to_table(xy):
    c, s = math.cos(G.TABLE_YAW), math.sin(G.TABLE_YAW)
    dx, dy = xy[0]-G.TABLE_POSITION[0], xy[1]-G.TABLE_POSITION[1]
    return (c*dx+s*dy, -s*dx+c*dy)


def _instruction_values(level, seed):
    layouts = [layout for layout in all_layouts() if layout["level"] == level]
    layout = layouts[seed % len(layouts)]
    return {"layout_id": layout["id"], "pocket": POCKET_WORDS[layout["pocket"]]}


def select_level1(seed):
    return _instruction_values(1, seed)


def select_level2(seed):
    return _instruction_values(2, seed)


def select_level3(seed):
    return _instruction_values(3, seed)


def select_narrow(seed):
    return _instruction_values("narrow", seed)


def sample_layout(task):
    layout = layout_by_id(task.instruction_values["layout_id"])
    table_z = float(task.environment.table_surface_pose[2])
    x, y, z, w = Rotation.from_euler("z", G.TABLE_YAW).as_quat()
    poses = {TABLE_ROLE: (*G.TABLE_POSITION, table_z, float(w), float(x), float(y), float(z))}
    bed = table_z+G.BED_HEIGHT
    balls = {"cue_ball": layout["balls"]["cue"], "target_ball": layout["balls"]["target"]}
    for i, xy in enumerate(layout["balls"]["obstacles"], 1):
        balls[f"obstacle_{i}"] = xy
    for role, xy in balls.items():
        bx, by = table_to_base(xy)
        poses[role] = (bx, by, bed, 1.0, 0.0, 0.0, 0.0)
    return poses
