"""Billiards success/failure.

The shot is the first continuous run of control steps in which the robot touches the cue ball and after which the
cue ball has moved more than SHOT_MOVE_M; touching the cue ball again after that is a second strike. Once every ball
is still for STABLE_SECONDS (pocketed balls count as still), success requires the target ball in the instructed
pocket, the cue ball not pocketed and every obstacle within OBSTACLE_TOLERANCE_M of its start. Every failure ends
the episode at once; running out of turns is left to the runtime.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from . import geometry as G
from . import physics
from .scene import TABLE_ROLE, base_to_table, layout_by_id

# Every cushion collision geom of the table asset (role-prefixed in the scene): the straight cushions and both jaws
# of every pocket.
CUSHION_GEOMS = ("cushion_ypos_a", "cushion_ypos_b", "cushion_yneg_a", "cushion_yneg_b", "cushion_xpos",
                 "cushion_xneg")+tuple(f"cushion_jaw_{n}_{k}" for n in G.POCKET_HOLES for k in (0, 1))
SHOT_MOVE_M = 0.002
STILL_SPEED_M_S = 0.005
OBSTACLE_TOLERANCE_M = 0.01
STABLE_SECONDS = 0.2


class BilliardsLogic:
    def reset(self, context):
        layout = layout_by_id(context.instruction_values["layout_id"])
        self.required_pocket = layout["pocket"]
        self.balls = [r for r in context.roles if r.endswith("_ball") or r.startswith("obstacle_")]
        self.obstacles = [r for r in self.balls if r.startswith("obstacle_")]
        model = context.engine.model

        def geom(name):
            return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)

        cushions = [geom(f"{TABLE_ROLE}__{g}") for g in CUSHION_GEOMS]
        balls = [geom(f"{role}__ball") for role in self.balls]
        if min(cushions+balls) < 0:
            raise KeyError("billiards geoms not found in the compiled model")
        physics.apply(model, balls=balls, cushions=cushions)
        # Consecutive still control steps that span STABLE_SECONDS.
        self.stable_steps = max(1, math.ceil(STABLE_SECONDS/context.control_dt - 1e-9))
        self.start = {r: self._position(context, r) for r in self.balls}
        self.pocket = {r: None for r in self.balls}
        self.status = "pending"
        self._segment_open = False
        self._shot = False
        self._still = 0
        self._last_step = -1

    def _position(self, context, role):
        """Ball centre: the asset origin is the ball's lowest point at rest, so rotate the centre offset by the
        current orientation."""
        pose = np.asarray(context.engine.entity_pose(context.roles[role].entity), dtype=float)
        w, x, y, z = pose[3:7]
        rotation = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                             [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                             [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
        return pose[:3]+rotation@np.array([0.0, 0.0, G.BALL_RADIUS])

    def _pocket_of(self, context, position):
        """The pocket a ball centre (base frame = world frame here) has dropped through, "off_table" when it is below
        the bed elsewhere, None while it is above."""
        table_z = context.engine.entity_pose(context.roles[TABLE_ROLE].entity)[2]
        if float(position[2]-table_z) > G.POCKET_REGION_TOP:
            return None
        x, y = base_to_table((position[0], position[1]))
        for name, (x0, x1, y0, y1) in G.POCKET_HOLES.items():
            if x0 <= x <= x1 and y0 <= y <= y1:
                return name
        return "off_table"

    def _fail(self):
        if self.status == "pending":
            self.status = "failure"

    def update(self, context):
        """Advance the judgement to the current control step (once per step; success and terminated call it too)."""
        if context.step_count == self._last_step:
            return
        self._last_step = context.step_count
        if self.status != "pending":
            return
        engine = context.engine
        robot = context.scene.robot.entity
        positions = {r: self._position(context, r) for r in self.balls}
        for r in self.balls:
            if self.pocket[r] is None:
                self.pocket[r] = self._pocket_of(context, positions[r])
        for r in self.balls:
            if r != "cue_ball" and engine.touched_during_step(robot, context.roles[r].entity):
                return self._fail()
        touching = engine.touched_during_step(robot, context.roles["cue_ball"].entity)  # the paddle is the robot's
        moved = float(np.linalg.norm(positions["cue_ball"]-self.start["cue_ball"])) > SHOT_MOVE_M
        if self._shot:
            if touching:
                return self._fail()
        elif touching:
            self._segment_open = True
        elif self._segment_open:
            self._segment_open = False
            if moved:
                self._shot = True
        for r in self.obstacles:
            if self.pocket[r] is not None or np.linalg.norm(positions[r][:2]-self.start[r][:2]) >= OBSTACLE_TOLERANCE_M:
                return self._fail()
        if self.pocket["cue_ball"] is not None:
            return self._fail()
        target = self.pocket["target_ball"]
        if target is not None and not self._shot and not self._segment_open:
            return self._fail()
        if target is not None and target != "off_table" and target != self.required_pocket:
            return self._fail()
        if not self._shot:
            return
        still = all(self.pocket[r] is not None or
                    np.linalg.norm(engine.entity_velocity(context.roles[r].entity)[0]) <= STILL_SPEED_M_S
                    for r in self.balls)
        self._still = self._still+1 if still else 0
        if self._still < self.stable_steps:
            return
        if target is None or target == "off_table":
            return self._fail()
        self.status = "success"

    def success(self, context):
        self.update(context)
        return self.status == "success"

    def reward(self, context):
        return float(self.success(context))

    def terminated(self, context):
        self.update(context)
        return self.status == "failure"
