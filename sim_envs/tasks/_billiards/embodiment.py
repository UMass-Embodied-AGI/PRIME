"""Embodiment plugin for ``panda_billiards_paddle`` (configs/eval/billiards.json).

The paddle plate is not in cuRobo's Panda sphere model; move_tcp does not check scene collisions."""
from __future__ import annotations

ROBOT_ID = "panda_billiards_paddle"


def _adapter_class():
    from agent_runtime.embodiments import FrankaAdapter

    class PaddlePandaAdapter(FrankaAdapter):
        description = ("Franka Panda with a paddle plate rigidly fixed below the gripper: seven arm joints in radians; "
                       "gripper_width is total parallel-finger opening in metres (0 to 0.08).")
        asset_id = ROBOT_ID

    return PaddlePandaAdapter


def register(registry):
    registry.register(ROBOT_ID, _adapter_class())
