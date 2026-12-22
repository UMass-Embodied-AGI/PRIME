from pathlib import Path

from .history import TRUNCATION_RULE
from .protocol import display_dumps, display_text


def build_prompt(session, tools):
    rules = Path(__file__).with_name("system_prompt.md").read_text(encoding="utf-8")
    rules += "\n\n" + TRUNCATION_RULE
    instruction = session.env.task.instruction()
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("A nonempty task instruction is required")
    config = session.config
    notes = getattr(session.env, "task_notes", None)
    prompt = rules + "\n\n" + display_dumps({
        "task": instruction,
        **({"task_notes": list(notes)} if notes else {}),
        "embodiment": config.embodiment,
        "interface": "tcp_pose",
        "toolset": "code",
        "observation_mode": "rgb",
        "observation_cameras": config.observation_cameras,
        "observation_image_dimensions": {name: {"width": config.image_size[1], "height": config.image_size[0]}
                                         for name in config.observation_cameras},
        "robot_description": session.robot.description,
        "robot_briefing": getattr(session.robot, "briefing", {}),
        "environment_briefing": config.environment_briefing,
        "tool_briefings": {
            "common": tools.common_briefing,
            "per_tool": tools.briefings(),
            "workflow": tools.workflow,
        },
        "control_dt_seconds": session.control_dt,
        "max_control_steps": config.max_control_steps,
        "max_tool_control_steps": config.max_tool_control_steps,
    })
    # Tool definitions are not repeated here: they are the request's tools field.
    return display_text(prompt)
