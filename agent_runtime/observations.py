"""What the model sees each turn: robot state and camera images, nothing task-private."""
from __future__ import annotations

import base64
import io

from .protocol import Observation, jsonable


def encode_rgb(frame):
    from PIL import Image
    stream = io.BytesIO()
    Image.fromarray(frame).save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def model_image(data_url: str, size: list[int]) -> str:
    from PIL import Image
    if not data_url.startswith("data:image/"):
        raise ValueError("Expected an image data URL")
    with Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1]))) as source:
        image = source.convert("RGB")
        if image.size == (size[1], size[0]):
            return data_url
        image = image.resize((size[1], size[0]), Image.Resampling.LANCZOS)
        output = io.BytesIO()
        image.save(output, format="PNG")
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")


def _with_commands(state, targets):
    measured = state['joint_position']
    state['commanded_joint_position'] = targets
    state['joint_position_error'] = {n: value - measured[n] for n, value in targets.items()}


def observe(session, cameras):
    raw = session.raw_observation
    robot = session.robot
    arms = getattr(robot, 'arms', None)
    if arms:
        # every arm's state under robots; robot is the default arm's, whichever arm is acting now
        data = {"robots": {side: jsonable(robot.state(arm=side)) for side in arms}}
        for side, state in data['robots'].items():
            _with_commands(state, robot.commanded_targets(side, session.interface))
        data['robot'] = dict(data['robots'][robot.default_arm])
    else:
        data = {"robot": jsonable(robot.state())}
        _with_commands(data['robot'], dict(session.interface.targets))
    data['robot']['observation_images'] = {}
    images = {}
    for name in cameras:
        if name == "agentview":
            if "rgb" not in raw:
                continue
            frame = raw['rgb']
        elif name == "wrist":
            frame = robot.render_camera(name)
        else:
            frame = session.env.render(camera=name)
        images[name] = encode_rgb(frame)
        data['robot']['observation_images'][name] = {'width': frame.shape[1], 'height': frame.shape[0]}
    return Observation(data, images, session.control_steps, session.control_steps * session.control_dt,
                       session.status)
