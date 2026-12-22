import math


def model_feedback(payload, tool_name, arguments, observation):
    """``payload``: ToolResult.to_dict() without execution counters and observation."""
    if tool_name == 'wait':
        return _wait(payload, arguments)
    if tool_name == 'finish':
        return _finish(payload, arguments)
    if tool_name == 'python_exec':
        return _python(payload)
    if tool_name in ('close_gripper', 'release_gripper', 'set_gripper'):
        return _gripper(payload, tool_name, observation)
    return payload


def _wait(payload, arguments):
    details, reason = payload['details'], payload['reason']
    parameters = details.get('parameters', {})
    seconds = parameters.get('seconds', arguments.get('seconds'))
    shown = {'parameters': {'seconds': seconds} if seconds is not None else {},
             'waited_seconds': details.get('waited_seconds', 0 if reason == 'invalid_tool_call' else None)}
    if not payload['ok']:
        messages = {'wall_time_budget': 'Waiting ended because the episode wall-time budget was exhausted.',
                    'control_step_budget': 'Waiting ended because the environment execution budget was exhausted.',
                    'task_terminated': 'The environment terminated before waiting completed.',
                    'tool_runtime_error': 'An internal error interrupted waiting.'}
        shown['error'] = (details.get('error', 'Invalid wait parameters.') if reason == 'invalid_tool_call'
                          else messages.get(reason, 'Waiting did not complete.'))
    return {'ok': payload['ok'], 'reason': reason, 'details': shown}


def _finish(payload, arguments):
    details = payload['details']
    requested = details.get('parameters', {}).get('reason', arguments.get('reason', details.get('reason')))
    shown = {'parameters': {'reason': requested} if requested is not None else {}}
    if not payload['ok']:
        shown['error'] = details.get('error', 'The request to end the episode failed.')
    return {'ok': payload['ok'], 'reason': payload['reason'], 'details': shown}


def _python(payload):
    details, reason = payload['details'], payload['reason']
    shown = {}
    # After a worker or host failure stderr holds internal logs, not the model code's output.
    if reason in ('completed', 'python_error'):
        for stream in ('stdout', 'stderr'):
            if details.get(stream):
                shown[stream] = details[stream]
            flag = stream + '_truncated'
            if details.get(flag):
                shown[flag] = True
    if not payload['ok']:
        messages = {
            'python_timeout': ('Python execution exceeded its time limit and was stopped. Python was restarted: '
                               'variables, imports and functions from earlier calls are gone; files persist.'),
            'python_worker_error': 'The Python worker stopped before returning a result.',
            'tool_runtime_error': 'An internal error interrupted Python execution.',
        }
        if reason in ('python_error', 'invalid_tool_call'):
            shown['error'] = details.get('error', 'Python execution failed.' if reason == 'python_error'
                                         else 'Invalid Python execution parameters.')
        else:
            shown['error'] = messages.get(reason, 'Python execution did not complete.')
    for key in ('actions', 'stopped_by'):
        if details.get(key):
            shown[key] = details[key]
    if details.get('analysis_images'):
        shown['analysis_images'] = details['analysis_images']
    return {'ok': payload['ok'], 'reason': reason, 'details': shown}


def _gripper(payload, tool_name, observation):
    details = payload['details']
    width = observation.get('data', {}).get('robot', {}).get('joint_position', {}).get('gripper_width')
    valid = (not isinstance(width, bool) and isinstance(width, (int, float))
             and math.isfinite(width) and width >= 0)
    shown = {'measured_gripper_width_m': width if valid else None}
    if 'gripper_control_mode' in details:
        shown['gripper_control_mode'] = details['gripper_control_mode']
    if 'error' in details:
        shown['error'] = details['error']
    if payload['ok'] and valid:
        if tool_name == 'close_gripper':
            closed = details.get('closed_gripper_width_m', 0.0)
            shown.update(closure_state='empty_closed' if width <= closed + .001 else 'not_fully_closed',
                         measured_gripper_width_m=width)
        else:
            target = details.get('target_gripper_width_m')
            if isinstance(target, (int, float)) and not isinstance(target, bool) and math.isfinite(target):
                # The epsilon keeps binary roundoff from moving the 1 mm boundary.
                reached = abs(width - target) <= .001 + 1e-12
                key, state = (('release_state', 'fully_released') if tool_name == 'release_gripper'
                              else ('set_state', 'fully_set'))
                shown[key] = state if reached else 'not_' + state
    return {'ok': payload['ok'], 'reason': payload['reason'], 'details': shown}
