"""Time-varying TCP pose reference for cuRobo's trajectory optimiser.

Upstream compares against a static goal only, so (seed, time) is flattened into a batch of H=1 queries to reuse its
Warp kernel and analytic gradients. Every time step uses the terminal pose weights. IK keeps the upstream cost.
"""
import torch
from curobo._src.cost.cost_tool_pose import ToolPoseCost
from curobo._src.cost.wp_tool_pose import (
    ToolPoseDistance, create_goalset_pose_distance_kernel_with_constants,
)


class TemporalToolPoseCost(ToolPoseCost):
    def __init__(self, config):
        super().__init__(config)
        self.reference = None
        self._temporal_buffers = {}

    def set_reference(self, reference):
        if reference.horizon < 2 or reference.num_goalset != 1:
            raise ValueError('Temporal reference needs H>1 and one ordered pose per time')
        if reference.tool_frames != self.tool_frames:
            raise ValueError('Temporal reference does not match the configured TCP frames')
        self.reference = reference

    def forward(self, current_tool_poses, goal_tool_poses, idxs_goal=None, **kwargs):
        current, reference = current_tool_poses, self.reference
        if reference is None or current.horizon != reference.horizon or current.horizon == 1:
            return super().forward(current, goal_tool_poses, idxs_goal, **kwargs)
        if current.tool_frames != reference.tool_frames:
            raise ValueError('Current poses do not match the temporal TCP reference')
        b, h, links, _ = current.position.shape
        goals = reference.num_goalset
        if idxs_goal is None:
            idxs_goal = torch.zeros((b, 1), device=current.position.device, dtype=torch.int32)
        indices = idxs_goal.reshape(-1).long()
        p = reference.position.index_select(0, indices).reshape(b*h, links, goals, 3).contiguous()
        q = reference.quaternion.index_select(0, indices).reshape(b*h, links, goals, 4).contiguous()
        key = (b, h, links, goals, current.position.device)
        if key not in self._temporal_buffers:
            def zeros(shape, dtype=current.position.dtype):
                return torch.zeros(shape, device=current.position.device, dtype=dtype)
            self._temporal_buffers[key] = (
                zeros((b*h, 1, 2*links)), zeros((b*h, 1, links)), zeros((b*h, 1, links)),
                zeros((b*h, 1, links, 3)), zeros((b*h, 1, links, 4)),
                zeros((b*h, 1, links), torch.int32),
                torch.arange(b*h, device=current.position.device, dtype=torch.int32).view(-1, 1))
        distance, pd, rd, pg, qg, gi, idx = self._temporal_buffers[key]
        criteria = self._stacked_tool_pose_criteria
        constants = (goals, self.config.rotation_method)
        if self._constants != constants:
            self._constants = constants
            self._warp_kernel = create_goalset_pose_distance_kernel_with_constants(*constants)
        tolerance = torch.zeros_like(criteria.terminal_pose_convergence_tolerance)
        values = ToolPoseDistance.apply(
            current.position.reshape(b*h, 1, links, 3), current.quaternion.reshape(b*h, 1, links, 4),
            p, q, idx, self._weight,
            criteria.terminal_pose_axes_weight_factor, criteria.terminal_pose_axes_weight_factor,
            tolerance, tolerance, criteria.project_distance_to_goal,
            distance, pd, rd, pg, qg, gi, True, self._warp_kernel)
        return (values[0].reshape(b, h, 2*links), values[1].reshape(b, h, links),
                values[2].reshape(b, h, links), values[3].reshape(b, h, links))


def install_temporal_costs(trajopt_solver):
    """Replace a trajectory optimiser's tool_pose cost entries before its first solve; no global patch. The
    reference (set_reference) holds one row per problem of the solver's batch: each optimised trajectory is compared
    with the row of its own problem (idxs_goal)."""
    costs = []
    for rollout in trajopt_solver.core.optimizer_rollouts:
        for name in ('cost_manager', 'metrics_cost_manager'):
            manager = getattr(rollout, name, None)
            original = manager.get_cost('tool_pose') if manager is not None else None
            if original is not None:
                cost = TemporalToolPoseCost(original.config)
                manager.costs['tool_pose'] = cost
                costs.append(cost)
    if not costs:
        raise RuntimeError('cuRobo optimizer has no replaceable tool_pose cost')
    return costs
