from __future__ import annotations

from dataclasses import MISSING

import mujoco
import numpy as np
import torch
import warp as wp
from isaaclab.actuators import IdealPDActuator, IdealPDActuatorCfg
from isaaclab.utils import configclass
from isaaclab.utils.types import ArticulationActions


@wp.kernel
def _gravity(
    q: wp.array2d(dtype=wp.float32),
    parent: wp.array(dtype=wp.int32),
    body_pos: wp.array(dtype=wp.vec3),
    body_quat: wp.array(dtype=wp.quat),
    body_ipos: wp.array(dtype=wp.vec3),
    joint_dof: wp.array(dtype=wp.int32),
    joint_type: wp.array(dtype=wp.int32),
    joint_axis: wp.array(dtype=wp.vec3),
    joint_anchor: wp.array(dtype=wp.vec3),
    qpos0: wp.array(dtype=wp.float32),
    subtree_mass: wp.array2d(dtype=wp.float32),
    gravity: wp.vec3,
    nbody: int,
    ndof: int,
    xpos: wp.array2d(dtype=wp.vec3),
    xquat: wp.array2d(dtype=wp.quat),
    com: wp.array2d(dtype=wp.vec3),
    axis_world: wp.array2d(dtype=wp.vec3),
    anchor_world: wp.array2d(dtype=wp.vec3),
    output: wp.array2d(dtype=wp.float32),
):
    env = wp.tid()
    xpos[env, 0] = wp.vec3(0.0)
    xquat[env, 0] = wp.quat_identity()
    com[env, 0] = wp.vec3(0.0)
    for b in range(1, nbody):
        p = parent[b]
        position = xpos[env, p] + wp.quat_rotate(xquat[env, p], body_pos[b])
        rotation = xquat[env, p] * body_quat[b]
        if joint_type[b] >= 0:
            dof = joint_dof[b]
            angle = 0.0
            if dof >= 0:
                angle = q[env, dof] - qpos0[b]
            anchor = position + wp.quat_rotate(rotation, joint_anchor[b])
            axis = wp.quat_rotate(rotation, joint_axis[b])
            if joint_type[b] == 3:
                rotation = rotation * wp.quat_from_axis_angle(joint_axis[b], angle)
                position = anchor - wp.quat_rotate(rotation, joint_anchor[b])
            else:
                position = position + axis * angle
            if dof >= 0:
                axis_world[env, dof] = axis
                anchor_world[env, dof] = anchor
        xpos[env, b] = position
        xquat[env, b] = rotation
        com[env, b] = position + wp.quat_rotate(rotation, body_ipos[b])
    for dof in range(ndof):
        lever = wp.vec3(0.0)
        for b in range(nbody):
            lever = lever + subtree_mass[dof, b] * (com[env, b] - anchor_world[env, dof])
        output[env, dof] = -wp.dot(axis_world[env, dof], wp.cross(lever, gravity))


class Gravity:
    def __init__(self, model, ndof, device="cuda:0"):
        if np.any(model.body_jntnum > 1) or not np.all(model.jnt_type[:ndof] == 3):
            raise ValueError("Expected a chain of arm hinges with at most one joint per body.")
        self.ndof, self.nbody, self.device = ndof, model.nbody, device
        self.parent = wp.array(model.body_parentid.astype(np.int32), dtype=wp.int32, device=device)
        self.body_pos = wp.array(model.body_pos, dtype=wp.vec3, device=device)
        self.body_quat = wp.array(model.body_quat[:, [1, 2, 3, 0]], dtype=wp.quat, device=device)
        self.body_ipos = wp.array(model.body_ipos, dtype=wp.vec3, device=device)
        dof = np.full(model.nbody, -1, dtype=np.int32)
        kind = np.full(model.nbody, -1, dtype=np.int32)
        axis = np.zeros((model.nbody, 3))
        anchor = np.zeros_like(axis)
        qpos0 = np.zeros(model.nbody)
        subtree = np.zeros((ndof, model.nbody))
        for j in range(model.njnt):
            b, d = int(model.jnt_bodyid[j]), int(model.jnt_dofadr[j])
            dof[b] = d if d < ndof else -1
            kind[b], axis[b], anchor[b] = model.jnt_type[j], model.jnt_axis[j], model.jnt_pos[j]
            qpos0[b] = model.qpos0[model.jnt_qposadr[j]]
        for b in range(1, model.nbody):
            a = b
            while a > 0:
                if dof[a] >= 0:
                    subtree[dof[a], b] = model.body_mass[b]
                a = int(model.body_parentid[a])
        self.joint_dof = wp.array(dof, dtype=wp.int32, device=device)
        self.joint_type = wp.array(kind, dtype=wp.int32, device=device)
        self.joint_axis = wp.array(axis, dtype=wp.vec3, device=device)
        self.joint_anchor = wp.array(anchor, dtype=wp.vec3, device=device)
        self.qpos0 = wp.array(qpos0, dtype=wp.float32, device=device)
        self.subtree_mass = wp.array(subtree, dtype=wp.float32, device=device)
        self.gravity = wp.vec3(*model.opt.gravity.tolist())
        self._batch = 0

    def __call__(self, q):
        batch = q.shape[0]
        if batch != self._batch:
            self._batch = batch
            self.xpos = wp.empty((batch, self.nbody), dtype=wp.vec3, device=self.device)
            self.xquat = wp.empty((batch, self.nbody), dtype=wp.quat, device=self.device)
            self.com = wp.empty_like(self.xpos)
            self.axis_world = wp.empty((batch, self.ndof), dtype=wp.vec3, device=self.device)
            self.anchor_world = wp.empty_like(self.axis_world)
            self.output = torch.empty((batch, self.ndof), device=q.device, dtype=torch.float32)
        with (
            wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(q.device)))
            if q.is_cuda
            else wp.ScopedDevice("cpu")
        ):
            wp.launch(
                _gravity,
                dim=batch,
                inputs=[
                    wp.from_torch(q),
                    self.parent,
                    self.body_pos,
                    self.body_quat,
                    self.body_ipos,
                    self.joint_dof,
                    self.joint_type,
                    self.joint_axis,
                    self.joint_anchor,
                    self.qpos0,
                    self.subtree_mass,
                    self.gravity,
                    self.nbody,
                    self.ndof,
                    self.xpos,
                    self.xquat,
                    self.com,
                    self.axis_world,
                    self.anchor_world,
                ],
                outputs=[wp.from_torch(self.output)],
                device=self.device,
            )
        return self.output


class YamMotor(IdealPDActuator):
    cfg: YamMotorCfg

    def __init__(self, cfg: YamMotorCfg, joint_names: list[str], *args, **kwargs):
        super().__init__(cfg, joint_names, *args, **kwargs)
        if joint_names != list(cfg.joint_names_expr):
            raise ValueError(
                f"arm joints resolved as {joint_names}, expected {cfg.joint_names_expr} in this order"
            )
        model = mujoco.MjModel.from_xml_path(cfg.gravity_model)
        self.gravity = Gravity(model, len(joint_names), device=self._device)

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        pd = (
            self.stiffness * (control_action.joint_positions - joint_pos) - self.damping * joint_vel
        )
        self.computed_effort = pd + self.cfg.gravity_comp_factor * self.gravity(joint_pos)
        self.applied_effort = self._clip_effort(self.computed_effort, joint_vel)
        control_action.joint_efforts = self.applied_effort
        control_action.joint_positions = None
        control_action.joint_velocities = None
        return control_action


@configclass
class YamMotorCfg(IdealPDActuatorCfg):
    class_type: type = YamMotor

    gravity_model: str = MISSING

    gravity_comp_factor: float = MISSING
