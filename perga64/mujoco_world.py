"""MuJoCo physics version of the rejoin task (P2, physics-based simulation).

The planar kinematic rover is replaced by a MuJoCo differential-drive robot: a chassis on a free
joint, two driven wheels (radius 5 cm, track 0.32 m) under velocity servos with a torque limit, and a
passive caster ball, all with contact friction on a ground plane. Wheel-ground slip, actuator lag and
the caster's drag are therefore physical rather than modelled. The rover never sees its true pose:
it dead-reckons from wheel-encoder speeds and a gyro (with optional bias/noise from the Realism
factors), so odometry error arises from physics even with ideal sensors. The group is four visual
robots moving with the scenario's group path (they do not collide with the rover). Beacon timing,
delay, outliers and burst loss come from realism.RealisticWorld unchanged.
"""

import os
from math import atan2, cos, sin

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

from .realism import FACTORS, RealisticWorld
from .simulation import DT, MAX_WHEEL_SPEED_MPS, WHEELBASE_M, Pose, WheelCommand, wrap_angle

WHEEL_R = 0.05
SUBSTEPS = 50  # 2 ms physics step
GROUP_OFFSETS = [(0.0, 0.0), (-0.45, 0.35), (-0.45, -0.35), (-0.9, 0.0)]  # leader first, in group frame


def model_xml(friction=1.0, torque=0.6, kv=0.08) -> str:
    half = WHEELBASE_M / 2
    group = "".join(
        f'<body name="g{i}" mocap="true" pos="0 0 0.08">'
        f'<geom type="box" size="0.15 0.11 0.06" rgba="{"0.95 0.55 0.1 1" if i == 0 else "0.25 0.5 0.85 1"}" contype="0" conaffinity="0"/>'
        f'<geom type="cylinder" pos="0 0 0.09" size="0.03 0.03" rgba="0.9 0.9 0.9 1" contype="0" conaffinity="0"/>'
        "</body>" for i in range(len(GROUP_OFFSETS)))
    return f"""
<mujoco model="pergarally">
  <option timestep="{DT / SUBSTEPS}" integrator="implicitfast"/>
  <visual><global offwidth="1280" offheight="720"/><quality shadowsize="2048"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.84 0.86" rgb2="0.74 0.76 0.78" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="40 40" reflectance="0.05"/>
  </asset>
  <worldbody>
    <light pos="0 0 12" dir="0 0 -1" directional="true" diffuse="0.8 0.8 0.8" castshadow="false"/>
    <geom name="floor" type="plane" size="60 60 0.1" material="grid" friction="{friction} 0.005 0.0001"/>
    <body name="rover" pos="0 0 0.06">
      <freejoint/>
      <geom type="box" size="0.17 0.12 0.035" mass="2.5" rgba="0.85 0.15 0.2 1"/>
      <geom type="cylinder" pos="0.05 0 0.06" size="0.035 0.02" mass="0.1" rgba="0.95 0.95 0.95 1"/>
      <site name="imu" pos="0 0 0"/>
      <body name="wl" pos="0 {half} -0.01" quat="0.7071068 -0.7071068 0 0">
        <joint name="jl" type="hinge" axis="0 0 1" damping="0.002"/>
        <geom type="cylinder" size="{WHEEL_R} 0.015" mass="0.15" rgba="0.1 0.1 0.1 1" friction="{friction} 0.005 0.0001" condim="6"/>
      </body>
      <body name="wr" pos="0 {-half} -0.01" quat="0.7071068 -0.7071068 0 0">
        <joint name="jr" type="hinge" axis="0 0 1" damping="0.002"/>
        <geom type="cylinder" size="{WHEEL_R} 0.015" mass="0.15" rgba="0.1 0.1 0.1 1" friction="{friction} 0.005 0.0001" condim="6"/>
      </body>
      <geom name="caster" type="sphere" pos="-0.13 0 -0.035" size="0.025" mass="0.05" friction="0.02 0.001 0.0001" rgba="0.3 0.3 0.3 1"/>
    </body>
    {group}
  </worldbody>
  <actuator>
    <velocity joint="jl" kv="{kv}" forcerange="{-torque} {torque}" ctrlrange="-12 12"/>
    <velocity joint="jr" kv="{kv}" forcerange="{-torque} {torque}" ctrlrange="-12 12"/>
  </actuator>
  <sensor>
    <gyro site="imu" name="gyro"/>
    <jointvel joint="jl" name="encl"/>
    <jointvel joint="jr" name="encr"/>
  </sensor>
</mujoco>"""


_MODEL = None


def get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = mujoco.MjModel.from_xml_string(model_xml())
    return _MODEL


def yaw_of(quat) -> float:
    w, x, y, z = quat
    return atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class MujocoWorld(RealisticWorld):
    """RealisticWorld whose rover motion and odometry come from MuJoCo physics."""

    def __init__(self, scenario, realism, seed: int):
        super().__init__(scenario, realism, seed)
        self.model = get_model()
        self.data = mujoco.MjData(self.model)
        p = scenario.initial_pose
        self.data.qpos[:3] = (p.x_m, p.y_m, 0.06)
        self.data.qpos[3:7] = (cos(p.heading_rad / 2), 0, 0, sin(p.heading_rad / 2))
        mujoco.mj_forward(self.model, self.data)
        for _ in range(100):  # settle on the ground
            mujoco.mj_step(self.model, self.data)
        self.true_pose = self._read_true()
        self.est_pose = scenario.initial_pose
        self._place_group()
        self.slip_log = []

    def _read_true(self) -> Pose:
        q = self.data.qpos
        return Pose(float(q[0]), float(q[1]), yaw_of(q[3:7]))

    def _place_group(self):
        t = self.tick
        gx, gy = self.scenario.group_position(t)
        hx, hy = self.scenario.group_position(t + 2)
        if abs(hx - gx) + abs(hy - gy) < 1e-6:
            h = getattr(self, "_group_heading", 0.0)
        else:
            h = atan2(hy - gy, hx - gx)
        self._group_heading = h
        for i, (ox, oy) in enumerate(GROUP_OFFSETS):
            self.data.mocap_pos[i] = (gx + ox * cos(h) - oy * sin(h), gy + ox * sin(h) + oy * cos(h), 0.08)
            self.data.mocap_quat[i] = (cos(h / 2), 0, 0, sin(h / 2))

    def step(self, command: WheelCommand) -> WheelCommand:
        if self.done:
            raise RuntimeError("episode already ended")
        left = max(-MAX_WHEEL_SPEED_MPS, min(MAX_WHEEL_SPEED_MPS, command.left_mps))
        right = max(-MAX_WHEEL_SPEED_MPS, min(MAX_WHEEL_SPEED_MPS, command.right_mps))
        # wheel hinge axes point outward-left for both wheels after the -90 deg rotation about x
        self.data.ctrl[:] = (left / WHEEL_R, right / WHEEL_R)
        enc = np.zeros(2); gyro = 0.0
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
            enc += self.data.sensor("encl").data[0], self.data.sensor("encr").data[0]
            gyro += self.data.sensor("gyro").data[2]
        enc /= SUBSTEPS; gyro /= SUBSTEPS
        self.true_pose = self._read_true()
        vl, vr = enc * WHEEL_R
        if self.realism.drift:
            vl, vr = vl * self.scale_l, vr * self.scale_r
            gyro = gyro + self.gyro_bias + self._rng.gauss(0, self.realism.gyro_noise_std)
        speed = (vl + vr) / 2
        heading = self.est_pose.heading_rad + gyro * DT / 2
        self.est_pose = Pose(self.est_pose.x_m + speed * DT * cos(heading),
                             self.est_pose.y_m + speed * DT * sin(heading),
                             wrap_angle(self.est_pose.heading_rad + gyro * DT))
        self.yaw_rate_rad_s = gyro
        self.tick += 1
        self._place_group()
        return WheelCommand(left, right)


def world(row, offset, factor):
    from . import baselines
    return MujocoWorld(baselines.scenario(row, offset), FACTORS[factor], row["seed"] * 31 + offset)
