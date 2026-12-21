"""Realistic-looking MuJoCo scene for presentation videos (render only, no physics stepping).

Poses come from recorded traces (trace_mujoco.py), which were produced by the physics model in
perga64/mujoco_world.py. This module only changes how the scene looks: a generic four-wheel
skid-steer UGV with LiDAR mast for every robot, grass terrain with a dirt track along the group's
path, trees, rocks and a sky. Wheels spin according to the replayed motion.
"""

import os
from math import atan2, cos, hypot, pi, sin

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(HERE, "textures"); os.makedirs(TEX, exist_ok=True)
WHEEL_R, HALF_TRACK, WHEEL_X = 0.065, 0.165, 0.12
SCALE = 0.72  # visual scale so the formation spacing of the simulation (0.45 m) leaves gaps


def _scaled(xml, k):
    import re
    def f(m):
        return f'{m.group(1)}="' + " ".join(f"{float(v) * k:.4f}" for v in m.group(2).split()) + '"'
    return re.sub(r'\b(size|pos)="([^"]*)"', f, xml)


TEAM = {"leader": "0.93 0.52 0.10 1", "follower": "0.22 0.42 0.72 1", "rover": "0.80 0.12 0.15 1"}


def _texture(name, base, var, speck=None, seed=0, blur=1.2, size=1024):
    path = os.path.join(TEX, name + ".png")
    if os.path.exists(path):
        return path
    rng = np.random.default_rng(seed)
    n = np.zeros((size, size))
    for s, w in ((8, 0.5), (32, 0.3), (128, 0.15), (size, 0.25)):
        small = rng.random((s, s))
        n += w * np.asarray(Image.fromarray((small * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC)) / 255
    n = (n - n.mean()) / n.std()
    img = np.clip(np.array(base)[None, None, :] + n[..., None] * np.array(var)[None, None, :], 0, 255)
    if speck is not None:
        m = rng.random((size, size)) < speck[0]
        img[m] = img[m] * 0.4 + np.array(speck[1]) * 0.6
    im = Image.fromarray(img.astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur))
    im.save(path)
    return path


def vehicle(name, color):
    return _scaled(_vehicle(name, color), SCALE)


def _vehicle(name, color):
    wheels = []
    for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (1, -1), (-1, -1))):
        tread = "".join(
            f'<geom type="box" size="0.007 0.031 0.012" pos="{0.061 * cos(a):.4f} 0 {0.061 * sin(a):.4f}" '
            f'euler="0 {-a * 180 / pi:.2f} 0" material="rubber"/>' for a in np.linspace(0, 2 * pi, 12, endpoint=False))
        wheels.append(
            f'<body name="{name}_w{k}" pos="{sx * WHEEL_X} {sy * HALF_TRACK} {WHEEL_R}">'
            f'<joint name="{name}_j{k}" type="hinge" axis="0 1 0"/>'
            f'<geom type="cylinder" size="0.058 0.03" euler="90 0 0" material="rubber"/>'
            f'<geom type="cylinder" size="0.032 0.0325" euler="90 0 0" material="hub"/>'
            f'<geom type="box" size="0.03 0.034 0.006" material="hubdark"/>'
            f"{tread}</body>")
    return f"""
<body name="{name}" pos="0 0 0"><freejoint name="{name}_free"/>
  <geom type="ellipsoid" size="0.26 0.2 0.001" pos="0 0 0.004" rgba="0 0 0 0.38"/>
  <geom type="box" size="0.2 0.115 0.035" pos="0 0 0.085" material="chassis"/>
  <geom type="box" size="0.17 0.1 0.03" pos="-0.01 0 0.145" rgba="{color}" material="paint"/>
  <geom type="box" size="0.11 0.085 0.006" pos="-0.03 0 0.18" material="chassis"/>
  <geom type="box" size="0.015 0.13 0.022" pos="0.21 0 0.08" material="rubber"/>
  <geom type="box" size="0.015 0.13 0.022" pos="-0.21 0 0.08" material="rubber"/>
  <geom type="box" size="0.16 0.012 0.008" pos="0 0.128 0.122" material="chassis"/>
  <geom type="box" size="0.16 0.012 0.008" pos="0 -0.128 0.122" material="chassis"/>
  <geom type="cylinder" size="0.008 0.05" pos="-0.08 0 0.235" material="hub"/>
  <geom type="cylinder" size="0.036 0.022" pos="-0.08 0 0.3" material="lidar"/>
  <geom type="cylinder" size="0.037 0.005" pos="-0.08 0 0.3" material="glass"/>
  <geom type="cylinder" size="0.031 0.004" pos="-0.08 0 0.325" material="hubdark"/>
  <geom type="cylinder" size="0.022 0.006" pos="0.06 0.05 0.19" material="white"/>
  <geom type="cylinder" size="0.003 0.07" pos="-0.14 -0.07 0.255" material="rubber"/>
  <geom type="box" size="0.02 0.035 0.016" pos="0.165 0 0.192" material="rubber"/>
  <geom type="cylinder" size="0.011 0.006" pos="0.186 0 0.192" euler="0 90 0" material="glass"/>
  <geom type="box" size="0.004 0.022 0.012" pos="0.203 0.075 0.11" material="lamp"/>
  <geom type="box" size="0.004 0.022 0.012" pos="0.203 -0.075 0.11" material="lamp"/>
  <geom name="{name}_led" type="sphere" size="0.011" pos="-0.16 0 0.19" rgba="0.1 0.9 0.2 1" material="ledmat"/>
  {''.join(wheels)}
</body>"""


def scene_xml(track, names, colors, seed=3, width=1920, height=1080, extent=None):
    """track: (N,2) array of points the group drives along (drawn as a dirt track)."""
    grass = _texture("grass", (104, 138, 62), (13, 15, 10), (0.004, (120, 100, 60)), seed=1)
    dirt = _texture("dirt", (150, 128, 96), (16, 14, 12), (0.01, (90, 80, 70)), seed=2, blur=0.8)
    bark = _texture("bark", (92, 68, 46), (14, 10, 8), seed=4, size=256)
    rng = np.random.default_rng(seed)
    track = np.asarray(track, float)
    seg = []
    pts = [track[0]]
    for p in track[1:]:
        if hypot(*(p - pts[-1])) > 0.6:
            pts.append(p)
    pts = np.array(pts)
    for a, b in zip(pts[:-1], pts[1:]):
        c = (a + b) / 2; L = hypot(*(b - a)); h = atan2(b[1] - a[1], b[0] - a[0])
        seg.append(f'<geom type="box" size="{L / 2 + 0.05:.3f} 1.1 0.002" pos="{c[0]:.3f} {c[1]:.3f} 0.001" '
                   f'euler="0 0 {h * 180 / pi:.2f}" material="dirt" contype="0" conaffinity="0"/>')
    for p in pts:
        seg.append(f'<geom type="cylinder" size="1.1 0.002" pos="{p[0]:.3f} {p[1]:.3f} 0.0012" material="dirt" '
                   f'contype="0" conaffinity="0"/>')
    lo, hi = pts.min(0) - 14, pts.max(0) + 14
    if extent is not None:
        lo, hi = np.minimum(lo, extent[0]), np.maximum(hi, extent[1])
    deco = []
    def clear(x, y, r):
        return np.min(np.hypot(pts[:, 0] - x, pts[:, 1] - y)) > r
    n_tree = 0
    while n_tree < 70:
        x, y = rng.uniform(lo, hi)
        if not clear(x, y, 3.2):
            continue
        n_tree += 1
        h = rng.uniform(1.8, 3.6); r = h * rng.uniform(0.22, 0.3)
        g = rng.uniform(0.22, 0.38)
        deco.append(f'<geom type="cylinder" size="{0.035 * h:.3f} {h * 0.3:.3f}" pos="{x:.2f} {y:.2f} {h * 0.3:.3f}" material="bark"/>')
        for k in range(3):
            dx, dy = rng.normal(0, r * 0.25, 2)
            deco.append(f'<geom type="ellipsoid" size="{r * rng.uniform(0.8, 1.1):.2f} {r * rng.uniform(0.8, 1.1):.2f} '
                        f'{r * rng.uniform(0.9, 1.3):.2f}" pos="{x + dx:.2f} {y + dy:.2f} {h * (0.62 + 0.13 * k):.2f}" '
                        f'rgba="{g * 0.55:.2f} {g + 0.1:.2f} {g * 0.35:.2f} 1" material="leaf"/>')
    n_rock = 0
    while n_rock < 45:
        x, y = rng.uniform(lo, hi)
        if not clear(x, y, 1.8):
            continue
        n_rock += 1
        s = rng.uniform(0.08, 0.45); v = rng.uniform(0.42, 0.6)
        deco.append(f'<geom type="ellipsoid" size="{s * 1.3:.2f} {s:.2f} {s * 0.6:.2f}" pos="{x:.2f} {y:.2f} {s * 0.2:.2f}" '
                    f'euler="0 0 {rng.uniform(0, 180):.0f}" rgba="{v:.2f} {v:.2f} {v * 0.95:.2f} 1" material="rock"/>')
    n_bush = 0
    while n_bush < 60:
        x, y = rng.uniform(lo, hi)
        if not clear(x, y, 1.6):
            continue
        n_bush += 1
        s = rng.uniform(0.15, 0.4)
        deco.append(f'<geom type="ellipsoid" size="{s:.2f} {s:.2f} {s * 0.7:.2f}" pos="{x:.2f} {y:.2f} {s * 0.4:.2f}" '
                    f'rgba="0.2 {rng.uniform(0.35, 0.45):.2f} 0.12 1" material="leaf"/>')
    cx, cy = (lo + hi) / 2
    vehicles = "".join(vehicle(n, c) for n, c in zip(names, colors))
    return f"""
<mujoco model="pergarally-real">
  <compiler angle="degree"/>
  <visual>
    <global offwidth="{width}" offheight="{height}" fovy="40"/>
    <quality shadowsize="8192" offsamples="8"/>
    <headlight ambient="0.38 0.38 0.40" diffuse="0.25 0.25 0.25" specular="0.05 0.05 0.05"/>
    <map fogstart="1.2" fogend="4.5" znear="0.02" zfar="60" shadowscale="0.45"/>
    <rgba fog="0.78 0.85 0.93 1" haze="0.82 0.88 0.95 1"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.50 0.68 0.90" rgb2="0.93 0.96 1.0" width="512" height="3072"/>
    <texture name="grass" type="2d" file="{grass}"/>
    <texture name="dirt" type="2d" file="{dirt}"/>
    <texture name="bark" type="2d" file="{bark}"/>
    <material name="grass" texture="grass" texrepeat="18 18" specular="0.02" shininess="0.02"/>
    <material name="dirt" texture="dirt" texrepeat="1.5 1.5" texuniform="true" specular="0.03"/>
    <material name="bark" texture="bark" specular="0.02"/>
    <material name="leaf" specular="0.05" shininess="0.1"/>
    <material name="rock" specular="0.1" shininess="0.2"/>
    <material name="paint" specular="0.45" shininess="0.6" reflectance="0.05"/>
    <material name="chassis" rgba="0.18 0.19 0.2 1" specular="0.3" shininess="0.4"/>
    <material name="rubber" rgba="0.06 0.06 0.06 1" specular="0.05" shininess="0.05"/>
    <material name="hub" rgba="0.7 0.72 0.74 1" specular="0.7" shininess="0.8"/>
    <material name="hubdark" rgba="0.3 0.3 0.32 1" specular="0.5"/>
    <material name="lidar" rgba="0.1 0.1 0.11 1" specular="0.6" shininess="0.8"/>
    <material name="glass" rgba="0.15 0.35 0.45 1" specular="1" shininess="1" reflectance="0.2"/>
    <material name="white" rgba="0.92 0.92 0.9 1" specular="0.3"/>
    <material name="lamp" rgba="1 0.97 0.85 1" emission="0.8"/>
    <material name="ledmat" emission="1"/>
  </asset>
  <worldbody>
    <light name="sun" pos="{cx:.1f} {cy:.1f} 30" dir="-0.35 0.25 -1" directional="true" diffuse="0.75 0.72 0.66"
           specular="0.2 0.2 0.2" castshadow="true"/>
    <geom name="ground" type="plane" size="{max(hi - lo) * 1.5:.0f} {max(hi - lo) * 1.5:.0f} 0.1" pos="{cx:.1f} {cy:.1f} 0" material="grass"/>
    {''.join(seg)}
    {''.join(deco)}
    {vehicles}
  </worldbody>
</mujoco>"""


class Fleet:
    """Holds a model with named vehicles and sets their poses and wheel angles."""

    def __init__(self, model, names):
        self.m, self.d = model, mujoco.MjData(model)
        self.names = names
        self.adr = {n: model.joint(f"{n}_free").qposadr[0] for n in names}
        self.wadr = {n: [model.joint(f"{n}_j{k}").qposadr[0] for k in range(4)] for n in names}
        self.prev = {}
        self.spin = {n: [0.0, 0.0] for n in names}
        self.led = {n: model.geom(f"{n}_led").id for n in names}

    def set(self, name, x, y, h):
        a = self.adr[name]
        if name in self.prev:
            px, py, ph = self.prev[name]
            dth = (h - ph + pi) % (2 * pi) - pi
            ds = (x - px) * cos(ph + dth / 2) + (y - py) * sin(ph + dth / 2)
            if abs(ds) < 1.0:
                self.spin[name][0] += (ds - SCALE * HALF_TRACK * dth) / (SCALE * WHEEL_R)
                self.spin[name][1] += (ds + SCALE * HALF_TRACK * dth) / (SCALE * WHEEL_R)
        self.prev[name] = (x, y, h)
        self.d.qpos[a:a + 7] = (x, y, 0.0, cos(h / 2), 0, 0, sin(h / 2))
        w = self.wadr[name]
        for k in range(4):
            self.d.qpos[w[k]] = self.spin[name][0 if k < 2 else 1]

    def led_color(self, name, rgba):
        self.m.geom_rgba[self.led[name]] = rgba

    def forward(self):
        mujoco.mj_kinematics(self.m, self.d)
