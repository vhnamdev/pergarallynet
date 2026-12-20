"""Render a traced MuJoCo episode (trace_mujoco.py) as an MP4: 3D scene on the left, network data flow on the right.

Usage: python3 render_mujoco.py TRACE.pkl OUT.mp4 [--fps 20] [--stride 1]
The scene replays the recorded true poses in MuJoCo (no re-simulation) and draws beacon pulses,
lost beacons, footprints, the forecast intercept and the rover/group trails as scene geoms.
"""

import argparse
import os
import pickle
from math import cos, hypot, sin

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from perga64 import mujoco_world as mw  # noqa: E402

W, H, SW = 1280, 720, 760
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def font(size, bold=False):
    try:
        return ImageFont.truetype(FONTB if bold else FONT, size)
    except OSError:
        return ImageFont.load_default()


F11, F13, F15, F18 = font(11), font(13), font(15, True), font(18, True)
SRC = ["network (bridge)", "network (control)", "geometry"]
SRC_COL = [(70, 120, 230), (150, 90, 210), (230, 140, 30)]
INPUT_NAMES = ["new", "yaw"] + [f"{k}{i}" for i in (1, 2, 3) for k in ("m", "F", "L", "age")] + \
              ["KF F", "KF L", "KF vF", "KF vL", "lead F", "lead L"]


def add_geom(scene, gtype, size, pos, rgba, mat=None):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.asarray(size, float), np.asarray(pos, float),
                        np.eye(3).flatten() if mat is None else mat, np.asarray(rgba, np.float32))
    scene.ngeom += 1


def add_line(scene, a, b, rgba, width=3):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.eye(3).flatten(),
                        np.asarray(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, width, np.asarray(a, float), np.asarray(b, float))
    scene.ngeom += 1


def heat(a, vmax=3.0):
    x = np.clip(a / vmax, -1, 1)
    r = np.where(x > 0, 255, 255 * (1 + x)); b = np.where(x < 0, 255, 255 * (1 - x)); g = 255 * (1 - np.abs(x))
    return np.stack([r, g, b], -1).astype(np.uint8)


def panel(log, i):
    img = Image.new("RGB", (W - SW, H), (250, 250, 252)); d = ImageDraw.Draw(img)
    m = log["meta"]; t = log["t"][i]
    d.text((16, 10), "PargaRallyNet  ·  data flow", font=F18, fill=(20, 20, 30))
    d.text((16, 34), f"{m['course']} · {m['channel']} · noise {m['noise']} m · {m['factor']} · +{m['offset']} m",
           font=F13, fill=(70, 70, 80))
    d.text((16, 52), f"t = {t:5.1f} s    distance = {log['distance'][i]:5.2f} m", font=F13, fill=(70, 70, 80))
    # 1. inputs
    y0 = 78; d.text((16, y0), "1  Inputs per branch (14 beacon + 6 Kalman)", font=F15, fill=(0, 90, 110))
    x = log["x"][i]
    for s, lab in enumerate(("left", "right")):
        yy = y0 + 22 + s * 34
        d.text((16, yy + 6), lab, font=F11, fill=(60, 60, 60))
        for k in range(20):
            v = float(np.clip(x[s, k], -1.5, 1.5)); cx = 60 + k * 22; mid = yy + 14
            d.rectangle([cx, mid - 13, cx + 16, mid + 13], outline=(215, 215, 220))
            col = (0, 140, 160) if k < 14 else (200, 120, 0)
            d.rectangle([cx, min(mid, mid - v * 9), cx + 16, max(mid, mid - v * 9)], fill=col)
    for k in range(0, 20, 1):
        if k in (0, 2, 6, 10, 14, 16, 18):
            d.text((60 + k * 22, y0 + 92), INPUT_NAMES[k], font=F11, fill=(120, 120, 130))
    # 2. layers
    y1 = y0 + 116
    d.text((16, y1), "2  64-layer bilateral policy (bridge) · activations", font=F15, fill=(30, 60, 170))
    act = log["act"][i]  # (63, 2, 16)
    for s, lab in enumerate(("left", "right")):
        hm = heat(act[:, s, :].T)  # 16 x 63
        im = Image.fromarray(hm).resize((63 * 7, 16 * 4), Image.NEAREST)
        yy = y1 + 22 + s * 78
        img.paste(im, (60, yy)); d.text((16, yy + 24), lab, font=F11, fill=(60, 60, 60))
        gx = 60 + 31 * 7
        d.rectangle([gx, yy - 2, gx + 7, yy + 64 + 1], outline=(20, 20, 20), width=2)
    d.text((60, y1 + 178), "layer 1", font=F11, fill=(120, 120, 130))
    d.text((60 + 31 * 7 - 12, y1 + 178), "GRU 32", font=F11, fill=(20, 20, 20))
    d.text((60 + 62 * 7 - 30, y1 + 178), "layer 63", font=F11, fill=(120, 120, 130))
    # 3. selector
    y2 = y1 + 200
    d.text((16, y2), "3  Selector · 0.5 s projected score J (lower is better)", font=F15, fill=(170, 90, 0))
    sc = log["scores"][i]; cand = log["cands"][i]; src = log["source"][i]
    for k in range(3):
        yy = y2 + 24 + k * 30
        chosen = k == src
        d.rectangle([14, yy - 3, W - SW - 14, yy + 24], fill=(255, 244, 225) if chosen else (250, 250, 252),
                    outline=SRC_COL[k] if chosen else (230, 230, 235), width=2)
        d.text((22, yy + 3), SRC[k], font=F13, fill=SRC_COL[k])
        d.text((170, yy + 3), f"L {cand[k][0]:+.2f}  R {cand[k][1]:+.2f} m/s", font=F13, fill=(50, 50, 50))
        bw = int(min(120, 120 * float(sc[k]) / max(1e-6, float(max(sc)))))
        d.rectangle([340, yy + 4, 340 + bw, yy + 17], fill=SRC_COL[k])
        d.text((345 + bw, yy + 3), f"{sc[k]:.2f}", font=F11, fill=(50, 50, 50))
        if chosen:
            d.text((W - SW - 22 - 62, yy - 14), "EXECUTED", font=F11, fill=(200, 60, 0))
    # 4. forecast source
    y3 = y2 + 122
    d.text((16, y3), "4  Intercept forecast", font=F15, fill=(120, 0, 120))
    alarm = log["alarm"][i]
    d.rounded_rectangle([20, y3 + 24, 240, y3 + 50], 6, fill=(225, 235, 250) if not alarm else (240, 240, 240),
                        outline=(60, 100, 200) if not alarm else (200, 200, 200), width=2)
    d.text((32, y3 + 29), "Kalman (KF-CV)", font=F13, fill=(30, 60, 170) if not alarm else (160, 160, 160))
    d.rounded_rectangle([260, y3 + 24, W - SW - 20, y3 + 50], 6, fill=(250, 228, 245) if alarm else (240, 240, 240),
                        outline=(170, 30, 140) if alarm else (200, 200, 200), width=2)
    d.text((272, y3 + 29), "learned forecaster (NIS alarm)", font=F13, fill=(150, 20, 120) if alarm else (160, 160, 160))
    # 5. beacon timeline
    y4 = y3 + 70
    d.text((16, y4), "5  Beacons (every 5 s from the group leader)", font=F15, fill=(0, 110, 60))
    span = 75.0; x0, x1 = 20, W - SW - 20
    d.line([x0, y4 + 40, x1, y4 + 40], fill=(180, 180, 180), width=2)
    for s in log["slots"]:
        ts = s["send"] * 0.1
        if ts > t + 1e-6:
            continue
        cx = x0 + (x1 - x0) * ts / span
        if s["arrive"] is None:
            col = (220, 40, 40); d.line([cx - 5, y4 + 33, cx + 5, y4 + 47], fill=col, width=3); d.line([cx - 5, y4 + 47, cx + 5, y4 + 33], fill=col, width=3)
        else:
            col = (240, 150, 0) if s["outlier"] else (30, 170, 80)
            d.ellipse([cx - 6, y4 + 34, cx + 6, y4 + 46], fill=col)
            if s["arrive"] * 0.1 > ts + 0.05:
                ca = x0 + (x1 - x0) * s["arrive"] * 0.1 / span
                d.line([cx, y4 + 52, ca, y4 + 52], fill=col, width=2)
    cx = x0 + (x1 - x0) * t / span
    d.line([cx, y4 + 26, cx, y4 + 58], fill=(20, 20, 20), width=2)
    for lx, txt, col in ((20, "received", (30, 170, 80)), (120, "lost", (220, 40, 40)), (180, "outlier", (240, 150, 0))):
        d.ellipse([lx, y4 + 66, lx + 10, y4 + 76], fill=col); d.text((lx + 14, y4 + 63), txt, font=F11, fill=(60, 60, 60))
    d.text((280, y4 + 63), "0–75 s", font=F11, fill=(120, 120, 130))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace"); ap.add_argument("out")
    ap.add_argument("--fps", type=int, default=20); ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--hold", type=float, default=2.0, help="seconds to hold the final frame")
    a = ap.parse_args()
    log = pickle.load(open(a.trace, "rb"))
    model = mw.get_model(); data = mujoco.MjData(model)
    r = mujoco.Renderer(model, H, SW, max_geom=4000)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.elevation, cam.azimuth = -52, 120
    n = len(log["t"]); look = None; dist = None
    sends = {s["send"]: s for s in log["slots"]}
    writer = imageio.get_writer(a.out, fps=a.fps, codec="libx264", quality=8, macro_block_size=8)
    frames = list(range(0, n, a.stride)) + [n - 1] * int(a.hold * a.fps)
    for i in frames:
        x, y, h = log["true"][i]
        data.qpos[:3] = (x, y, 0.06); data.qpos[3:7] = (cos(h / 2), 0, 0, sin(h / 2))
        gx, gy = log["group"][i]; gh = log["group_heading"][i]
        for k, (ox, oy) in enumerate(mw.GROUP_OFFSETS):
            data.mocap_pos[k] = (gx + ox * cos(gh) - oy * sin(gh), gy + ox * sin(gh) + oy * cos(gh), 0.08)
            data.mocap_quat[k] = (cos(gh / 2), 0, 0, sin(gh / 2))
        mujoco.mj_forward(model, data)
        tgt_look = np.array([(x + gx) / 2, (y + gy) / 2, 0.0]); sep = hypot(x - gx, y - gy)
        tgt_dist = max(5.5, 1.25 * sep + 3.0)
        look = tgt_look if look is None else 0.9 * look + 0.1 * tgt_look
        dist = tgt_dist if dist is None else 0.95 * dist + 0.05 * tgt_dist
        cam.lookat[:] = look; cam.distance = dist
        r.update_scene(data, camera=cam); sc = r.scene
        tick = int(round(log["t"][i] / 0.1))
        # trails
        for j in range(0, i, 5):
            add_geom(sc, mujoco.mjtGeom.mjGEOM_SPHERE, [0.025] * 3, [*log["true"][j][:2], 0.01], [0.85, 0.15, 0.2, 0.6])
            add_geom(sc, mujoco.mjtGeom.mjGEOM_SPHERE, [0.025] * 3, [*log["group"][j], 0.01], [0.25, 0.5, 0.85, 0.5])
        # beacon pulses (1.5 s ring from the leader at each send time) and lost-beacon marks
        lx, ly = data.mocap_pos[0][:2]
        for send, s in sends.items():
            age = tick - send
            if 0 <= age < 15:
                rad = 0.3 + age * 0.35
                col = [0.95, 0.2, 0.2, 0.35 * (1 - age / 15)] if s["arrive"] is None else [0.2, 0.85, 0.4, 0.35 * (1 - age / 15)]
                add_geom(sc, mujoco.mjtGeom.mjGEOM_CYLINDER, [rad, 0.003, 0], [lx, ly, 0.004], col)
            if s["arrive"] is None and 0 <= age:
                sx, sy = s["true"]
                add_geom(sc, mujoco.mjtGeom.mjGEOM_BOX, [0.12, 0.02, 0.01], [sx, sy, 0.02], [0.9, 0.1, 0.1, 0.8],
                         np.array([[0.707, -0.707, 0], [0.707, 0.707, 0], [0, 0, 1]]).flatten())
                add_geom(sc, mujoco.mjtGeom.mjGEOM_BOX, [0.12, 0.02, 0.01], [sx, sy, 0.02], [0.9, 0.1, 0.1, 0.8],
                         np.array([[0.707, 0.707, 0], [-0.707, 0.707, 0], [0, 0, 1]]).flatten())
        # footprint cache as yellow posts (what the rover believes it received)
        for k, (mt, fx, fy) in enumerate(log["cache"][i]):
            age = (tick - mt) / 300
            add_geom(sc, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.06, 0.12, 0], [fx, fy, 0.12], [1.0, 0.8, 0.1, 0.9 - 0.6 * age])
        # forecast intercept and line of sight
        tg = log["target"][i]
        if tg is not None:
            col = [0.8, 0.2, 0.75, 0.9] if log["alarm"][i] else [0.2, 0.45, 0.95, 0.9]
            add_geom(sc, mujoco.mjtGeom.mjGEOM_SPHERE, [0.09] * 3, [tg[0], tg[1], 0.09], col)
            add_line(sc, [x, y, 0.1], [tg[0], tg[1], 0.09], col, 3)
        rgb = r.render()
        scene = Image.fromarray(rgb); d = ImageDraw.Draw(scene)
        src = log["source"][i]
        d.rounded_rectangle([12, 12, 330, 92], 8, fill=(255, 255, 255))
        d.text((24, 18), f"t = {log['t'][i]:5.1f} s", font=F18, fill=(20, 20, 30))
        d.text((24, 44), f"command: {SRC[src]}", font=F13, fill=SRC_COL[src])
        d.text((24, 64), "red = separated rover · orange = leader", font=F11, fill=(80, 80, 80))
        if i == n - 1:
            res = log["result"]
            msg = f"REJOINED at {res['seconds']:.1f} s" if res["reunited"] else "timeout (75 s)"
            d.rounded_rectangle([SW // 2 - 150, 20, SW // 2 + 150, 64], 10, fill=(30, 150, 80) if res["reunited"] else (200, 60, 60))
            d.text((SW // 2 - 120, 30), msg, font=F18, fill=(255, 255, 255))
        frame = Image.new("RGB", (W, H)); frame.paste(scene, (0, 0)); frame.paste(panel(log, i), (SW, 0))
        writer.append_data(np.asarray(frame))
    writer.close()


if __name__ == "__main__":
    main()
