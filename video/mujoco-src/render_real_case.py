"""Re-render a traced MuJoCo episode with the realistic scene (real_scene.py) and the network data-flow panel.

Usage: python3 render_real_case.py TRACE.pkl OUT.mp4 [--fps 30] [--speed 2]
Left: 1140x1080 scene (four-wheel UGVs, terrain, beacon pulses, lost beacons, beacon marks, forecast
intercept). Right: the data-flow panel of render_mujoco.py scaled to 780x1080.
"""

import argparse
import os
import pickle
import sys
from math import atan2, cos, hypot, pi, sin

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import real_scene as rs  # noqa: E402
import render_mujoco as rm  # noqa: E402
from separation_video import F, NAMES, COLORS, OFFS, add_geom, add_line, card, place, project, wrap  # noqa: E402

W, H, SW = 1920, 1080, 1140


def lerp(log, key, x):
    i = int(x); f = x - i; j = min(i + 1, len(log[key]) - 1)
    a, b = np.array(log[key][i], float), np.array(log[key][j], float)
    return a + f * (b - a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace"); ap.add_argument("out")
    ap.add_argument("--fps", type=int, default=30); ap.add_argument("--speed", type=float, default=2.0)
    ap.add_argument("--preview", type=float, nargs="*")
    a = ap.parse_args()
    log = pickle.load(open(a.trace, "rb")); n = len(log["t"]); m = log["meta"]; res = log["result"]
    track = list(log["group"]); rov = np.array([r[:2] for r in log["true"]])
    model = mujoco.MjModel.from_xml_string(rs.scene_xml(track, NAMES, COLORS, width=SW, height=H,
                                                        extent=(rov.min(0) - 8, rov.max(0) + 8)))
    fleet = rs.Fleet(model, NAMES)
    ren = mujoco.Renderer(model, H, SW, max_geom=12000)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    sends = {s["send"]: s for s in log["slots"]}
    ticks = list(np.arange(0, n - 1, a.speed * 10 / a.fps)) + [n - 1.0] * int(3 * a.fps)
    if a.preview:
        ticks = [min(n - 1.0, t * 10) for t in a.preview]
    writer = None if a.preview else imageio.get_writer(a.out, fps=a.fps, codec="libx264", quality=8, macro_block_size=8)
    look = dist = az = None
    for fi, x in enumerate(ticks):
        i = int(x); t = x / 10
        g = tuple(lerp(log, "group", x)); gh = log["group_heading"][i] + (x - i) * wrap(log["group_heading"][min(i + 1, n - 1)] - log["group_heading"][i])
        for k, off in enumerate(OFFS):
            fleet.set(NAMES[k], *place(g, gh, off), gh)
        tr = log["true"]; rx, ry = lerp(log, "true", x)[:2]
        rh = tr[i][2] + (x - i) * wrap(tr[min(i + 1, n - 1)][2] - tr[i][2])
        fleet.set("rover", rx, ry, rh)
        fleet.led_color("rover", (0.1, 0.95, 0.2, 1) if (i == n - 1 and res["reunited"]) else (1, 0.7, 0.05, 1))
        fleet.forward()
        sep = hypot(rx - g[0], ry - g[1])
        tl = np.array([(rx + g[0]) / 2, (ry + g[1]) / 2, 0.15]); td = max(3.5, 1.1 * sep + 2.6)
        ta = atan2(g[1] - ry, g[0] - rx) * 180 / pi + 70
        if look is None or a.preview:
            look, dist, az = tl, td, ta
        look = look + 0.06 * (tl - look); dist = dist + 0.06 * (td - dist); az = az + 0.06 * ((ta - az + 180) % 360 - 180)
        cam.lookat[:] = look; cam.distance = dist; cam.azimuth = az; cam.elevation = -40
        ren.update_scene(fleet.d, camera=cam); sc = ren.scene
        lx, ly = place(g, gh, OFFS[0])
        for j in range(0, i, 4):
            add_geom(sc, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.035, 0.002, 0], [*tr[j][:2], 0.006], [0.9, 0.15, 0.15, 0.75])
        for send, s in sends.items():
            age = x - send
            if 0 <= age < 18:
                rad = 0.3 + age * 0.11; al = 0.38 * (1 - age / 18)
                col = [0.95, 0.2, 0.2, al] if s["arrive"] is None else [0.25, 0.95, 0.45, al]
                add_geom(sc, mujoco.mjtGeom.mjGEOM_CYLINDER, [rad, 0.002, 0], [lx, ly, 0.02], col)
            if s["arrive"] is None and age >= 0:
                sx, sy = s["true"]
                for rot in (pi / 4, -pi / 4):
                    mat = [[cos(rot), -sin(rot), 0], [sin(rot), cos(rot), 0], [0, 0, 1]]
                    add_geom(sc, mujoco.mjtGeom.mjGEOM_BOX, [0.16, 0.025, 0.01], [sx, sy, 0.03], [0.9, 0.1, 0.1, 0.85], mat)
        for mt, fx, fy in log["cache"][i]:
            al = max(0.35, 1 - (x - mt) / 300)
            add_geom(sc, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.02, 0.25, 0], [fx, fy, 0.25], [0.85, 0.85, 0.85, al])
            add_geom(sc, mujoco.mjtGeom.mjGEOM_BOX, [0.13, 0.008, 0.08], [fx + 0.13, fy, 0.42], [1.0, 0.8, 0.1, al])
        tg = log["target"][i]
        if tg is not None:
            col = [0.85, 0.2, 0.8, 0.9] if log["alarm"][i] else [0.2, 0.5, 1.0, 0.9]
            add_geom(sc, mujoco.mjtGeom.mjGEOM_SPHERE, [0.1] * 3, [tg[0], tg[1], 0.1], col)
            add_line(sc, [rx, ry, 0.2], [tg[0], tg[1], 0.1], col, 4)
        img = Image.fromarray(ren.render()).convert("RGBA"); ov = Image.new("RGBA", img.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
        for pos, txt, col in (((lx, ly), "Leader", (230, 120, 20)), ((rx, ry), "R5", (200, 30, 40))):
            uv = project(sc, [pos[0], pos[1], 0.22], SW, H)
            if uv:
                fw = F(24, True); tw = d.textlength(txt, font=fw)
                card(d, [uv[0] - tw / 2 - 10, uv[1] - 70, uv[0] + tw / 2 + 10, uv[1] - 38], (255, 255, 255, 220), 8)
                d.text((uv[0] - tw / 2, uv[1] - 68), txt, font=fw, fill=col)
        card(d, [20, 20, 560, 128])
        d.text((38, 30), m["course"].replace("_", " "), font=F(32, True), fill=(20, 25, 35))
        d.text((38, 76), f"t = {t:5.1f} s   ×{a.speed:g}   ·   distance {sep:4.1f} m", font=F(22), fill=(60, 65, 75))
        if i == n - 1:
            msg = f"REJOINED after {res['seconds']:.1f} s" if res["reunited"] else "Timeout (75 s)"
            fb = F(40, True); tw = d.textlength(msg, font=fb)
            card(d, [SW / 2 - tw / 2 - 24, 150, SW / 2 + tw / 2 + 24, 216], (30, 150, 80, 235) if res["reunited"] else (200, 60, 60, 235))
            d.text((SW / 2 - tw / 2, 158), msg, font=fb, fill=(255, 255, 255))
        d.text((20, H - 34), "MuJoCo physics run of PergaRallyNet · bursts, noise 0.25 m, outliers, start +9 m · init 1",
               font=F(18), fill=(255, 255, 255))
        scene = Image.alpha_composite(img, ov).convert("RGB")
        pan = rm.panel(log, i).resize((W - SW, H), Image.LANCZOS)
        frame = Image.new("RGB", (W, H)); frame.paste(scene, (0, 0)); frame.paste(pan, (SW, 0))
        if a.preview:
            frame.save(a.out.replace(".mp4", f"-{t:.1f}.png"))
        else:
            writer.append_data(np.asarray(frame))
    if writer:
        writer.close()


if __name__ == "__main__":
    main()
