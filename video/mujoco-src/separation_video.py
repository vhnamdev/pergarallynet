"""Presentation video: a UGV formation is driving, one robot separates, then rejoins with PargaRallyNet.

Usage: python3 separation_video.py TRACE.pkl OUT.mp4 [--fps 30] [--width 1920 --height 1080]

Phases
  1  Formation driving (scripted lead-in): five robots, the red robot R5 holds the tail slot.
  2  Separation (scripted lead-in): R5 gets stuck and loses its radio link; the group drives on
     until it reaches the recorded episode's start state.
  3  Rejoin: replay of a recorded MuJoCo physics episode of PargaRallyNet (trace_mujoco.py), with
     beacon pulses, lost beacons, the beacon marks R5 holds, and its forecast intercept.
  4  Back in formation (scripted lead-out): R5 drives into its tail slot.
Only phase 3 comes from the controller; phases 1, 2 and 4 are animation that connects the story.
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
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
import real_scene as rs  # noqa: E402
from perga64 import baselines, mujoco_world as mw  # noqa: E402

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
F = lambda s, b=False: ImageFont.truetype(FONTB if b else FONT, s)
SLOT = (-1.35, 0.0)
OFFS = list(mw.GROUP_OFFSETS)
NAMES = ["g0", "g1", "g2", "g3", "rover"]
COLORS = [rs.TEAM["leader"]] + [rs.TEAM["follower"]] * 3 + [rs.TEAM["rover"]]
V = 0.25  # group speed in the scripted lead-in (m/s)


def wrap(a):
    return (a + pi) % (2 * pi) - pi


def hermite(p0, h0, p1, h1, n=400):
    d = hypot(p1[0] - p0[0], p1[1] - p0[1])
    m0 = np.array([cos(h0), sin(h0)]) * d; m1 = np.array([cos(h1), sin(h1)]) * d
    s = np.linspace(0, 1, n)[:, None]
    p = (2 * s**3 - 3 * s**2 + 1) * p0 + (s**3 - 2 * s**2 + s) * m0 + (-2 * s**3 + 3 * s**2) * p1 + (s**3 - s**2) * m1
    seg = np.hypot(*np.diff(p, axis=0).T); L = np.concatenate([[0], np.cumsum(seg)])
    return p, L


def place(g, h, off):
    return g[0] + off[0] * cos(h) - off[1] * sin(h), g[1] + off[0] * sin(h) + off[1] * cos(h)


class Story:
    def __init__(self, log):
        self.log = log
        m = log["meta"]
        self.scen = baselines.scenario({"course": m["course"], "channel": m["channel"], "noise_std_m": m["noise"],
                                        "seed": m["seed"]}, m["offset"])
        rx, ry, rh = log["true"][0]
        self.rover0 = (rx, ry, rh)
        gs = np.array([rx + 1.35 * cos(rh), ry + 1.35 * sin(rh)])
        g0 = np.array(log["group"][0]); h0 = log["group_heading"][0]
        self.curve, self.L = hermite(gs, rh, g0, h0)
        self.t_stall = self.L[-1] / V
        self.t_form = 10.0
        self.gs, self.hr = gs, rh
        self.t_ep = log["t"][-1]
        self.post_from = None

    # group pose at story time t (t = 0 is the start of the recorded episode)
    def group(self, t):
        if t < -self.t_stall:
            back = V * (-self.t_stall - t)
            return (self.gs[0] - back * cos(self.hr), self.gs[1] - back * sin(self.hr)), self.hr
        if t <= 0:
            s = V * (t + self.t_stall); k = int(np.clip(np.searchsorted(self.L, s), 1, len(self.L) - 1))
            a, b = self.curve[k - 1], self.curve[k]; f = (s - self.L[k - 1]) / max(1e-9, self.L[k] - self.L[k - 1])
            p = a + f * (b - a)
            return (float(p[0]), float(p[1])), atan2(b[1] - a[1], b[0] - a[0])
        if t <= self.t_ep:
            return self._interp("group", t), self._interp_ang("group_heading", t)
        tick = t / 0.1
        p0 = np.array(self.scen.group_position(int(tick))); p1 = np.array(self.scen.group_position(int(tick) + 1))
        p = p0 + (tick - int(tick)) * (p1 - p0)
        q = np.array(self.scen.group_position(int(tick) + 3))
        h = atan2(q[1] - p[1], q[0] - p[0]) if hypot(*(q - p)) > 1e-4 else self.log["group_heading"][-1]
        return (float(p[0]), float(p[1])), h

    def _idx(self, t):
        x = np.clip(t / 0.1, 0, len(self.log["t"]) - 1)
        i = int(x); return i, x - i

    def _interp(self, key, t):
        i, f = self._idx(t); a = np.array(self.log[key][i]); b = np.array(self.log[key][min(i + 1, len(self.log[key]) - 1)])
        return tuple(a + f * (b - a))

    def _interp_ang(self, key, t):
        i, f = self._idx(t); a = self.log[key][i]; b = self.log[key][min(i + 1, len(self.log[key]) - 1)]
        return a + f * wrap(b - a)

    def rover(self, t):
        if t < -self.t_stall:
            g, h = self.group(t); return (*place(g, h, SLOT), h)
        if t <= 0:
            return self.rover0
        if t <= self.t_ep:
            x, y, _ = self._interp("true", t); return x, y, self.log["true"][0][2] if t == 0 else self._interp_ang_true(t)
        # lead-out: drive into the slot
        end = np.array(self.log["true"][-1][:2])
        w = min(1.0, (t - self.t_ep) / 5.0); w = w * w * (3 - 2 * w)
        g, h = self.group(t); s = np.array(place(g, h, SLOT))
        p = end + w * (s - end)
        return float(p[0]), float(p[1]), None

    def _interp_ang_true(self, t):
        i, f = self._idx(t); a = self.log["true"][i][2]; b = self.log["true"][min(i + 1, len(self.log["true"]) - 1)][2]
        return a + f * wrap(b - a)


def add_geom(sc, gtype, size, pos, rgba, mat=None):
    if sc.ngeom >= sc.maxgeom:
        return
    g = sc.geoms[sc.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.asarray(size, float), np.asarray(pos, float),
                        np.eye(3).flatten() if mat is None else np.asarray(mat, float).flatten(), np.asarray(rgba, np.float32))
    sc.ngeom += 1


def add_line(sc, a, b, rgba, width=4):
    if sc.ngeom >= sc.maxgeom:
        return
    g = sc.geoms[sc.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.eye(3).flatten(), np.asarray(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, width, np.asarray(a, float), np.asarray(b, float))
    sc.ngeom += 1


def project(sc, X, W, H):
    c = sc.camera[0]
    p = np.array(c.pos); fwd = np.array(c.forward); up = np.array(c.up); right = np.cross(fwd, up)
    v = np.asarray(X) - p; z = v @ fwd
    if z <= 0.05:
        return None
    x = (v @ right) * c.frustum_near / z; y = (v @ up) * c.frustum_near / z
    hw = (c.frustum_top - c.frustum_bottom) / 2 * W / H
    u = (x - (c.frustum_center - hw)) / (2 * hw) * W
    vv = (c.frustum_top - y) / (c.frustum_top - c.frustum_bottom) * H
    return u, vv


def card(d, box, fill=(255, 255, 255, 215), r=14):
    d.rounded_rectangle(box, r, fill=fill)


PHASES = {
    1: ("1  Formation driving", "A five-robot UGV team follows the leader (orange). Robot R5 (red) keeps the tail slot over the radio link."),
    2: ("2  R5 separates", "R5 gets stuck and loses its radio link. The group does not wait and drives on."),
    3: ("3  Beacon-only rejoin · PargaRallyNet", "R5 only hears a position beacon from the leader every 5 s: some arrive late, some are lost, some are wrong."),
    4: ("4  Back in formation", "R5 reaches the group and returns to its tail slot."),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace"); ap.add_argument("out")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=1920); ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--preview", type=float, nargs="*", help="render only these story times to PNG")
    a = ap.parse_args()
    W, H = a.width, a.height
    log = pickle.load(open(a.trace, "rb")); st = Story(log)
    t0 = -st.t_stall - st.t_form; t_end = st.t_ep + 9.0
    track = [st.group(t)[0] for t in np.arange(t0 - 6, t_end + 4, 0.5)]
    rov = np.array([r[:2] for r in log["true"]])
    model = mujoco.MjModel.from_xml_string(rs.scene_xml(track, NAMES, COLORS, width=W, height=H,
                                                        extent=(rov.min(0) - 10, rov.max(0) + 10)))
    fleet = rs.Fleet(model, NAMES)
    ren = mujoco.Renderer(model, H, W, max_geom=12000)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    res = log["result"]; sends = {s["send"]: s for s in log["slots"]}

    # story time per video frame: speed-up per phase
    times = []
    spd = [(t0, -st.t_stall, 1.5), (-st.t_stall, 0.0, 4.0), (0.0, st.t_ep, 2.0), (st.t_ep, t_end, 1.0)]
    for lo, hi, s in spd:
        t = lo
        while t < hi:
            times.append((t, s)); t += s / a.fps
    title_n, end_n = int(3.5 * a.fps), int(4.5 * a.fps)
    frames = [("title", times[0])] * title_n + [("run", x) for x in times] + [("end", times[-1])] * end_n
    if a.preview:
        frames = [("run", (t, 1.0)) for t in a.preview]

    look = dist = az = el = None
    prev_rover = None; rover_h = st.rover0[2]
    writer = None if a.preview else imageio.get_writer(a.out, fps=a.fps, codec="libx264", quality=8, macro_block_size=8)
    for fi, (kind, (t, speed)) in enumerate(frames):
        phase = 1 if t < -st.t_stall else 2 if t <= 0 else 3 if t <= st.t_ep else 4
        g, gh = st.group(t)
        for k, off in enumerate(OFFS):
            fleet.set(NAMES[k], *place(g, gh, off), gh)
        rx, ry, rh = st.rover(t)
        if rh is None:  # lead-out: heading from motion
            if prev_rover is not None and hypot(rx - prev_rover[0], ry - prev_rover[1]) > 2e-3:
                target = atan2(ry - prev_rover[1], rx - prev_rover[0])
                rover_h = rover_h + 0.25 * wrap(target - rover_h)
            rh = rover_h
        rover_h = rh; prev_rover = (rx, ry)
        fleet.set("rover", rx, ry, rh)
        led = {1: (0.1, 0.95, 0.2, 1), 2: (1, 0.1, 0.1, 1) if int(t * 2) % 2 else (0.3, 0, 0, 1),
               3: (1, 0.7, 0.05, 1), 4: (0.1, 0.95, 0.2, 1)}[phase]
        fleet.led_color("rover", led)
        fleet.forward()
        # camera
        sep = hypot(rx - g[0], ry - g[1])
        mid = np.array([(rx + g[0]) / 2, (ry + g[1]) / 2, 0.15])
        if phase == 1:
            tl, td, ta, te = np.array([*place(g, gh, (-0.7, 0)), 0.15]), 3.6, gh * 180 / pi + 35, -18
        elif phase == 4 and t - st.t_ep > 3:
            tl, td, ta, te = np.array([*place(g, gh, (-0.7, 0)), 0.15]), 4.2, gh * 180 / pi - 40, -22
        else:
            tl, td = mid, max(4.0, 1.05 * sep + 2.8)
            ta = (atan2(g[1] - ry, g[0] - rx) * 180 / pi) + 70; te = -38
        if look is None:
            look, dist, az, el = tl, td, ta, te
        k = 0.05 if kind == "run" else 0.0
        look = look + k * (tl - look) if fi else tl
        dist = dist + k * (td - dist); el = el + k * (te - el)
        az = az + k * ((ta - az + 180) % 360 - 180)
        if a.preview:
            look, dist, az, el = tl, td, ta, te
        cam.lookat[:] = look; cam.distance = dist; cam.azimuth = az; cam.elevation = el
        ren.update_scene(fleet.d, camera=cam); sc = ren.scene
        sc.flags[mujoco.mjtRndFlag.mjRND_FOG] = 0
        lx, ly = place(g, gh, OFFS[0])
        if phase == 1:  # radio link
            add_line(sc, [lx, ly, 0.33], [rx, ry, 0.33], [0.2, 0.9, 0.4, 0.8], 3)
        if phase == 3:
            tick = t / 0.1; i = int(min(len(log["t"]) - 1, tick))
            for j in range(0, i, 4):
                add_geom(sc, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.035, 0.002, 0], [*log["true"][j][:2], 0.006], [0.9, 0.15, 0.15, 0.75])
            for send, s in sends.items():
                age = tick - send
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
                al = max(0.35, 1 - (tick - mt) / 300)
                add_geom(sc, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.02, 0.25, 0], [fx, fy, 0.25], [0.85, 0.85, 0.85, al])
                add_geom(sc, mujoco.mjtGeom.mjGEOM_BOX, [0.13, 0.008, 0.08], [fx + 0.13, fy, 0.42], [1.0, 0.8, 0.1, al])
            tg = log["target"][i]
            if tg is not None:
                col = [0.85, 0.2, 0.8, 0.9] if log["alarm"][i] else [0.2, 0.5, 1.0, 0.9]
                add_geom(sc, mujoco.mjtGeom.mjGEOM_SPHERE, [0.1] * 3, [tg[0], tg[1], 0.1], col)
                add_line(sc, [rx, ry, 0.2], [tg[0], tg[1], 0.1], col, 4)
        rgb = ren.render()
        img = Image.fromarray(rgb).convert("RGBA"); ov = Image.new("RGBA", img.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
        sx = W / 1920
        # floating labels
        for name, pos, txt, col in (("g0", (lx, ly), "Leader", (230, 120, 20)), ("rover", (rx, ry), "R5", (200, 30, 40))):
            uv = project(sc, [pos[0], pos[1], 0.45], W, H)
            if uv:
                fw = F(int(24 * sx), True); tw = d.textlength(txt, font=fw)
                card(d, [uv[0] - tw / 2 - 10, uv[1] - 38 * sx, uv[0] + tw / 2 + 10, uv[1] - 6 * sx], (255, 255, 255, 220), 8)
                d.text((uv[0] - tw / 2, uv[1] - 36 * sx), txt, font=fw, fill=col)
        if kind == "run":
            title, sub = PHASES[phase]
            if phase == 4 and res["reunited"]:
                title = f"4  Rejoined after {res['seconds']:.1f} s · back in formation"
            fT, fS = F(int(36 * sx), True), F(int(22 * sx))
            w1 = max(d.textlength(title, font=fT), d.textlength(sub, font=fS))
            card(d, [24 * sx, 24 * sx, 24 * sx + w1 + 40 * sx, 128 * sx])
            d.text((44 * sx, 36 * sx), title, font=fT, fill=(20, 25, 35))
            d.text((44 * sx, 88 * sx), sub, font=fS, fill=(60, 65, 75))
            fC = F(int(24 * sx), True)
            clock = f"t = {t:5.1f} s" if t >= 0 else "lead-in"
            card(d, [W - 330 * sx, 24 * sx, W - 24 * sx, 128 * sx])
            d.text((W - 310 * sx, 36 * sx), clock + f"   ×{speed:g}", font=fC, fill=(20, 25, 35))
            d.text((W - 310 * sx, 80 * sx), f"distance to group  {max(0.0, sep - 1.35 if phase in (1, 4) else sep):4.1f} m",
                   font=F(int(20 * sx)), fill=(60, 65, 75))
            if phase == 2:
                fX = F(int(30 * sx), True); msg = "✕  radio link lost"
                uv = project(sc, [rx, ry, 0.9], W, H)
                if uv:
                    tw = d.textlength(msg, font=fX)
                    card(d, [uv[0] - tw / 2 - 14, uv[1] - 50 * sx, uv[0] + tw / 2 + 14, uv[1] - 6 * sx], (200, 30, 40, 225), 10)
                    d.text((uv[0] - tw / 2, uv[1] - 46 * sx), msg, font=fX, fill=(255, 255, 255))
            if phase == 3:
                i = int(min(len(log["t"]) - 1, t / 0.1))
                bx0, by0, bx1, by1 = 24 * sx, H - 190 * sx, W - 24 * sx, H - 24 * sx
                card(d, [bx0, by0, bx1, by1])
                fL = F(int(20 * sx), True); fl = F(int(18 * sx))
                d.text((bx0 + 20 * sx, by0 + 14 * sx), "Beacons from the leader (every 5 s)", font=fL, fill=(0, 110, 60))
                x0, x1, yb = bx0 + 20 * sx, bx0 + 1000 * sx, by0 + 78 * sx
                span = max(40.0, st.t_ep + 2)
                d.line([x0, yb, x1, yb], fill=(170, 170, 170), width=3)
                for s in log["slots"]:
                    ts = s["send"] * 0.1
                    if ts > t + 1e-6:
                        continue
                    cx = x0 + (x1 - x0) * ts / span; r = 11 * sx
                    if s["arrive"] is None:
                        d.line([cx - r, yb - r, cx + r, yb + r], fill=(220, 40, 40), width=5)
                        d.line([cx - r, yb + r, cx + r, yb - r], fill=(220, 40, 40), width=5)
                    else:
                        col = (240, 150, 0) if s["outlier"] else (30, 170, 80)
                        d.ellipse([cx - r, yb - r, cx + r, yb + r], fill=col)
                        if s["arrive"] * 0.1 > ts + 0.05:
                            d.line([cx, yb + 18 * sx, x0 + (x1 - x0) * s["arrive"] * 0.1 / span, yb + 18 * sx], fill=col, width=3)
                cx = x0 + (x1 - x0) * t / span
                d.line([cx, yb - 24 * sx, cx, yb + 24 * sx], fill=(20, 20, 20), width=3)
                for k, (txt, col) in enumerate((("received", (30, 170, 80)), ("lost", (220, 40, 40)), ("wrong position", (240, 150, 0)),
                                                 ("late (bar)", (120, 120, 120)))):
                    lx0 = x0 + k * 220 * sx
                    d.ellipse([lx0, by0 + 120 * sx, lx0 + 16 * sx, by0 + 136 * sx], fill=col)
                    d.text((lx0 + 24 * sx, by0 + 116 * sx), txt, font=fl, fill=(60, 60, 60))
                # controller state
                src = ["network (bridge policy)", "network (control policy)", "geometric pursuit"][log["source"][i]]
                alarm = log["alarm"][i]
                xr = bx0 + 1060 * sx
                d.text((xr, by0 + 14 * sx), "PargaRallyNet", font=fL, fill=(30, 50, 120))
                d.text((xr, by0 + 50 * sx), f"wheel command from:  {src}", font=fl, fill=(40, 70, 170) if log["source"][i] < 2 else (190, 110, 20))
                d.text((xr, by0 + 82 * sx), "intercept forecast:  " + ("learned (NIS alarm)" if alarm else "Kalman (KF-CV)"),
                       font=fl, fill=(170, 30, 140) if alarm else (40, 90, 200))
                d.text((xr, by0 + 116 * sx), "yellow flags = beacon marks R5 holds   ·   sphere = forecast meeting point",
                       font=F(int(16 * sx)), fill=(90, 90, 90))
        else:
            d.rectangle([0, 0, W, H], fill=(10, 14, 22, 200))
            if kind == "title":
                lines = [("PargaRallyNet", 64, True, (255, 255, 255)),
                         ("Rejoining a moving UGV group under intermittent beacons", 34, False, (220, 225, 235)),
                         ("MuJoCo physics simulation · path: " + log["meta"]["course"].replace("_", " ") +
                          " · beacon loss, delay noise 0.25 m, outliers · start +9 m", 22, False, (170, 180, 195))]
            else:
                lines = [("Rejoined after %.1f s" % res["seconds"] if res["reunited"] else "Timeout", 56, True, (120, 230, 150)),
                         ("Phase 3 is a recorded MuJoCo physics run of the locked controller (init 1).", 24, False, (220, 225, 235)),
                         ("Phases 1, 2 and 4 are a scripted lead-in and lead-out for illustration.", 24, False, (170, 180, 195))]
            y = H / 2 - 110 * sx
            for txt, size, b, col in lines:
                f = F(int(size * sx), b); tw = d.textlength(txt, font=f)
                d.text(((W - tw) / 2, y), txt, font=f, fill=col); y += size * sx * 1.6
        frame = Image.alpha_composite(img, ov).convert("RGB")
        if a.preview:
            frame.save(a.out.replace(".mp4", f"-{t:+.1f}.png"))
        else:
            writer.append_data(np.asarray(frame))
    if writer:
        writer.close()
    print("frames", len(frames), "t_stall", round(st.t_stall, 1))


if __name__ == "__main__":
    main()
