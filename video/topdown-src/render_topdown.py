"""Top-down overview render of one PergaRallyNet reunion episode (English labels)."""
import json, math, subprocess, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon
from matplotlib.collections import LineCollection
from matplotlib.transforms import Affine2D

ep = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
PREVIEW = sys.argv[3:]  # optional list of sim times to save as png

DT = 0.1
SPEED = 2.25
FPS = 30
W, H = 1920, 1080
REUNION = 0.45

BG = "#EEF1F4"; GRID_MINOR = "#E1E5EA"; GRID_MAJOR = "#CDD3DA"
INK = "#1B2430"; MUTED = "#5F6B7A"; PANEL = "#FFFFFF"
YELLOW = "#F2B705"; BLUE = "#2F7FC1"
SRC_COL = ["#7B61FF", "#159E8A", "#F0822A"]
SRC_NAME = ["Bridged network", "Control network", "Geometric pursuit"]

rover = np.array(ep["rover"])           # tick 0..N
group = np.array(ep["group"])
source = np.array(ep["source"])          # per decision tick 0..N-1
target = np.array([[t[0], t[1]] for t in ep["target"]])
target_ok = np.array([t[2] for t in ep["target"]])
beacons = np.array(ep["beacons"])        # tick, x, y
N = len(source)                          # final tick index
T_END = N * DT
res = ep["result"]

# Rotate the world so the whole episode fits the 16:9 map as large as possible,
# with the group moving left -> right.
MAP_W = 1360 / W
USE_X, USE_Y = 0.94, 0.66            # usable map fraction (title strip on top, legend/timeline below)
MAP_ASPECT = (MAP_W * W * USE_X) / (H * USE_Y)
raw = np.vstack([rover[:, :2], group])
best = None
for deg in np.arange(0, 180, 0.5):
    a = math.radians(deg); M = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    q = raw @ M.T; w = np.ptp(q[:, 0]) + 3.0; h = np.ptp(q[:, 1]) + 3.0
    sc = min(MAP_ASPECT / w, 1 / h)
    if best is None or sc > best[0]: best = (sc, a)
ang = best[1]
gdir = (group[-1] - group[0]) @ np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]]).T
if gdir[0] < 0: ang += math.pi
R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
def rot(p): return p @ R.T
rover_xy = rot(rover[:, :2]); rover_h = rover[:, 2] + ang
group_xy = rot(group); target_xy = rot(target); beacon_xy = rot(beacons[:, 1:3])
beacon_t = beacons[:, 0] * DT
gd = group_xy[-1] - group_xy[0]
GROUP_H = math.atan2(gd[1], gd[0])

def interp(arr, t):
    k = t / DT; i = int(min(max(math.floor(k), 0), len(arr) - 2)); f = min(max(k - i, 0), 1)
    return arr[i] * (1 - f) + arr[i + 1] * f
def interp_angle(arr, t):
    k = t / DT; i = int(min(max(math.floor(k), 0), len(arr) - 2)); f = min(max(k - i, 0), 1)
    d = math.atan2(math.sin(arr[i + 1] - arr[i]), math.cos(arr[i + 1] - arr[i]))
    return arr[i] + f * d

# ---------- figure layout
fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
ax = fig.add_axes([0, 0, MAP_W, 1]); ax.set_facecolor(BG)
ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values(): sp.set_visible(False)

allp = np.vstack([rover_xy, group_xy])
bx0, bx1 = allp[:, 0].min() - 1.5, allp[:, 0].max() + 1.5
by0, by1 = allp[:, 1].min() - 1.5, allp[:, 1].max() + 1.5
aspect = (MAP_W * W) / H
wspan = max((bx1 - bx0) / USE_X, (by1 - by0) / USE_Y * aspect)
hspan = wspan / aspect
cx = (bx0 + bx1) / 2
# content band sits between 19% and 85% of the map height
cy = (by0 + by1) / 2 + (0.5 - (0.19 + 0.85) / 2) * hspan
ax.set_xlim(cx - wspan / 2, cx + wspan / 2); ax.set_ylim(cy - hspan / 2, cy + hspan / 2)
ax.set_aspect("equal")

# ground grid
for v in np.arange(math.floor(cx - wspan / 2), cx + wspan / 2 + 1, 1.0):
    ax.axvline(v, color=GRID_MAJOR if round(v) % 5 == 0 else GRID_MINOR, lw=0.9 if round(v) % 5 == 0 else 0.6, zorder=0)
for v in np.arange(math.floor(cy - hspan / 2), cy + hspan / 2 + 1, 1.0):
    ax.axhline(v, color=GRID_MAJOR if round(v) % 5 == 0 else GRID_MINOR, lw=0.9 if round(v) % 5 == 0 else 0.6, zorder=0)

# planned group path (faint) and travelled path
ax.plot(group_xy[:, 0], group_xy[:, 1], color=BLUE, lw=1.2, ls=(0, (4, 4)), alpha=0.35, zorder=1)
group_trail, = ax.plot([], [], color=BLUE, lw=2.4, alpha=0.75, zorder=2, solid_capstyle="round")
rover_trail = LineCollection([], linewidths=3.2, zorder=3, capstyle="round")
ax.add_collection(rover_trail)
ax.plot(*rover_xy[0], marker="o", ms=7, mfc="white", mec=INK, mew=1.5, zorder=4)
ax.annotate("Start", rover_xy[0], xytext=(-6, -26), textcoords="offset points", fontsize=12, color=MUTED, zorder=4)

# beacon markers
beacon_scatter = ax.scatter([], [], s=46, marker="D", zorder=4, edgecolors="white", linewidths=0.8)
pulse = Circle((0, 0), 0.1, fill=False, ec=BLUE, lw=2.2, alpha=0, zorder=5); ax.add_patch(pulse)
pulse2 = Circle((0, 0), 0.1, fill=False, ec=BLUE, lw=1.4, alpha=0, zorder=5); ax.add_patch(pulse2)
target_line, = ax.plot([], [], color=SRC_COL[2], lw=1.3, ls=(0, (3, 3)), zorder=4)
target_mark, = ax.plot([], [], marker="+", ms=16, mew=2.4, color=SRC_COL[2], zorder=6)
target_ring, = ax.plot([], [], marker="o", ms=11, mfc="none", mew=1.6, mec=SRC_COL[2], zorder=6)

# ---------- vehicles (true scale: 0.46 m x 0.36 m)
class UGV:
    L, Wd = 0.46, 0.36
    def __init__(self, axis, body, z=8, scale=1.0):
        self.ax = axis; self.parts = []
        L, Wd = self.L, self.Wd
        shadow = FancyBboxPatch((-L / 2 + 0.03, -Wd / 2 - 0.03), L, Wd, boxstyle="round,pad=0,rounding_size=0.06",
                                fc="black", ec="none", alpha=0.13, zorder=z - 1)
        wheels = [Rectangle((sx * 0.16 - 0.065, sy * (Wd / 2) - 0.045), 0.13, 0.09, fc="#20262E", ec="none", zorder=z)
                  for sx in (-1, 1) for sy in (-1, 1)]
        chassis = FancyBboxPatch((-L / 2, -Wd / 2 + 0.035), L, Wd - 0.07, boxstyle="round,pad=0,rounding_size=0.05",
                                 fc=body, ec="#1B2430", lw=1.0, zorder=z + 1)
        deck = FancyBboxPatch((-0.15, -0.09), 0.22, 0.18, boxstyle="round,pad=0,rounding_size=0.025",
                              fc="#2A313B", ec="none", zorder=z + 2)
        lidar = Circle((-0.04, 0), 0.045, fc="#E8EDF2", ec="#2A313B", lw=0.8, zorder=z + 3)
        nose = Polygon([(0.22, 0), (0.13, 0.07), (0.13, -0.07)], closed=True, fc="white", ec="none", alpha=0.95, zorder=z + 3)
        self.parts = [shadow, *wheels, chassis, deck, lidar, nose]
        for p in self.parts: axis.add_patch(p)
    def place(self, x, y, h):
        tr = Affine2D().rotate(h).translate(x, y) + self.ax.transData
        for p in self.parts: p.set_transform(tr)

# The simulated group is a single reference point; three UGVs are drawn in a ring
# formation around it, leaving the centre slot for the returning rover.
FORMATION = [(1.2, 0.0), (-0.7, 1.1), (-0.7, -1.1)]
def formation_xy(gx, gy):
    c, s = math.cos(GROUP_H), math.sin(GROUP_H)
    return [(gx + c * dx - s * dy, gy + s * dx + c * dy) for dx, dy in FORMATION]

ring = Circle((0, 0), REUNION, fill=True, fc=BLUE, alpha=0.08, ec=BLUE, lw=1.4, ls=(0, (3, 2)), zorder=6)
ax.add_patch(ring)
group_ugvs = [UGV(ax, BLUE, z=8) for _ in FORMATION]
rover_ugv = UGV(ax, YELLOW, z=12)

# vehicle labels on map
rover_label = ax.text(0, 0, "Separated rover", fontsize=12.5, color=INK, weight="bold", zorder=20,
                      bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
group_label = ax.text(0, 0, "UGV group", fontsize=12.5, color=BLUE, weight="bold", zorder=20,
                      bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))

# scale bar + north-free note
sb_x = cx + wspan / 2 - 0.035 * wspan - 7.2; sb_y = cy - hspan / 2 + 0.135 * hspan
ax.plot([sb_x, sb_x + 5], [sb_y, sb_y], color=INK, lw=3, solid_capstyle="butt", zorder=20)
for xx in (sb_x, sb_x + 5): ax.plot([xx, xx], [sb_y - 0.15, sb_y + 0.15], color=INK, lw=2, zorder=20)
ax.text(sb_x + 2.5, sb_y + 0.3, "5 m", ha="center", va="bottom", fontsize=13, color=INK, zorder=20)
ax.text(sb_x + 5.6, sb_y, "Grid: 1 m", ha="left", va="center", fontsize=11.5, color=MUTED, zorder=20)

# map title strip
fig.text(0.018, 0.955, "Top-down overview", fontsize=24, weight="bold", color=INK, va="center")
caption = fig.text(0.018, 0.915, "", fontsize=16, color=MUTED, va="center")

# map legend
lx, ly = 0.018, 0.155
legend_items = [("line", SRC_COL[0], "Rover path · bridged network command"),
                ("line", SRC_COL[1], "Rover path · control network command"),
                ("line", SRC_COL[2], "Rover path · geometric pursuit command"),
                ("line", BLUE, "Group path (dashed: still ahead)"),
                ("diamond", BLUE, "Received beacon (noisy group position)"),
                ("plus", SRC_COL[2], "Forecast intercept point"),
                ("ring", BLUE, "Reunion zone: 0.45 m around group centre")]
lg_bg = FancyBboxPatch((lx - 0.006, ly - 0.135), 0.245, 0.152, transform=fig.transFigure, boxstyle="round,pad=0.004",
                       fc="white", ec=GRID_MAJOR, alpha=0.92, zorder=30)
fig.patches.append(lg_bg)
for i, (kind, col, label) in enumerate(legend_items):
    yy = ly - i * 0.0205
    if kind == "line":
        fig.lines.append(plt.Line2D([lx, lx + 0.018], [yy, yy], transform=fig.transFigure, color=col, lw=3, zorder=31,
                                    ls=(0, (3, 2)) if "Group" in label else "-"))
    elif kind == "diamond":
        fig.lines.append(plt.Line2D([lx + 0.009], [yy], transform=fig.transFigure, marker="D", ms=7, color=col, mec="white", zorder=31))
    elif kind == "plus":
        fig.lines.append(plt.Line2D([lx + 0.009], [yy], transform=fig.transFigure, marker="+", ms=12, mew=2.2, color=col, zorder=31))
    else:
        fig.lines.append(plt.Line2D([lx + 0.009], [yy], transform=fig.transFigure, marker="o", ms=10, mfc="none", mew=1.5, mec=col, ls="", zorder=31))
    fig.text(lx + 0.024, yy, label, fontsize=11.5, color=INK, va="center", zorder=31)

# ---------- side panel
px0 = MAP_W
panel = Rectangle((px0, 0), 1 - px0, 1, transform=fig.transFigure, fc=PANEL, ec="none", zorder=-5)
fig.patches.append(panel)
fig.lines.append(plt.Line2D([px0, px0], [0, 1], transform=fig.transFigure, color=GRID_MAJOR, lw=1.2))
PX = px0 + 0.018
fig.text(PX, 0.955, "PergaRallyNet", fontsize=26, weight="bold", color=INK, va="center")
fig.text(PX, 0.918, "Simulated UGV reunion · CPU simulation", fontsize=13.5, color=MUTED, va="center")

def label(y, txt): fig.text(PX, y, txt.upper(), fontsize=10.5, color=MUTED, weight="bold", va="center")
label(0.862, "Simulation time")
t_text = fig.text(PX, 0.822, "", fontsize=36, weight="bold", color=INK, va="center")
fig.text(PX + 0.16, 0.822, f"Playback {SPEED:g}×", fontsize=13, color=MUTED, va="center")

label(0.765, "Distance to group")
d_text = fig.text(PX, 0.728, "", fontsize=28, weight="bold", color=INK, va="center")

label(0.672, "Executed command")
cmd_chip = FancyBboxPatch((PX, 0.613), 0.245, 0.04, transform=fig.transFigure, boxstyle="round,pad=0.004",
                          fc=SRC_COL[0], ec="none")
fig.patches.append(cmd_chip)
cmd_text = fig.text(PX + 0.012, 0.633, "", fontsize=16, weight="bold", color="white", va="center")

label(0.565, "Beacon")
beacon_text = fig.text(PX, 0.532, "", fontsize=15, color=INK, va="center")

label(0.475, "Command share so far")
share_bars, share_texts = [], []
for i in range(3):
    yy = 0.44 - i * 0.034
    fig.text(PX, yy, SRC_NAME[i], fontsize=12.5, color=INK, va="center")
    bg = Rectangle((PX + 0.105, yy - 0.008), 0.11, 0.016, transform=fig.transFigure, fc="#EDF0F3", ec="none")
    fg = Rectangle((PX + 0.105, yy - 0.008), 0.0, 0.016, transform=fig.transFigure, fc=SRC_COL[i], ec="none")
    fig.patches += [bg, fg]; share_bars.append(fg)
    share_texts.append(fig.text(PX + 0.221, yy, "", fontsize=12.5, color=INK, va="center", ha="left"))

# zoom inset
label(0.318, "Close-up around the rover (4 m window)")
axz = fig.add_axes([PX, 0.1, 0.255, 0.2]); axz.set_facecolor(BG); axz.set_zorder(10)
axz.set_xticks([]); axz.set_yticks([])
for sp in axz.spines.values(): sp.set_color(GRID_MAJOR)
ZW = 4.0; zasp = (0.255 * W) / (0.2 * H)
zgrid = []
zrover_trail = LineCollection([], linewidths=3.0, zorder=3, capstyle="round"); axz.add_collection(zrover_trail)
zgroup_trail, = axz.plot([], [], color=BLUE, lw=2.2, alpha=0.75, zorder=2)
zring = Circle((0, 0), REUNION, fill=True, fc=BLUE, alpha=0.08, ec=BLUE, lw=1.4, ls=(0, (3, 2)), zorder=6); axz.add_patch(zring)
zgroup = [UGV(axz, BLUE, z=8) for _ in FORMATION]
zrover = UGV(axz, YELLOW, z=12)
ztarget, = axz.plot([], [], marker="+", ms=16, mew=2.4, color=SRC_COL[2], zorder=13)
zbeacon = axz.scatter([], [], s=50, marker="D", zorder=4, edgecolors="white", linewidths=0.8, c=BLUE)
for v in np.arange(math.floor(allp[:, 0].min()) - 5, allp[:, 0].max() + 6):
    axz.axvline(v, color=GRID_MINOR, lw=0.7, zorder=0)
for v in np.arange(math.floor(allp[:, 1].min()) - 5, allp[:, 1].max() + 6):
    axz.axhline(v, color=GRID_MINOR, lw=0.7, zorder=0)

meta = (f"Hybrid selector · IMM intercept forecast · checkpoint seed {ep['model_seed']}\n"
        f"Straight course · clean channel · beacon noise {ep['row']['noise_std_m']} m\n"
        f"Scenario seed {ep['row']['seed']} · {ep['offset']} m start offset · beacon every 5 s")
fig.text(PX, 0.045, meta, fontsize=10.5, color=MUTED, va="center", linespacing=1.5)

# timeline under the map
tl_ax = fig.add_axes([0.27, 0.022, MAP_W - 0.285, 0.03]); tl_ax.set_xlim(0, T_END); tl_ax.set_ylim(0, 1)
tl_ax.axis("off")
for i in range(N):
    tl_ax.add_patch(Rectangle((i * DT, 0.35), DT, 0.3, fc=SRC_COL[source[i]], ec="none", alpha=0.22))
tl_prog = [tl_ax.add_patch(Rectangle((i * DT, 0.35), DT, 0.3, fc=SRC_COL[source[i]], ec="none", visible=False)) for i in range(N)]
for bt in beacon_t:
    tl_ax.plot([bt, bt], [0.15, 0.85], color=BLUE, lw=1.2, alpha=0.6)
tl_head, = tl_ax.plot([0, 0], [0.0, 1.0], color=INK, lw=2.2)
fig.text(0.27, 0.062, "Episode timeline · color = executed command · blue ticks = beacons", fontsize=11, color=MUTED, va="center")

done_card = fig.text(MAP_W * 0.66, 0.865, "", fontsize=24, weight="bold", color="white", ha="center", va="center", zorder=50,
                     bbox=dict(boxstyle="round,pad=0.7", fc="#1E9E5A", ec="none", alpha=0.95))
done_card.set_visible(False)

def phase_caption(t, dist, ended):
    if ended: return "The rover rejoined the group inside the 0.45 m reunion radius."
    if t < 4: return "The rover starts far from a moving UGV group and only receives a beacon every 5 s."
    if dist > 6: return "The selector picks one wheel command per step and steers toward the forecast intercept."
    if dist > 2: return "Closing in: the geometric pursuit command takes over near the group."
    return "Final approach to the moving group."

def draw(t, hold=0.0):
    t = min(t, T_END)
    k = min(int(round(t / DT)), N)
    ended = t >= T_END - 1e-9
    rp = interp(rover_xy, t); rh = interp_angle(rover_h, t); gp = interp(group_xy, t)
    rover_ugv.place(*rp, rh); zrover.place(*rp, rh)
    for u, zu, (fx, fy) in zip(group_ugvs, zgroup, formation_xy(*gp)):
        u.place(fx, fy, GROUP_H); zu.place(fx, fy, GROUP_H)
    ring.center = gp; zring.center = gp
    # trails
    kk = min(int(t / DT), N - 1)
    pts = np.vstack([rover_xy[:kk + 1], rp])
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    cols = [SRC_COL[source[min(i, N - 1)]] for i in range(len(segs))]
    rover_trail.set_segments(segs); rover_trail.set_color(cols)
    zrover_trail.set_segments(segs); zrover_trail.set_color(cols)
    gpts = np.vstack([group_xy[:kk + 1], gp])
    group_trail.set_data(gpts[:, 0], gpts[:, 1]); zgroup_trail.set_data(gpts[:, 0], gpts[:, 1])
    # beacons
    seen = beacon_t <= t + 1e-9
    bxy = beacon_xy[seen]
    if len(bxy):
        age = t - beacon_t[seen]
        alpha = np.clip(1 - age / 30, 0.25, 1)
        rgba = np.array([matplotlib.colors.to_rgba(BLUE, a) for a in alpha])
        beacon_scatter.set_offsets(bxy); beacon_scatter.set_facecolors(rgba)
        zbeacon.set_offsets(bxy)
        last_age = age[-1]; last_xy = bxy[-1]
    else:
        beacon_scatter.set_offsets(np.empty((0, 2))); zbeacon.set_offsets(np.empty((0, 2))); last_age = None
    if last_age is not None and last_age < 1.6 and not ended:
        f = last_age / 1.6
        pulse.center = last_xy; pulse.set_radius(0.2 + 2.2 * f); pulse.set_alpha(0.9 * (1 - f))
        pulse2.center = last_xy; pulse2.set_radius(0.1 + 1.2 * f); pulse2.set_alpha(0.7 * (1 - f))
    else:
        pulse.set_alpha(0); pulse2.set_alpha(0)
    # forecast target
    ti = min(kk, N - 1)
    if target_ok[ti] and not ended:
        tp = target_xy[ti]
        target_mark.set_data([tp[0]], [tp[1]]); target_ring.set_data([tp[0]], [tp[1]])
        target_line.set_data([rp[0], tp[0]], [rp[1], tp[1]]); ztarget.set_data([tp[0]], [tp[1]])
    else:
        for a in (target_mark, target_ring, target_line, ztarget): a.set_data([], [])
    # labels
    u = (rp - gp) / max(np.hypot(*(rp - gp)), 1e-6)
    rover_label.set_position((rp[0], rp[1] + 0.8)); rover_label.set_ha("center"); rover_label.set_va("bottom")
    nrm = np.array([-math.sin(GROUP_H), math.cos(GROUP_H)])
    side = 1.0 if np.dot(rp - gp, nrm) >= 0 else -1.0
    gl = gp - side * 2.6 * nrm
    group_label.set_position((gl[0], gl[1])); group_label.set_ha("center"); group_label.set_va("center")
    rover_label.set_visible(not ended)
    # zoom window
    zc = rp if np.hypot(*(rp - gp)) > 2.5 else (rp + gp) / 2
    axz.set_xlim(zc[0] - ZW / 2 * zasp, zc[0] + ZW / 2 * zasp); axz.set_ylim(zc[1] - ZW / 2, zc[1] + ZW / 2)
    axz.set_aspect("equal")
    # HUD
    dist = float(np.hypot(*(rp - gp)))
    t_text.set_text(f"{t:.1f} s")
    d_text.set_text(f"{dist:.1f} m" if not ended else f"{res['closest_m']:.2f} m")
    src = source[ti]
    if ended:
        cmd_chip.set_facecolor("#1E9E5A"); cmd_text.set_text("Reunited · episode ends")
    else:
        cmd_chip.set_facecolor(SRC_COL[src]); cmd_text.set_text(SRC_NAME[src])
    if last_age is None: beacon_text.set_text("Waiting for the first beacon")
    elif last_age < 1.6 and not ended: beacon_text.set_text(f"Beacon received at {beacon_t[seen][-1]:.0f} s")
    else: beacon_text.set_text(f"Last beacon {last_age:.1f} s ago · {seen.sum()} received")
    counts = np.bincount(source[:max(kk, 1)], minlength=3)
    shares = counts / counts.sum()
    for i in range(3):
        share_bars[i].set_width(0.11 * shares[i]); share_texts[i].set_text(f"{100 * shares[i]:.0f}%")
    caption.set_text(phase_caption(t, dist, ended))
    for i, r in enumerate(tl_prog): r.set_visible(i < kk or ended)
    tl_head.set_data([t, t], [0, 1])
    if ended:
        done_card.set_text(f"Reunited at {T_END:.1f} s")
        done_card.set_visible(True); done_card.set_alpha(min(1, hold / 0.4))
        done_card.get_bbox_patch().set_alpha(0.95 * min(1, hold / 0.4))
    else:
        done_card.set_visible(False)

if PREVIEW:
    for tt in PREVIEW:
        tv = float(tt); draw(tv, hold=1.0)
        fig.savefig(f"preview_{tv:05.1f}.png", dpi=100, facecolor=BG)
    sys.exit()

INTRO_HOLD = 1.5; END_HOLD = 3.5
frames = []
n_intro = int(INTRO_HOLD * FPS); n_run = int(math.ceil(T_END / SPEED * FPS)); n_end = int(END_HOLD * FPS)
proc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(FPS),
                         "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p",
                         "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
def emit():
    fig.canvas.draw(); proc.stdin.write(bytes(fig.canvas.buffer_rgba()))
for i in range(n_intro): draw(0.0); emit()
for i in range(n_run): draw(min(i * SPEED / FPS, T_END)); emit()
for i in range(n_end): draw(T_END, hold=i / FPS); emit()
proc.stdin.close(); proc.wait()
print("frames", n_intro + n_run + n_end)
