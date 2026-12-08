"""Pick a push goal on the room map: press on the floor plan where the box should end, drag toward the direction its
front (+x of the goal) should face, release. Prints the --goal_map arguments for run_push.py / onboard.sh.

    uv run --extra video python deploy/lidar/pick_goal.py logs/real/F_mapa/mapa1_map.npz [--box 0.23]
"""
import argparse
import math

import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("map")
ap.add_argument("--box", type=float, default=0.23, help="box side to draw [m]")
a = ap.parse_args()
mp = np.load(a.map)
res = 0.04
occ, org = mp["occ"], mp["origin"]
ii, jj = np.nonzero(occ)
plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 12})
fig, ax = plt.subplots(figsize=(10, 7))
ax.scatter(org[0] + (ii + 0.5) * res, org[1] + (jj + 0.5) * res, s=4, c="0.25", marker="s")
ax.plot(0, 0, "o", color=(0.25, 0.45, 0.78))
ax.annotate("", (0.4, 0), (0, 0), arrowprops=dict(arrowstyle="-|>", color=(0.25, 0.45, 0.78), lw=2))
ax.text(0.05, 0.1, "where the map was made", color=(0.25, 0.45, 0.78), fontsize=10)
ax.set_aspect("equal")
ax.grid(True, color="0.9")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.set_title("Press on the goal, drag toward where the box front should face, release")
state = {"p0": None, "art": []}


def draw(p0, yaw):
    for art in state["art"]:
        art.remove()
    c, s, h = math.cos(yaw), math.sin(yaw), a.box / 2
    sq = np.array([[h, h], [-h, h], [-h, -h], [h, -h], [h, h]]) @ np.array([[c, s], [-s, c]]) + p0
    state["art"] = [ax.plot(sq[:, 0], sq[:, 1], color=(0.3, 0.62, 0.42), lw=2)[0],
                    ax.annotate("", (p0[0] + 0.3 * c, p0[1] + 0.3 * s), tuple(p0),
                                arrowprops=dict(arrowstyle="-|>", color=(0.3, 0.62, 0.42), lw=2))]
    fig.canvas.draw_idle()


def press(e):
    if e.inaxes:
        state["p0"] = np.array([e.xdata, e.ydata])
        draw(state["p0"], 0.0)


def move(e):
    if state["p0"] is not None and e.inaxes:
        d = np.array([e.xdata, e.ydata]) - state["p0"]
        if np.linalg.norm(d) > 0.05:
            draw(state["p0"], math.atan2(d[1], d[0]))


def release(e):
    if state["p0"] is None or not e.inaxes:
        return
    d = np.array([e.xdata, e.ydata]) - state["p0"]
    yaw = math.atan2(d[1], d[0]) if np.linalg.norm(d) > 0.05 else 0.0
    p0 = state["p0"]
    draw(p0, yaw)
    ax.set_title(f"goal ({p0[0]:.2f}, {p0[1]:.2f}), {math.degrees(yaw):.0f} deg  (close the window to finish)")
    print(f"--goal_map {p0[0]:.3f} {p0[1]:.3f} {yaw:.3f}", flush=True)
    state["p0"] = None


fig.canvas.mpl_connect("button_press_event", press)
fig.canvas.mpl_connect("motion_notify_event", move)
fig.canvas.mpl_connect("button_release_event", release)
plt.show()
