"""Side-by-side video (one panel per arm of arms.py), Fig. 9-style frame strips and a command-tracking plot from the
trajectories that ``rollout.py --mode record`` saves (results/video/<run>_traj.npz).

The motion is the Isaac Lab simulation; only the drawing is done by MuJoCo (Unitree Go1 model from
mujoco_menagerie), because Isaac Sim 5.1's RTX renderer segfaults on NVIDIA driver 595.x. Before rendering, the
script checks that MuJoCo's forward kinematics put the feet where Isaac Lab had them.

Picks, per arm, the seed with the highest vanilla-reward return in results/eval/*_<EVAL_TAG>.json unless --<arm> names
a run (e.g. --bfexp bfexp_s2). Run with the ``mjrender`` conda env:
  MUJOCO_GL=egl ~/miniconda3/envs/mjrender/bin/python make_video.py
"""

import argparse
import glob
import json
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from arms import ARMS, EVAL_TAG, REF  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("BF_RESULTS", os.path.join(HERE, "results"))
VID = os.path.join(RES, "video")
SCENE = os.path.join(HERE, "third_party", "mujoco_menagerie", "unitree_go1", "scene.xml")
W, H = 640, 480
N_STRIP, STRIP_DT, STRIP_T0 = 10, 0.4, 1.2  # Fig. 9: 10 frames 0.4 s apart, from the start of the forward walk


def best(arm):
    scores = {}
    for f in glob.glob(os.path.join(RES, "eval", f"{arm}_s*_{EVAL_TAG}.json")):
        scores[os.path.basename(f).replace(f"_{EVAL_TAG}.json", "")] = json.load(open(f))["vanilla_return"]
    if not scores:
        raise SystemExit(f"no eval results for {arm}; pass --{arm}")
    return max(scores, key=scores.get)


def font(size):
    p = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    return ImageFont.truetype(p, size) if os.path.exists(p) else ImageFont.load_default()


def cmd_text(c):
    vx, vy, wz, pitch, height = c
    s = f"cmd  vx {vx:+.1f} m/s   vy {vy:+.1f} m/s   yaw {wz:+.1f} rad/s"
    if np.isfinite(pitch):  # NaN: the task has no pitch / height command (batch 5)
        s += f"   pitch {pitch:+.1f} rad   height {height:.2f} m"
    return s


def label(frame, title, sub, cmd):
    im = Image.fromarray(frame)
    top, bot = 56, 26
    out = Image.new("RGB", (im.width, im.height + top + bot), (24, 24, 24))
    out.paste(im, (0, top))
    d = ImageDraw.Draw(out)
    d.text((14, 6), title, fill=(255, 255, 255), font=font(24))
    d.text((14, 34), sub, fill=(190, 190, 190), font=font(14))
    d.text((14, top + im.height + 5), cmd, fill=(220, 220, 220), font=font(13))
    return np.asarray(out)


class Replay:
    """Puts a recorded Isaac Lab state into the MuJoCo Go1 model and renders it with a tracking camera."""

    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(SCENE)
        # the menagerie scene is dim; brighter headlight and a lighter body so the gait reads in small frames
        self.m.vis.headlight.ambient[:] = 0.45
        self.m.vis.headlight.diffuse[:] = 0.8
        self.m.mat_rgba[self.m.material("dark").id, :3] = 0.38
        self.d = mujoco.MjData(self.m)
        self.r = mujoco.Renderer(self.m, H, W)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.7, 135.0, -18.0
        self.sites = [self.m.site(n).id for n in ("FR", "FL", "RR", "RL")]

    def qadr(self, names):
        return [self.m.jnt_qposadr[self.m.joint(str(n)).id] for n in names]

    def set_state(self, tr, i, qadr):
        self.d.qpos[:3] = tr["root_pos"][i]
        self.d.qpos[3:7] = tr["root_quat"][i]
        self.d.qpos[qadr] = tr["joint_pos_sdk"][i]
        mujoco.mj_kinematics(self.m, self.d)

    def foot_error(self, tr):
        """Max distance between MuJoCo foot sites and Isaac Lab foot bodies over the trajectory (m)."""
        qadr = self.qadr(tr["joint_names_sdk"])
        err = 0.0
        for i in range(len(tr["t"])):
            self.set_state(tr, i, qadr)
            mj = self.d.site_xpos[self.sites]
            err = max(err, float(np.linalg.norm(mj - tr["feet_pos"][i], axis=1).max()))
        return err

    def render(self, tr):
        qadr = self.qadr(tr["joint_names_sdk"])
        look = tr["root_pos"][0].copy()
        frames = []
        for i in range(len(tr["t"])):
            self.set_state(tr, i, qadr)
            look = 0.9 * look + 0.1 * tr["root_pos"][i]  # smoothed follow, keeps the gait visible
            self.cam.lookat[:] = [look[0], look[1], 0.25]
            self.r.update_scene(self.d, camera=self.cam)
            frames.append(self.r.render().copy())
        return frames

    def render_side(self, tr, idx):
        """Close side view centred on the robot, for the Fig. 9 stills."""
        qadr = self.qadr(tr["joint_names_sdk"])
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance, cam.azimuth, cam.elevation = 1.4, 90.0, -8.0
        out = []
        for i in idx:
            self.set_state(tr, i, qadr)
            cam.lookat[:] = [tr["root_pos"][i][0], tr["root_pos"][i][1], 0.2]
            self.r.update_scene(self.d, camera=cam)
            out.append(self.r.render().copy())
        return out

    def close(self):
        self.r.close()


def to_webm(mp4):
    """VP9 copy of an mp4: Ubuntu's stock player (Totem) has no H.264 decoder without gstreamer1.0-libav."""
    import subprocess

    import imageio_ffmpeg

    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", mp4, "-c:v", "libvpx-vp9",
                    "-b:v", "0", "-crf", "32", "-row-mt", "1", "-deadline", "good", "-cpu-used", "4", "-an",
                    mp4[:-4] + ".webm"], check=True)


def pitch_from_gravity(g):
    # rollout's desired gravity for a pitch command p is (-sin p, 0, -cos p): positive p = nose up
    return np.arctan2(-g[:, 0], -g[:, 2])


def tracking_plot(trs, runs, path):
    panels = [
        ("Forward velocity", "m/s", lambda t: t["lin_vel_b"][:, 0], 0),
        ("Lateral velocity", "m/s", lambda t: t["lin_vel_b"][:, 1], 1),
        ("Yaw rate", "rad/s", lambda t: t["ang_vel_b"][:, 2], 2),
        ("Body pitch", "rad", lambda t: pitch_from_gravity(t["projected_gravity"]), 3),
        ("Base height", "m", lambda t: t["root_pos"][:, 2], 4),
    ]
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 2.2 * len(panels)), sharex=True, constrained_layout=True)
    for ax, (title, unit, fn, ci) in zip(axes, panels):
        t0 = next(iter(trs.values()))
        if np.isfinite(t0["cmd"][:, ci]).any():
            ax.plot(t0["t"], t0["cmd"][:, ci], color="#555555", lw=1.2, ls=":", label="command")
        else:
            title += " (not commanded in this task)"
        for arm, tr in trs.items():
            st = ARMS[arm]
            ax.plot(tr["t"], fn(tr), color=st["color"], ls=st["ls"], lw=1.4, label=f"{st['title']} ({runs[arm]})")
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_ylabel(unit)
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Fixed command script, nominal physics (the run shown in the video)", fontsize=12)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=170)
    plt.close(fig)
    print("wrote", f"{path}.png")


def main():
    global RES, VID
    p = argparse.ArgumentParser()
    for arm in ARMS:
        p.add_argument(f"--{arm}", default=None)
    p.add_argument("--traj_dir", default=None, help="folder of the <run>_traj.npz files and the per-run videos (default results/video)")
    p.add_argument("--out_dir", default=None, help="folder of the side-by-side video and the figures (default results)")
    a = vars(p.parse_args())
    VID, RES = a.pop("traj_dir") or VID, a.pop("out_dir") or RES
    runs = {arm: a[arm] or best(arm) for arm in ARMS}
    print("using", runs)
    trs = {k: dict(np.load(os.path.join(VID, f"{v}_traj.npz"))) for k, v in runs.items()}

    dt = float(trs[REF]["dt"])
    idx = [int(round((STRIP_T0 + c * STRIP_DT) / dt)) - 1 for c in range(N_STRIP)]
    rep = Replay()
    frames, stills = {}, {}
    for arm, tr in trs.items():
        err = rep.foot_error(tr)
        print(f"{runs[arm]}: max |foot_mujoco - foot_isaaclab| = {err * 1000:.1f} mm")
        assert err < 0.02, "MuJoCo kinematics do not match the Isaac Lab trajectory"
        frames[arm] = rep.render(tr)
        stills[arm] = rep.render_side(tr, idx)
    rep.close()

    fps = round(1.0 / float(trs[REF]["dt"]))
    subs = {k: f"{runs[k]}  |  falls: {int(trs[k]['falls'])}  |  Isaac Lab physics, MuJoCo replay" for k in runs}
    for arm, fr in frames.items():  # per-run videos
        w = imageio.get_writer(os.path.join(VID, f"{runs[arm]}.mp4"), fps=fps, codec="libx264", quality=8)
        for i, f in enumerate(fr):
            w.append_data(label(f, ARMS[arm]["title"], subs[arm], cmd_text(trs[arm]["cmd"][i])))
        w.close()
        to_webm(os.path.join(VID, f"{runs[arm]}.mp4"))
    out = os.path.join(RES, "vanilla_vs_barrier.mp4")
    w = imageio.get_writer(out, fps=fps, codec="libx264", quality=8, macro_block_size=8)
    for i in range(min(len(f) for f in frames.values())):
        c = cmd_text(trs[REF]["cmd"][i])
        panels = []
        for arm in runs:
            if panels:
                panels.append(np.full((panels[0].shape[0], 8, 3), 255, np.uint8))
            panels.append(label(frames[arm][i], ARMS[arm]["title"], subs[arm], c))
        w.append_data(np.concatenate(panels, axis=1))
    w.close()
    to_webm(out)
    print("wrote", out, "and .webm")

    # Fig. 9: BF policies on top, vanilla at the bottom, frames 0.4 s apart
    rows = [(arm, ARMS[arm]["label"].replace(" Policy", " policy")) for arm in runs if arm != REF]
    rows.append((REF, ARMS[REF]["label"].replace(" Policy", " policy")))
    fig, axes = plt.subplots(len(rows), N_STRIP, figsize=(2.0 * N_STRIP, 1.95 * len(rows)), constrained_layout=True,
                             squeeze=False)
    for r, (arm, name) in enumerate(rows):
        for c, i in enumerate(idx):
            ax = axes[r, c]
            ax.imshow(stills[arm][c][70:410, 80:560])
            ax.set_xticks([])
            ax.set_yticks([])
            if r == len(rows) - 1:
                ax.set_xlabel(f"t = {trs[arm]['t'][i]:.1f} s", fontsize=9)
        axes[r, 0].set_ylabel(name.replace(" (", "\n(") + f"\n{runs[arm]}", fontsize=8)
    fig.suptitle("Forward walk at 1.0 m/s, frames 0.4 s apart (top: BF-reward policies, bottom: vanilla)", fontsize=12)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(RES, f"fig9_frames.{ext}"), dpi=150)
    plt.close(fig)
    print("wrote", os.path.join(RES, "fig9_frames.png"))

    tracking_plot(trs, runs, os.path.join(RES, "video_command_tracking"))


if __name__ == "__main__":
    main()
