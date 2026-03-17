#!/usr/bin/env python3
"""Minimal random-goal planner validation for GEAR-SONIC ZMQ manager mode.

Workflow:
1) Start sim + deploy with --input-type zmq_manager and --output-type zmq/all.
2) Run this script.
3) Press 'g' to sample a random XY translation goal from the current base pose.
4) Script sends planner commands until the robot reaches the goal threshold.

Keys:
- g : sample new random goal and start navigating
- x : emergency stop (send stop command once)
- q : quit script (send idle before exit)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import select
import sys
import termios
import time
import tty
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import msgpack
import zmq

# Reuse official packed-message builders from this repo.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gear_sonic.utils.teleop.zmq.zmq_planner_sender import (  # noqa: E402
    build_command_message,
    build_planner_message,
)


@dataclass
class Pose2D:
    x: float
    y: float


class KeyReader:
    """Non-blocking single-key reader for UNIX terminals."""

    def __init__(self) -> None:
        self._fd = sys.stdin.fileno()
        self._old = termios.tcgetattr(self._fd)

    def __enter__(self) -> "KeyReader":
        tty.setcbreak(self._fd)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old)

    def read_key(self) -> Optional[str]:
        ready, _, _ = select.select([sys.stdin], [], [], 0.0)
        if not ready:
            return None
        ch = sys.stdin.read(1)
        return ch if ch else None


def normalize_xy(dx: float, dy: float) -> tuple[float, float]:
    n = math.hypot(dx, dy)
    if n < 1e-8:
        return 0.0, 0.0
    return dx / n, dy / n


def normalize_vec2(x: float, y: float) -> tuple[float, float]:
    n = math.hypot(x, y)
    if n < 1e-8:
        return 1.0, 0.0
    return x / n, y / n


def build_linear_waypoints(start: Pose2D, goal: Pose2D, interp_steps: int) -> list[Pose2D]:
    """Build waypoint list from start->goal with N intermediate points."""
    steps = max(0, int(interp_steps))
    points: list[Pose2D] = []
    denom = float(steps + 1)
    for i in range(1, steps + 2):
        a = float(i) / denom
        points.append(Pose2D(start.x * (1.0 - a) + goal.x * a, start.y * (1.0 - a) + goal.y * a))
    return points


DEFAULT_VR3_POSITION_LOCAL = [
    0.0903,
    0.1615,
    -0.2411,  # left wrist xyz
    0.1280,
    -0.1522,
    -0.2461,  # right wrist xyz
    0.0241,
    -0.0081,
    0.4028,  # head xyz
]

DEFAULT_VR3_ORIENTATION_LOCAL = [
    0.7295,
    0.3145,
    0.5533,
    -0.2506,  # left wrist quat wxyz
    0.7320,
    -0.2639,
    0.5395,
    0.3217,  # right wrist quat wxyz
    0.9991,
    0.0110,
    0.0402,
    -0.0002,  # head quat wxyz
]

# Keep this consistent with deploy-side GatherVR3PointPosition offsets.
VR3_OFFSETS_LOCAL = {
    "left_hand": [0.18, -0.025, 0.0],
    "right_hand": [0.18, 0.025, 0.0],
    "head": [0.0, 0.0, 0.35],
}


def quat_conjugate_wxyz(q: list[float]) -> list[float]:
    return [float(q[0]), -float(q[1]), -float(q[2]), -float(q[3])]


def quat_mul_wxyz(qa: list[float], qb: list[float]) -> list[float]:
    wa, xa, ya, za = qa
    wb, xb, yb, zb = qb
    return [
        wa * wb - xa * xb - ya * yb - za * zb,
        wa * xb + xa * wb + ya * zb - za * yb,
        wa * yb - xa * zb + ya * wb + za * xb,
        wa * zb + xa * yb - ya * xb + za * wb,
    ]


def quat_rotate_wxyz(q: list[float], v: list[float]) -> list[float]:
    qv = [0.0, float(v[0]), float(v[1]), float(v[2])]
    qc = quat_conjugate_wxyz(q)
    out = quat_mul_wxyz(quat_mul_wxyz(q, qv), qc)
    return [out[1], out[2], out[3]]


def quat_wxyz_to_yaw(q: list[float]) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def _get_body_id(model, candidates: list[str]) -> int:
    import mujoco

    for name in candidates:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id >= 0:
            return int(body_id)
    return -1


def extract_vr3_local_from_qpos(
    qpos36: list[float], model_xml: Path
) -> Optional[tuple[list[float], list[float]]]:
    """Return (vr_3pt_position, vr_3pt_orientation) in root-local frame."""
    try:
        import mujoco
        import numpy as np
    except ImportError:
        return None

    if not model_xml.exists():
        return None

    cache = getattr(extract_vr3_local_from_qpos, "_cache", {})
    model_key = str(model_xml.resolve())
    if model_key in cache:
        model, mj_data = cache[model_key]
    else:
        model = mujoco.MjModel.from_xml_path(str(model_xml))
        mj_data = mujoco.MjData(model)
        cache[model_key] = (model, mj_data)
        setattr(extract_vr3_local_from_qpos, "_cache", cache)

    if model.nq != 36:
        return None

    mj_data.qpos[:] = np.asarray(qpos36, dtype=np.float64)
    mj_data.qvel[:] = 0.0
    mujoco.mj_forward(model, mj_data)

    body_ids = {
        "left_hand": _get_body_id(
            model, ["left_wrist_yaw_link", "left_wrist_pitch_link", "left_wrist_roll_link"]
        ),
        "right_hand": _get_body_id(
            model, ["right_wrist_yaw_link", "right_wrist_pitch_link", "right_wrist_roll_link"]
        ),
        "head": _get_body_id(model, ["head_link", "torso_link"]),
    }
    if any(v < 0 for v in body_ids.values()):
        return None

    root_pos = [float(qpos36[0]), float(qpos36[1]), float(qpos36[2])]
    root_quat = [float(qpos36[3]), float(qpos36[4]), float(qpos36[5]), float(qpos36[6])]
    root_quat_inv = quat_conjugate_wxyz(root_quat)

    pos_flat: list[float] = []
    orn_flat: list[float] = []
    for key in ("left_hand", "right_hand", "head"):
        body_id = body_ids[key]
        body_pos = [
            float(mj_data.xpos[body_id][0]),
            float(mj_data.xpos[body_id][1]),
            float(mj_data.xpos[body_id][2]),
        ]
        body_quat = [
            float(mj_data.xquat[body_id][0]),
            float(mj_data.xquat[body_id][1]),
            float(mj_data.xquat[body_id][2]),
            float(mj_data.xquat[body_id][3]),
        ]

        offset_world = quat_rotate_wxyz(body_quat, VR3_OFFSETS_LOCAL[key])
        point_world = [
            body_pos[0] + offset_world[0],
            body_pos[1] + offset_world[1],
            body_pos[2] + offset_world[2],
        ]
        point_rel = [
            point_world[0] - root_pos[0],
            point_world[1] - root_pos[1],
            point_world[2] - root_pos[2],
        ]
        point_local = quat_rotate_wxyz(root_quat_inv, point_rel)
        quat_local = quat_mul_wxyz(root_quat_inv, body_quat)

        pos_flat.extend([float(point_local[0]), float(point_local[1]), float(point_local[2])])
        orn_flat.extend([float(quat_local[0]), float(quat_local[1]), float(quat_local[2]), float(quat_local[3])])

    if len(pos_flat) != 9 or len(orn_flat) != 12:
        return None
    return pos_flat, orn_flat


def build_wrist_condition_vr3_target(
    base_pos: list[float],
    base_orn: list[float],
    forward_offset: float,
    up_offset: float,
    lateral_offset: float,
) -> tuple[list[float], list[float]]:
    """Raise both wrists in root-local frame while keeping head target unchanged."""
    pos = [float(v) for v in base_pos]
    orn = [float(v) for v in base_orn]

    lat = abs(float(lateral_offset))
    fwd = float(forward_offset)
    up = float(up_offset)

    # Left wrist [0:3]
    pos[0] += fwd
    pos[1] += lat
    pos[2] += up

    # Right wrist [3:6]
    pos[3] += fwd
    pos[4] -= lat
    pos[5] += up
    return pos, orn


def build_target_point_overrides_with_vr3_condition(
    base_qpos36: list[float],
    goal_xy: tuple[float, float],
    vr3_pos_local: Optional[list[float]],
) -> tuple[list[float], Optional[dict[str, list[float]]]]:
    dx = float(goal_xy[0] - base_qpos36[0])
    dy = float(goal_xy[1] - base_qpos36[1])
    goal_qpos = shift_qpos_xy(base_qpos36, dx, dy)
    target_points: Optional[dict[str, list[float]]] = None

    if vr3_pos_local is not None and len(vr3_pos_local) == 9:
        target_points = {}
        root_pos = [float(goal_qpos[0]), float(goal_qpos[1]), float(goal_qpos[2])]
        root_quat = [float(goal_qpos[3]), float(goal_qpos[4]), float(goal_qpos[5]), float(goal_qpos[6])]

        lh_local = [float(vr3_pos_local[0]), float(vr3_pos_local[1]), float(vr3_pos_local[2])]
        rh_local = [float(vr3_pos_local[3]), float(vr3_pos_local[4]), float(vr3_pos_local[5])]
        hd_local = [float(vr3_pos_local[6]), float(vr3_pos_local[7]), float(vr3_pos_local[8])]

        lh_world = quat_rotate_wxyz(root_quat, lh_local)
        rh_world = quat_rotate_wxyz(root_quat, rh_local)
        hd_world = quat_rotate_wxyz(root_quat, hd_local)

        target_points["left_hand"] = [
            float(root_pos[0] + lh_world[0]),
            float(root_pos[1] + lh_world[1]),
            float(root_pos[2] + lh_world[2]),
        ]
        target_points["right_hand"] = [
            float(root_pos[0] + rh_world[0]),
            float(root_pos[1] + rh_world[1]),
            float(root_pos[2] + rh_world[2]),
        ]
        target_points["head"] = [
            float(root_pos[0] + hd_world[0]),
            float(root_pos[1] + hd_world[1]),
            float(root_pos[2] + hd_world[2]),
        ]
    return goal_qpos, target_points


def build_qpos_from_debug(data: dict, suffix: str) -> Optional[list[float]]:
    bt = data.get(f"base_trans_{suffix}", None)
    bq = data.get(f"base_quat_{suffix}", None)
    jq = data.get(f"body_q_{suffix}", None)
    if not (isinstance(bt, (list, tuple)) and len(bt) >= 3):
        return None
    if not (isinstance(bq, (list, tuple)) and len(bq) >= 4):
        return None
    if not (isinstance(jq, (list, tuple)) and len(jq) >= 29):
        return None
    qpos = list(bt[:3]) + list(bq[:4]) + list(jq[:29])
    if len(qpos) != 36:
        return None
    return [float(v) for v in qpos]


def build_measured_qpos_from_debug(data: dict) -> Optional[list[float]]:
    # `base_trans_measured` is not a reliable world pose in this stack.
    # Use planner/world base translation (`base_trans_target`) + measured base quat/body joints.
    bt = data.get("base_trans_target", None)
    bq = data.get("base_quat_measured", None)
    jq = data.get("body_q_measured", None)
    if not (isinstance(bt, (list, tuple)) and len(bt) >= 3):
        return None
    if not (isinstance(bq, (list, tuple)) and len(bq) >= 4):
        # Fallback to target quaternion if measured quaternion is absent.
        bq = data.get("base_quat_target", None)
    if not (isinstance(bq, (list, tuple)) and len(bq) >= 4):
        return None
    if not (isinstance(jq, (list, tuple)) and len(jq) >= 29):
        return None
    qpos = list(bt[:3]) + list(bq[:4]) + list(jq[:29])
    if len(qpos) != 36:
        return None
    return [float(v) for v in qpos]


def _get_body_point(model, data, candidates: list[str]) -> Optional[list[float]]:
    # Lazy import to keep startup fast and avoid hard dependency when plotting is disabled.
    import mujoco

    for name in candidates:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id >= 0:
            p = data.xpos[body_id]
            return [float(p[0]), float(p[1]), float(p[2])]
    return None


def extract_five_points_world_from_qpos(qpos36: list[float], model_xml: Path) -> Optional[dict[str, list[float]]]:
    try:
        import mujoco
        import numpy as np
    except ImportError as e:
        print(f"[WARN] Skip point extraction: missing dependency ({e}).")
        return None

    if not model_xml.exists():
        print(f"[WARN] Skip point extraction: model xml not found: {model_xml}")
        return None

    cache = getattr(extract_five_points_world_from_qpos, "_cache", {})
    model_key = str(model_xml.resolve())
    if model_key in cache:
        model, mj_data = cache[model_key]
    else:
        model = mujoco.MjModel.from_xml_path(str(model_xml))
        mj_data = mujoco.MjData(model)
        cache[model_key] = (model, mj_data)
        setattr(extract_five_points_world_from_qpos, "_cache", cache)

    if model.nq != 36:
        print(f"[WARN] Skip point extraction: model nq={model.nq}, expected 36")
        return None

    mj_data.qpos[:] = np.asarray(qpos36, dtype=np.float64)
    mj_data.qvel[:] = 0.0
    mujoco.mj_forward(model, mj_data)

    points = {
        "head": _get_body_point(model, mj_data, ["head_link", "torso_link"]),
        "left_hand": _get_body_point(model, mj_data, ["left_wrist_yaw_link", "left_wrist_pitch_link", "left_wrist_roll_link"]),
        "right_hand": _get_body_point(model, mj_data, ["right_wrist_yaw_link", "right_wrist_pitch_link", "right_wrist_roll_link"]),
        "left_foot": _get_body_point(model, mj_data, ["left_ankle_roll_link", "left_ankle_pitch_link"]),
        "right_foot": _get_body_point(model, mj_data, ["right_ankle_roll_link", "right_ankle_pitch_link"]),
    }
    valid_points = {k: v for k, v in points.items() if v is not None}
    if len(valid_points) == 0:
        print("[WARN] Skip point extraction: no valid body points found in model.")
        return None
    return valid_points


def shift_points_to_goal_world(
    current_points_world: dict[str, list[float]],
    current_base_xy: tuple[float, float],
    goal_base_xy: tuple[float, float],
) -> dict[str, list[float]]:
    dx = goal_base_xy[0] - current_base_xy[0]
    dy = goal_base_xy[1] - current_base_xy[1]
    shifted = {}
    for k, p in current_points_world.items():
        shifted[k] = [float(p[0] + dx), float(p[1] + dy), float(p[2])]
    return shifted


def save_target_points(
    points_world: dict[str, list[float]],
    plot_dir: Path,
    mujoco_overlay_json: Optional[Path] = None,
    save_plot: bool = True,
) -> Optional[Path]:
    plot_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time() * 1000)
    json_path = plot_dir / f"target_five_points_{ts}.json"
    plot_path = plot_dir / f"target_five_points_{ts}.png"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(points_world, f, indent=2)
    print(f"[INFO] Saved target 5-point json: {json_path}")

    if mujoco_overlay_json is not None:
        mujoco_overlay_json.parent.mkdir(parents=True, exist_ok=True)
        with mujoco_overlay_json.open("w", encoding="utf-8") as f:
            json.dump(points_world, f, indent=2)
        print(f"[INFO] Updated MuJoCo overlay points: {mujoco_overlay_json}")

    if not save_plot:
        return None

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib not found, skip PNG plotting.")
        return None

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection="3d")
    color_map = {
        "head": "red",
        "left_hand": "red",
        "right_hand": "red",
        "left_foot": "red",
        "right_foot": "red",
    }

    for label, p in points_world.items():
        ax.scatter(p[0], p[1], p[2], s=70, c=color_map.get(label, "black"), label=label)
        ax.text(p[0], p[1], p[2], label, fontsize=8)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Target Robot 5-Point Pose")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)

    print(f"[INFO] Saved target 5-point plot: {plot_path}")
    return plot_path


def save_target_ghost_qpos(
    current_qpos36: list[float],
    current_base_xy: tuple[float, float],
    goal_base_xy: tuple[float, float],
    out_json: Path,
) -> list[float]:
    dx = goal_base_xy[0] - current_base_xy[0]
    dy = goal_base_xy[1] - current_base_xy[1]
    q = [float(v) for v in current_qpos36]
    q[0] += dx
    q[1] += dy
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "qpos": q,
        "frame": "world",
        "timestamp": time.time(),
    }
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[INFO] Updated MuJoCo ghost qpos: {out_json}")
    return q


def shift_qpos_xy(qpos36: list[float], dx: float, dy: float) -> list[float]:
    q = [float(v) for v in qpos36]
    q[0] += float(dx)
    q[1] += float(dy)
    return q


def compute_point_errors(
    target_points: dict[str, list[float]],
    current_points: dict[str, list[float]],
) -> dict[str, float]:
    errors = {}
    vals = []
    for k, tp in target_points.items():
        cp = current_points.get(k)
        if cp is None:
            continue
        ex = tp[0] - cp[0]
        ey = tp[1] - cp[1]
        ez = tp[2] - cp[2]
        d = math.sqrt(ex * ex + ey * ey + ez * ez)
        errors[k] = float(d)
        vals.append(d)
    if vals:
        errors["mean"] = float(sum(vals) / len(vals))
        errors["max"] = float(max(vals))
    else:
        errors["mean"] = -1.0
        errors["max"] = -1.0
    return errors


def write_track_overlay_json(
    out_json: Path,
    target_mode: str,
    target_qpos: Optional[list[float]] = None,
    target_point_overrides: Optional[dict[str, list[float]]] = None,
) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "target_mode": str(target_mode),
        "target_qpos": target_qpos if target_qpos is not None else [],
        "target_point_overrides": target_point_overrides if target_point_overrides is not None else {},
        "timestamp": time.time(),
        "frame": "world",
    }
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def reset_track_overlay_json(out_json: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "target_mode": "none",
        "target_qpos": [],
        "target_point_overrides": {},
        "timestamp": time.time(),
        "frame": "world",
    }
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Random goal validator for ZMQ planner mode")
    p.add_argument("--host", default="127.0.0.1", help="ZMQ host (default: 127.0.0.1)")
    p.add_argument("--in-port", type=int, default=5556, help="Input port for command/planner topics")
    p.add_argument("--out-port", type=int, default=5557, help="Output debug port to subscribe pose")
    p.add_argument("--debug-topic", default="g1_debug", help="Realtime debug topic prefix")
    p.add_argument("--loop-hz", type=float, default=20.0, help="Control send rate")
    p.add_argument("--mode", type=int, default=2, help="Planner locomotion mode (2=walk)")
    p.add_argument("--speed", type=float, default=0.6, help="Target speed (m/s)")
    p.add_argument("--arrive-threshold", type=float, default=0.10, help="Goal XY threshold (m)")
    p.add_argument("--rand-min", type=float, default=0.4, help="Random XY distance min (m)")
    p.add_argument("--rand-max", type=float, default=1.0, help="Random XY distance max (m)")
    p.add_argument("--seed", type=int, default=0, help="Random seed")
    p.add_argument(
        "--goal-bias-deg",
        type=float,
        default=15.0,
        help="Forward-biased side angle in degrees (left-front/right-front).",
    )
    p.add_argument(
        "--goal-jitter-deg",
        type=float,
        default=4.0,
        help="Small random jitter around the side bias in degrees.",
    )
    p.add_argument(
        "--goal-interp-steps",
        type=int,
        default=3,
        help="Number of intermediate XY waypoints between current pose and final G target.",
    )
    p.add_argument(
        "--plot-model-xml",
        default="gear_sonic_deploy/g1/scene_29dof.xml",
        help="(legacy) MuJoCo XML used for offline target-point plotting",
    )
    p.add_argument(
        "--plot-dir",
        default="ydy_scripts/outputs",
        help="Directory to save target 5-point plot/json",
    )
    p.add_argument(
        "--disable-goal-plot",
        action="store_true",
        help="Disable saving PNG plot for target 5-point pose",
    )
    p.add_argument(
        "--mujoco-track-json",
        default="ydy_scripts/outputs/mujoco_target_points_track.json",
        help="Shared JSON for MuJoCo 5-point tracking overlay (target/current/error)",
    )
    p.add_argument(
        "--disable-vr3-wrist-condition",
        action="store_true",
        help="Disable continuous VR3 wrist condition injection.",
    )
    p.add_argument(
        "--wrist-forward-offset",
        type=float,
        default=0.0,
        help="Root-local +X offset (m) added to both wrist targets.",
    )
    p.add_argument(
        "--wrist-up-offset",
        type=float,
        default=0.0,
        help="Root-local +Z offset (m) added to both wrist targets.",
    )
    p.add_argument(
        "--wrist-lateral-offset",
        type=float,
        default=0.00,
        help="Root-local lateral offset (m): +Y for left wrist and -Y for right wrist.",
    )
    p.add_argument(
        "--wrist-forward-step",
        type=float,
        default=0.05,
        help="Per-key increment (m) for H (forward wrist condition).",
    )
    p.add_argument(
        "--wrist-up-step",
        type=float,
        default=0.05,
        help="Per-key increment (m) for J (up wrist condition).",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    model_xml = REPO_ROOT / args.plot_model_xml
    overlay_json = REPO_ROOT / args.mujoco_track_json
    use_vr3_wrist_condition = not args.disable_vr3_wrist_condition

    ctx = zmq.Context.instance()

    # Publisher to ZMQManager input topics (command/planner).
    # ZMQManager subscribers use connect(), so this side must bind().
    pub = ctx.socket(zmq.PUB)
    pub.setsockopt(zmq.SNDHWM, 3)
    pub.setsockopt(zmq.LINGER, 0)
    pub.bind(f"tcp://*:{args.in_port}")

    # Subscriber to realtime debug output from deploy side
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.RCVHWM, 3)
    sub.setsockopt(zmq.LINGER, 0)
    sub.setsockopt_string(zmq.SUBSCRIBE, args.debug_topic)
    sub.connect(f"tcp://{args.host}:{args.out_port}")

    print("[INFO] Connected")
    print(f"  command/planner PUB (bind) -> tcp://*:{args.in_port}")
    print(f"  debug SUB           <- tcp://{args.host}:{args.out_port} topic='{args.debug_topic}'")
    print("[INFO] Keys: g=forward-biased goal (hands freeze), h=hand forward+, j=hand up+, r=reset target, x=emergency stop, q=quit")
    print(f"[INFO] G waypoint interpolation: {max(0, int(args.goal_interp_steps))} intermediate steps")
    print("[INFO] Before planning, focus Terminal-2 (deploy) and press key '9' once to drop the robot.")

    # Clear stale target points from previous runs.
    reset_track_overlay_json(overlay_json)
    print(f"[INFO] Reset MuJoCo overlay payload: {overlay_json}")

    latest_pose: Optional[Pose2D] = None
    latest_target_qpos: Optional[list[float]] = None
    latest_measured_qpos: Optional[list[float]] = None
    goal_pose: Optional[Pose2D] = None
    goal_target_qpos: Optional[list[float]] = None
    goal_target_points: Optional[dict[str, list[float]]] = None
    goal_facing_dir: Optional[tuple[float, float]] = None
    goal_final_pose: Optional[Pose2D] = None
    goal_waypoints: list[Pose2D] = []
    goal_waypoint_index = 0
    target_locked_to_live_current = False
    pending_goal_key: Optional[str] = None
    pending_goal_qpos: Optional[list[float]] = None
    pending_goal_pose: Optional[Pose2D] = None
    goal_active = False
    vr3_condition_pos = [float(v) for v in DEFAULT_VR3_POSITION_LOCAL]
    vr3_condition_orn = [float(v) for v in DEFAULT_VR3_ORIENTATION_LOCAL]
    hand_forward_offset = float(args.wrist_forward_offset)
    hand_up_offset = float(args.wrist_up_offset)
    hand_lateral_offset = float(args.wrist_lateral_offset)

    if use_vr3_wrist_condition:
        print(
            "[INFO] VR3 wrist condition enabled: "
            f"forward={args.wrist_forward_offset:.3f}m, "
            f"up={args.wrist_up_offset:.3f}m, "
            f"lateral={args.wrist_lateral_offset:.3f}m"
        )

    # Prime deploy side: repeatedly send start to avoid PUB/SUB first-packet loss.
    start_burst_deadline = time.time() + 1.0
    while time.time() < start_burst_deadline:
        pub.send(build_command_message(start=True, stop=False, planner=True))
        time.sleep(0.05)
    print("[INFO] Sent start+planner command burst.")

    # Warm-up: ensure subscriber receives at least one debug frame.
    warmup_deadline = time.time() + 8.0
    while time.time() < warmup_deadline and latest_pose is None:
        try:
            msg = sub.recv(flags=zmq.NOBLOCK)
            if not msg.startswith(args.debug_topic.encode()):
                continue
            payload = msg[len(args.debug_topic) :]
            data = msgpack.unpackb(payload, raw=False)
            btt = data.get("base_trans_target", None)
            if isinstance(btt, (list, tuple)) and len(btt) >= 2:
                latest_pose = Pose2D(float(btt[0]), float(btt[1]))
            qpos_t = build_qpos_from_debug(data, "target")
            if qpos_t is not None:
                latest_target_qpos = qpos_t
            qpos_m = build_measured_qpos_from_debug(data)
            if qpos_m is not None:
                latest_measured_qpos = qpos_m
        except zmq.Again:
            # Keep planner mode alive while waiting for first debug packet.
            pub.send(build_command_message(start=False, stop=False, planner=True))
            time.sleep(0.01)

    if latest_pose is None:
        print("[ERROR] No debug pose received. Check deploy --output-type/--zmq-out-port/--zmq-out-topic.")
        return 1

    # Keep planner selected after startup.
    pub.send(build_command_message(start=False, stop=False, planner=True))

    # Initialize overlay with current pose so startup red points don't come from stale runs.
    if latest_measured_qpos is not None:
        write_track_overlay_json(
            out_json=overlay_json,
            target_mode="live_current",
        )
        print("[INFO] Initialized overlay with current live pose (target=current in MuJoCo).")

    dt = 1.0 / max(args.loop_hz, 1e-6)
    last_track_log_t = 0.0
    last_err_log_t = 0.0

    try:
        with KeyReader() as kr:
            while True:
                t0 = time.time()

                # Keep pulling latest debug state.
                while True:
                    try:
                        msg = sub.recv(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break

                    if not msg.startswith(args.debug_topic.encode()):
                        continue
                    payload = msg[len(args.debug_topic) :]
                    try:
                        data = msgpack.unpackb(payload, raw=False)
                    except Exception:
                        continue

                    bt = data.get("base_trans_target", None)
                    if isinstance(bt, (list, tuple)) and len(bt) >= 2:
                        latest_pose = Pose2D(float(bt[0]), float(bt[1]))
                    qpos_t = build_qpos_from_debug(data, "target")
                    if qpos_t is not None:
                        latest_target_qpos = qpos_t
                    qpos_m = build_measured_qpos_from_debug(data)
                    if qpos_m is not None:
                        latest_measured_qpos = qpos_m

                key = kr.read_key()
                if key in ("q", "Q"):
                    print("\n[INFO] Quit requested.")
                    target_locked_to_live_current = False
                    # Return to idle movement before exit.
                    planner_kwargs = {}
                    if use_vr3_wrist_condition:
                        planner_kwargs["vr_3pt_position"] = vr3_condition_pos
                        planner_kwargs["vr_3pt_orientation"] = vr3_condition_orn
                    pub.send(
                        build_planner_message(
                            mode=0,
                            movement=[0.0, 0.0, 0.0],
                            facing=[1.0, 0.0, 0.0],
                            speed=-1.0,
                            height=-1.0,
                            **planner_kwargs,
                        )
                    )
                    break

                if key in ("r", "R"):
                    base_qpos = latest_measured_qpos if latest_measured_qpos is not None else latest_target_qpos
                    if base_qpos is None:
                        print("\n[WARN] No qpos36 yet; cannot reset target.")
                    else:
                        write_track_overlay_json(
                            out_json=overlay_json,
                            target_mode="live_current",
                        )
                        target_locked_to_live_current = True
                        goal_active = False
                        goal_pose = Pose2D(float(base_qpos[0]), float(base_qpos[1]))
                        goal_final_pose = goal_pose
                        goal_waypoints = [goal_pose]
                        goal_waypoint_index = 0
                        goal_target_qpos = [float(v) for v in base_qpos]
                        goal_target_points = None
                        goal_facing_dir = None
                        pending_goal_key = None
                        pending_goal_qpos = None
                        pending_goal_pose = None
                        print("\n[RESET] Target reset to current live robot pose. error -> 0")

                if key in ("x", "X"):
                    print("\n[WARN] Emergency stop sent.")
                    pub.send(build_command_message(start=False, stop=True, planner=True))
                    target_locked_to_live_current = False
                    goal_active = False
                    goal_pose = None
                    goal_final_pose = None
                    goal_waypoints = []
                    goal_waypoint_index = 0
                    goal_target_qpos = None
                    goal_target_points = None
                    goal_facing_dir = None
                    pending_goal_key = None
                    pending_goal_qpos = None
                    pending_goal_pose = None

                if key in ("g", "G", "h", "H", "j", "J") and latest_pose is not None:
                    base_qpos = latest_measured_qpos if latest_measured_qpos is not None else latest_target_qpos
                    if base_qpos is None:
                        print("[WARN] No qpos36 yet; cannot generate target pose.")
                    else:
                        target_locked_to_live_current = False
                        write_track_overlay_json(
                            out_json=overlay_json,
                            target_mode="live_current",
                        )
                        goal_target_points = None
                        print("[INFO] Reset target overlay to current live robot pose.")

                        pending_goal_key = key
                        pending_goal_qpos = [float(v) for v in base_qpos]
                        pending_goal_pose = Pose2D(latest_pose.x, latest_pose.y)
                        goal_active = False
                        continue

                if pending_goal_key is not None and pending_goal_qpos is not None and pending_goal_pose is not None:
                    key = pending_goal_key
                    base_qpos = pending_goal_qpos
                    trigger_pose = pending_goal_pose
                    pending_goal_key = None
                    pending_goal_qpos = None
                    pending_goal_pose = None

                    # 1) Update VR3 condition first.
                    if use_vr3_wrist_condition:
                        base_vr3 = extract_vr3_local_from_qpos(base_qpos, model_xml)
                        if base_vr3 is None:
                            base_pos = [float(v) for v in DEFAULT_VR3_POSITION_LOCAL]
                            base_orn = [float(v) for v in DEFAULT_VR3_ORIENTATION_LOCAL]
                            print("[WARN] Failed to extract VR3 from qpos; fallback to default VR3 target.")
                        else:
                            base_pos, base_orn = base_vr3

                        if key in ("g", "G"):
                            forward_offset = 0.0
                            up_offset = 0.0
                            lateral_offset = 0.0
                        else:
                            if key in ("h", "H"):
                                hand_forward_offset += float(args.wrist_forward_step)
                            if key in ("j", "J"):
                                hand_up_offset += float(args.wrist_up_step)

                            hand_forward_offset = float(max(-0.15, min(0.45, hand_forward_offset)))
                            hand_up_offset = float(max(-0.10, min(0.55, hand_up_offset)))
                            forward_offset = hand_forward_offset
                            up_offset = hand_up_offset
                            lateral_offset = hand_lateral_offset

                        vr3_condition_pos, vr3_condition_orn = build_wrist_condition_vr3_target(
                            base_pos=base_pos,
                            base_orn=base_orn,
                            forward_offset=forward_offset,
                            up_offset=up_offset,
                            lateral_offset=lateral_offset,
                        )

                    if key in ("g", "G"):
                        current_yaw = quat_wxyz_to_yaw(base_qpos[3:7])
                        branch_sign = random.choice([-1.0, 1.0])
                        bias = math.radians(float(args.goal_bias_deg))
                        jitter = math.radians(float(args.goal_jitter_deg))
                        heading = current_yaw + branch_sign * bias + random.uniform(-jitter, jitter)
                        d = random.uniform(args.rand_min, args.rand_max)
                        gx = trigger_pose.x + d * math.cos(heading)
                        gy = trigger_pose.y + d * math.sin(heading)
                        goal_final_pose = Pose2D(gx, gy)
                        goal_waypoints = build_linear_waypoints(
                            start=trigger_pose,
                            goal=goal_final_pose,
                            interp_steps=args.goal_interp_steps,
                        )
                        goal_waypoint_index = 0
                        goal_pose = goal_waypoints[0] if goal_waypoints else goal_final_pose
                        goal_facing_dir = normalize_vec2(math.cos(heading), math.sin(heading))
                        goal_active = True
                        side = "right-front" if branch_sign < 0 else "left-front"
                        print(
                            f"\n[GOAL-G] {side} current=({trigger_pose.x:.3f},{trigger_pose.y:.3f}) "
                            f"-> final=({gx:.3f},{gy:.3f}), d={d:.3f}m, "
                            f"heading_bias={math.degrees(heading - current_yaw):.1f}deg, "
                            f"wps={len(goal_waypoints)}"
                        )
                        if goal_pose is not None:
                            print(
                                f"[GOAL-G] first_wp=({goal_pose.x:.3f},{goal_pose.y:.3f}) "
                                f"(step 1/{max(1, len(goal_waypoints))})"
                            )
                    else:
                        goal_pose = Pose2D(trigger_pose.x, trigger_pose.y)
                        goal_final_pose = goal_pose
                        goal_waypoints = [goal_pose]
                        goal_waypoint_index = 0
                        goal_facing_dir = None
                        goal_active = False
                        print(
                            f"\n[GOAL-{key.upper()}] standing hand target: "
                            f"forward={hand_forward_offset:.3f}m, up={hand_up_offset:.3f}m"
                        )

                    goal_target_qpos, goal_target_points = build_target_point_overrides_with_vr3_condition(
                        base_qpos36=base_qpos,
                        goal_xy=(goal_pose.x, goal_pose.y),
                        vr3_pos_local=vr3_condition_pos if use_vr3_wrist_condition else None,
                    )
                    write_track_overlay_json(
                        out_json=overlay_json,
                        target_mode="qpos",
                        target_qpos=goal_target_qpos,
                        target_point_overrides=goal_target_points,
                    )
                    print("[INFO] Target pose updated in MuJoCo overlay.")

                # Keep planner mode selected (no start/stop latch).
                pub.send(build_command_message(start=False, stop=False, planner=True))

                # Realtime 5-point tracking overlay + error (works for walking or hand-only target).
                if target_locked_to_live_current:
                    write_track_overlay_json(
                        out_json=overlay_json,
                        target_mode="live_current",
                    )
                elif goal_target_qpos is not None:
                    write_track_overlay_json(
                        out_json=overlay_json,
                        target_mode="qpos",
                        target_qpos=goal_target_qpos,
                        target_point_overrides=goal_target_points,
                    )

                # Build planner command.
                if goal_active and goal_pose is not None and latest_pose is not None:
                    dx = goal_pose.x - latest_pose.x
                    dy = goal_pose.y - latest_pose.y
                    dist = math.hypot(dx, dy)

                    # Reached current waypoint: move to next waypoint if available.
                    if dist <= args.arrive_threshold and goal_waypoint_index + 1 < len(goal_waypoints):
                        goal_waypoint_index += 1
                        goal_pose = goal_waypoints[goal_waypoint_index]
                        print(
                            f"[STEP] waypoint {goal_waypoint_index + 1}/{len(goal_waypoints)} "
                            f"-> ({goal_pose.x:.3f},{goal_pose.y:.3f})"
                        )

                        # Update red target points to the new active waypoint.
                        base_qpos = (
                            latest_measured_qpos if latest_measured_qpos is not None else latest_target_qpos
                        )
                        if base_qpos is not None:
                            goal_target_qpos, goal_target_points = build_target_point_overrides_with_vr3_condition(
                                base_qpos36=base_qpos,
                                goal_xy=(goal_pose.x, goal_pose.y),
                                vr3_pos_local=vr3_condition_pos if use_vr3_wrist_condition else None,
                            )
                        dx = goal_pose.x - latest_pose.x
                        dy = goal_pose.y - latest_pose.y
                        dist = math.hypot(dx, dy)

                    if dist <= args.arrive_threshold and goal_waypoint_index + 1 >= len(goal_waypoints):
                        goal_active = False
                        final_dist = -1.0
                        if goal_final_pose is not None:
                            final_dist = math.hypot(goal_final_pose.x - latest_pose.x, goal_final_pose.y - latest_pose.y)
                        print(f"[DONE] Arrived final target. dist_final={final_dist:.3f}m")
                        mode = 0
                        mv = [0.0, 0.0, 0.0]
                        fc = [1.0, 0.0, 0.0]
                        speed = -1.0
                    else:
                        ux, uy = normalize_xy(dx, dy)
                        mode = args.mode
                        mv = [ux, uy, 0.0]
                        speed = args.speed

                        # Keep heading change smooth and biased to the pre-sampled branch direction.
                        if latest_measured_qpos is not None:
                            curr_yaw = quat_wxyz_to_yaw(latest_measured_qpos[3:7])
                            curr_fx, curr_fy = math.cos(curr_yaw), math.sin(curr_yaw)
                        else:
                            curr_fx, curr_fy = ux, uy
                        des_fx, des_fy = goal_facing_dir if goal_facing_dir is not None else (ux, uy)
                        fcx, fcy = normalize_vec2(0.6 * curr_fx + 0.4 * des_fx, 0.6 * curr_fy + 0.4 * des_fy)
                        fc = [fcx, fcy, 0.0]

                        now = time.time()
                        if now - last_track_log_t > 0.5:
                            final_dist = -1.0
                            if goal_final_pose is not None:
                                final_dist = math.hypot(
                                    goal_final_pose.x - latest_pose.x, goal_final_pose.y - latest_pose.y
                                )
                            print(
                                f"[TRACK] pose=({latest_pose.x:.3f},{latest_pose.y:.3f}) "
                                f"wp=({goal_pose.x:.3f},{goal_pose.y:.3f}) "
                                f"step={goal_waypoint_index + 1}/{max(1, len(goal_waypoints))} "
                                f"dist_wp={dist:.3f} dist_final={final_dist:.3f}"
                            )
                            last_track_log_t = now
                else:
                    # Hand-only target / no locomotion target.
                    mode = 0
                    mv = [0.0, 0.0, 0.0]
                    fc = [1.0, 0.0, 0.0]
                    speed = -1.0

                planner_kwargs = {}
                if use_vr3_wrist_condition:
                    planner_kwargs["vr_3pt_position"] = vr3_condition_pos
                    planner_kwargs["vr_3pt_orientation"] = vr3_condition_orn
                pub.send(
                    build_planner_message(
                        mode=mode,
                        movement=mv,
                        facing=fc,
                        speed=speed,
                        height=-1.0,
                        **planner_kwargs,
                    )
                )

                # Loop pacing
                elapsed = time.time() - t0
                if elapsed < dt:
                    time.sleep(dt - elapsed)
    finally:
        sub.close(0)
        pub.close(0)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
