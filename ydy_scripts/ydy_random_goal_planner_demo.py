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
    target_points: dict[str, list[float]],
    current_points: dict[str, list[float]],
    errors: dict[str, float],
) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "target": target_points,
        "current": current_points,
        "error": errors,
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
    return p.parse_args()


def main() -> int:
    args = parse_args()
    random.seed(args.seed)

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
    print("[INFO] Keys: g=new random goal, x=emergency stop, q=quit")
    print("[INFO] Before planning, focus Terminal-2 (deploy) and press key '9' once to drop the robot.")

    latest_pose: Optional[Pose2D] = None
    latest_target_qpos: Optional[list[float]] = None
    latest_measured_qpos: Optional[list[float]] = None
    goal_pose: Optional[Pose2D] = None
    goal_target_qpos: Optional[list[float]] = None
    goal_target_points: Optional[dict[str, list[float]]] = None
    goal_active = False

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
                    # Return to idle movement before exit.
                    pub.send(
                        build_planner_message(
                            mode=0,
                            movement=[0.0, 0.0, 0.0],
                            facing=[1.0, 0.0, 0.0],
                            speed=-1.0,
                            height=-1.0,
                        )
                    )
                    break

                if key in ("x", "X"):
                    print("\n[WARN] Emergency stop sent.")
                    pub.send(build_command_message(start=False, stop=True, planner=True))
                    goal_active = False
                    goal_pose = None
                    goal_target_qpos = None
                    goal_target_points = None

                if key in ("g", "G") and latest_pose is not None:
                    d = random.uniform(args.rand_min, args.rand_max)
                    yaw = random.uniform(-math.pi, math.pi)
                    gx = latest_pose.x + d * math.cos(yaw)
                    gy = latest_pose.y + d * math.sin(yaw)
                    goal_pose = Pose2D(gx, gy)
                    base_qpos = latest_measured_qpos if latest_measured_qpos is not None else latest_target_qpos
                    if base_qpos is not None:
                        dx = gx - latest_pose.x
                        dy = gy - latest_pose.y
                        goal_target_qpos = shift_qpos_xy(base_qpos, dx, dy)
                        model_xml = REPO_ROOT / args.plot_model_xml
                        goal_target_points = extract_five_points_world_from_qpos(goal_target_qpos, model_xml)
                        if goal_target_points is not None and latest_measured_qpos is not None:
                            current_points = extract_five_points_world_from_qpos(latest_measured_qpos, model_xml)
                            if current_points is not None:
                                errors = compute_point_errors(goal_target_points, current_points)
                                write_track_overlay_json(
                                    out_json=REPO_ROOT / args.mujoco_track_json,
                                    target_points=goal_target_points,
                                    current_points=current_points,
                                    errors=errors,
                                )
                                print("[INFO] 5-point target is shown in MuJoCo, planning starts now.")
                            else:
                                print("[WARN] Cannot build current 5-point set; continue planning.")
                        else:
                            print("[WARN] Cannot build target 5-point set; continue planning.")
                    else:
                        print("[WARN] No qpos36 yet; continue planning without 5-point overlay.")
                    goal_active = True
                    print(
                        f"\n[GOAL] current=({latest_pose.x:.3f},{latest_pose.y:.3f}) "
                        f"-> goal=({gx:.3f},{gy:.3f}), d={d:.3f}m"
                    )

                # Keep planner mode selected (no start/stop latch).
                pub.send(build_command_message(start=False, stop=False, planner=True))

                # Build planner command.
                if goal_active and goal_pose is not None and latest_pose is not None:
                    dx = goal_pose.x - latest_pose.x
                    dy = goal_pose.y - latest_pose.y
                    dist = math.hypot(dx, dy)

                    # Realtime 5-point tracking overlay + error.
                    if goal_target_points is not None and latest_measured_qpos is not None:
                        model_xml = REPO_ROOT / args.plot_model_xml
                        current_points = extract_five_points_world_from_qpos(latest_measured_qpos, model_xml)
                        if current_points is not None:
                            errors = compute_point_errors(goal_target_points, current_points)
                            write_track_overlay_json(
                                out_json=REPO_ROOT / args.mujoco_track_json,
                                target_points=goal_target_points,
                                current_points=current_points,
                                errors=errors,
                            )
                            now = time.time()
                            if now - last_err_log_t > 0.5:
                                print(
                                    "[ERR] "
                                    f"mean={errors.get('mean', -1.0):.3f}m "
                                    f"max={errors.get('max', -1.0):.3f}m "
                                    f"head={errors.get('head', -1.0):.3f} "
                                    f"lh={errors.get('left_hand', -1.0):.3f} "
                                    f"rh={errors.get('right_hand', -1.0):.3f} "
                                    f"lf={errors.get('left_foot', -1.0):.3f} "
                                    f"rf={errors.get('right_foot', -1.0):.3f}"
                                )
                                last_err_log_t = now

                    if dist <= args.arrive_threshold:
                        goal_active = False
                        print(f"[DONE] Arrived. dist={dist:.3f}m")
                        mode = 0
                        mv = [0.0, 0.0, 0.0]
                        fc = [1.0, 0.0, 0.0]
                        speed = -1.0
                    else:
                        ux, uy = normalize_xy(dx, dy)
                        mode = args.mode
                        mv = [ux, uy, 0.0]
                        fc = [ux, uy, 0.0]
                        speed = args.speed

                        now = time.time()
                        if now - last_track_log_t > 0.5:
                            print(
                                f"[TRACK] pose=({latest_pose.x:.3f},{latest_pose.y:.3f}) "
                                f"goal=({goal_pose.x:.3f},{goal_pose.y:.3f}) dist={dist:.3f}"
                            )
                            last_track_log_t = now
                else:
                    mode = 0
                    mv = [0.0, 0.0, 0.0]
                    fc = [1.0, 0.0, 0.0]
                    speed = -1.0

                pub.send(
                    build_planner_message(
                        mode=mode,
                        movement=mv,
                        facing=fc,
                        speed=speed,
                        height=-1.0,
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
