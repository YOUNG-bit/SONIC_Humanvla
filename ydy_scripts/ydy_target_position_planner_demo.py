#!/usr/bin/env python3
"""基于绝对 target position 的简化 planner demo。

这个脚本的目标很明确：
1. 终端 C 里按一次 `g`。
2. 脚本读取 deploy 侧输出的实时调试状态（`g1_debug`）。
3. 以机器人当前 heading 为参考，在前方随机采样一个“绝对空间下的目标位置”。
4. 持续通过 ZMQ 向终端 B 的 `zmq_manager` 发送 planner 指令：
   - `command` topic：确保 deploy 处于 planner 模式
   - `planner` topic：持续发送 movement / facing / speed
5. 终端 A 不需要额外桥接；它已经通过 `--target-ghost-zmq-enable`
   直接订阅终端 B 的 `g1_debug`，因此能看到 deploy 当前输出的 target/ref robot。

重要说明：
- 当前 deploy 侧的 `ZMQManager` 只支持接收 `mode / movement / facing / speed / height`
  这类 planner 指令，不支持直接从终端 C 下发
  `specific_target_positions / specific_target_headings`。
- 所以这里的“target position”实现方式是：
  在终端 C 本地把目标位置转成持续的 movement / facing 指令，
  由 deploy 内部 planner 去生成整段参考动作。
- 这也是为什么这个脚本“能按目标位置走”，但不是“把 waypoint 张量直接喂进 planner ONNX”。

推荐按键：
- g : 采样一个新的单目标位置，并开始导航
- h : 采样一个更远一些的单目标位置，并开始导航
- j : 采样一个约 10m 的超远单目标，并开始导航
- r : 清除当前目标，回到 idle
- x : 向 deploy 发送 stop
- q : 退出脚本（退出前会先发送 idle）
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


# 把仓库根目录加入 sys.path，复用项目里已有的 ZMQ 打包函数。
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gear_sonic.utils.teleop.zmq.zmq_planner_sender import (  # noqa: E402
    build_command_message,
    build_planner_message,
)


@dataclass
class Pose2D:
    """仅保留平面位置，便于表达导航目标。"""

    x: float
    y: float


@dataclass
class GoalNode:
    """单个目标点及其期望 heading。"""

    pose: Pose2D
    heading: float


class KeyReader:
    """UNIX 终端下的非阻塞单字符读取器。"""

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


def normalize_vec2(x: float, y: float) -> tuple[float, float]:
    """把二维向量归一化；若长度太小则回退到 x 正方向。"""

    n = math.hypot(x, y)
    if n < 1e-8:
        return 1.0, 0.0
    return x / n, y / n


def quat_wxyz_to_yaw(q: list[float]) -> float:
    """从 MuJoCo / wxyz 四元数里提取平面 yaw。"""

    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def wrap_to_pi(angle: float) -> float:
    """把角度包到 [-pi, pi]，打印时更直观。"""

    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def build_qpos_from_debug(data: dict, suffix: str) -> Optional[list[float]]:
    """从 deploy realtime debug 包里提取 36 维 qpos。

    suffix 通常是：
    - `target`
    - `measured`
    """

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
    """构造“尽量接近当前真实姿态”的 qpos。

    这里沿用仓库里已有 demo 的经验：
    - `base_trans_measured` 在当前栈里不够可靠；
    - 因此平移优先用 `base_trans_target`；
    - 姿态和 body joints 优先用 measured。
    """

    bt = data.get("base_trans_target", None)
    bq = data.get("base_quat_measured", None)
    jq = data.get("body_q_measured", None)
    if not (isinstance(bt, (list, tuple)) and len(bt) >= 3):
        return None
    if not (isinstance(bq, (list, tuple)) and len(bq) >= 4):
        bq = data.get("base_quat_target", None)
    if not (isinstance(bq, (list, tuple)) and len(bq) >= 4):
        return None
    if not (isinstance(jq, (list, tuple)) and len(jq) >= 29):
        return None
    qpos = list(bt[:3]) + list(bq[:4]) + list(jq[:29])
    if len(qpos) != 36:
        return None
    return [float(v) for v in qpos]


def write_goal_overlay_json(
    out_json: Path,
    goal_queue: list[GoalNode],
    active_goal_index: int,
    root_z: float,
) -> None:
    """把当前 goal 写成终端 A 可读的可视化 JSON。

    设计约定：
    - 每个 goal 用一个世界系下的箭头表示；
    - 箭头起点是 goal 的 root position；
    - 箭头方向是该 goal 的 heading；
    - 当前正在追踪的 goal 会更粗更长一些，便于一眼看出来。
    """

    out_json.parent.mkdir(parents=True, exist_ok=True)

    count = max(1, len(goal_queue))
    goal_markers = []
    for idx, node in enumerate(goal_queue):
        t = float(idx) / float(max(1, count - 1))
        green = 0.82 * (1.0 - t) + 0.08 * t
        blue = 0.82 * (1.0 - t) + 0.08 * t
        alpha = 0.96
        width = 0.020 if idx == active_goal_index else 0.014
        length = 0.42 if idx == active_goal_index else 0.30
        goal_markers.append(
            {
                "name": f"goal_{idx + 1}",
                "position": [float(node.pose.x), float(node.pose.y), float(root_z)],
                "heading": float(node.heading),
                "rgba": [1.0, float(green), float(blue), alpha],
                "width": width,
                "length": length,
            }
        )

    payload = {
        "target_mode": "none",
        "target_qpos": [],
        "target_point_overrides": {},
        "goal_markers": goal_markers,
        "timestamp": time.time(),
        "frame": "world",
    }

    tmp_path = out_json.with_suffix(out_json.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp_path.replace(out_json)


def clear_goal_overlay_json(out_json: Path) -> None:
    """清空终端 A 里的 goal 可视化点。"""

    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "target_mode": "none",
        "target_qpos": [],
        "target_point_overrides": {},
        "goal_markers": [],
        "timestamp": time.time(),
        "frame": "world",
    }
    tmp_path = out_json.with_suffix(out_json.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp_path.replace(out_json)


def get_latest_root_z(
    latest_measured_qpos: Optional[list[float]],
    latest_target_qpos: Optional[list[float]],
) -> float:
    """取一个合适的 root z 来画目标点。"""

    if latest_measured_qpos is not None and len(latest_measured_qpos) >= 3:
        return float(latest_measured_qpos[2])
    if latest_target_qpos is not None and len(latest_target_qpos) >= 3:
        return float(latest_target_qpos[2])
    return 0.75


def load_live_root_pose_json(
    live_root_json: Path,
    stale_timeout: float = 0.5,
) -> Optional[tuple[Pose2D, float, float]]:
    """从终端 A 导出的 JSON 里读取 live root 的 xy / yaw / z。

    返回:
    - Pose2D: 当前 live root 的平面位置
    - yaw: 当前 live root 的朝向
    - z: 当前 live root 的高度
    """

    if not live_root_json.exists():
        return None

    try:
        with live_root_json.open("r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return None

    if not isinstance(raw, dict):
        return None

    timestamp = raw.get("timestamp", None)
    root_pos = raw.get("root_pos", None)
    root_quat = raw.get("root_quat_wxyz", None)
    if not isinstance(timestamp, (int, float)):
        return None
    if time.time() - float(timestamp) > float(stale_timeout):
        return None
    if not (isinstance(root_pos, (list, tuple)) and len(root_pos) >= 3):
        return None
    if not (isinstance(root_quat, (list, tuple)) and len(root_quat) >= 4):
        return None

    pose = Pose2D(float(root_pos[0]), float(root_pos[1]))
    yaw = quat_wxyz_to_yaw([float(v) for v in root_quat[:4]])
    z = float(root_pos[2])
    return pose, yaw, z


def load_editable_goal_pose_json(
    goal_json: Path,
    stale_timeout: float = 1.0,
) -> Optional[GoalNode]:
    """读取终端 A 里手工编辑的 goal pose。"""

    if not goal_json.exists():
        return None

    try:
        with goal_json.open("r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return None

    if not isinstance(raw, dict):
        return None

    timestamp = raw.get("timestamp", None)
    active = bool(raw.get("active", False))
    goal_pos = raw.get("goal_pos", None)
    goal_yaw = raw.get("goal_yaw", None)
    if not active:
        return None
    if not isinstance(timestamp, (int, float)):
        return None
    if time.time() - float(timestamp) > float(stale_timeout):
        return None
    if not (isinstance(goal_pos, (list, tuple)) and len(goal_pos) >= 2):
        return None
    if not isinstance(goal_yaw, (int, float)):
        return None

    return GoalNode(
        pose=Pose2D(float(goal_pos[0]), float(goal_pos[1])),
        heading=float(goal_yaw),
    )


def sample_single_goal(
    start_pose: Pose2D,
    start_yaw: float,
    dist_min: float,
    dist_max: float,
    heading_bias_deg: float,
    heading_jitter_deg: float,
) -> GoalNode:
    """围绕当前 root pose 采样一个单目标。"""

    bias = math.radians(float(heading_bias_deg))
    jitter = math.radians(float(heading_jitter_deg))
    signed_bias = random.choice([-1.0, 1.0]) * bias
    sampled_heading = start_yaw + signed_bias + random.uniform(-jitter, jitter)
    sampled_dist = random.uniform(float(dist_min), float(dist_max))
    gx = start_pose.x + sampled_dist * math.cos(sampled_heading)
    gy = start_pose.y + sampled_dist * math.sin(sampled_heading)
    return GoalNode(Pose2D(gx, gy), sampled_heading)


def cubic_bezier_point(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    t: float,
) -> tuple[float, float]:
    """Cubic Bezier point in 2D."""

    omt = 1.0 - t
    x = (
        (omt**3) * p0[0]
        + 3.0 * (omt**2) * t * p1[0]
        + 3.0 * omt * (t**2) * p2[0]
        + (t**3) * p3[0]
    )
    y = (
        (omt**3) * p0[1]
        + 3.0 * (omt**2) * t * p1[1]
        + 3.0 * omt * (t**2) * p2[1]
        + (t**3) * p3[1]
    )
    return x, y


def build_curved_interpolated_goals(
    start_pose: Pose2D,
    start_yaw: float,
    final_goal: GoalNode,
    interp_dist_per_goal: float,
    interp_angle_step_deg: float,
    interp_speed: float,
    final_speed: float,
) -> tuple[list[GoalNode], list[float]]:
    """根据距离和朝向差构造带弧度的中间插值 goal。

    规则：
    - 距离每超过 `interp_dist_per_goal`，增加 1 个中间 goal；
    - 朝向差每超过 `interp_angle_step_deg`，增加 1 个中间 goal；
    - 最终中间点数取二者的较大值；
    - 空间轨迹不是直线，而是在起点/终点切线约束基础上，再加入横向弯曲量，
      生成一条更平滑的弧线型 Bezier 轨迹。
    """

    final_dist = math.hypot(final_goal.pose.x - start_pose.x, final_goal.pose.y - start_pose.y)
    heading_delta = wrap_to_pi(final_goal.heading - start_yaw)
    heading_delta_deg = abs(math.degrees(heading_delta))

    dist_interp_points = int(final_dist / max(float(interp_dist_per_goal), 1e-6))
    yaw_interp_points = int(heading_delta_deg / max(float(interp_angle_step_deg), 1e-6))
    num_interp_points = max(dist_interp_points, yaw_interp_points)
    num_segments = num_interp_points + 1

    start_dir = (math.cos(start_yaw), math.sin(start_yaw))
    final_dir = (math.cos(final_goal.heading), math.sin(final_goal.heading))
    handle_len = max(0.35 * final_dist, 0.6)
    handle_len = min(handle_len, max(1.0, 0.5 * final_dist))

    # 额外加一个横向弯曲量，避免轨迹退化成“当前 root 到目标 root 的直线连线”。
    # 优先用 heading 变化方向决定弯曲侧；若 heading 差太小，则退回到
    # “目标点相对当前朝向位于左/右侧” 来确定弯曲方向。
    start_to_goal = (final_goal.pose.x - start_pose.x, final_goal.pose.y - start_pose.y)
    side_sign = 1.0 if heading_delta >= 0.0 else -1.0
    if abs(heading_delta_deg) < 1.0:
        lateral_cross = start_dir[0] * start_to_goal[1] - start_dir[1] * start_to_goal[0]
        if abs(lateral_cross) > 1e-6:
            side_sign = 1.0 if lateral_cross >= 0.0 else -1.0

    start_left = (-start_dir[1], start_dir[0])
    final_left = (-final_dir[1], final_dir[0])
    bow_mag = max(0.12 * final_dist, 0.25)
    bow_mag += 0.012 * heading_delta_deg
    bow_mag = min(bow_mag, max(0.5, 0.35 * final_dist))

    p0 = (start_pose.x, start_pose.y)
    p1 = (
        start_pose.x + handle_len * start_dir[0] + side_sign * bow_mag * start_left[0],
        start_pose.y + handle_len * start_dir[1] + side_sign * bow_mag * start_left[1],
    )
    p3 = (final_goal.pose.x, final_goal.pose.y)
    p2 = (
        final_goal.pose.x - handle_len * final_dir[0] + side_sign * bow_mag * final_left[0],
        final_goal.pose.y - handle_len * final_dir[1] + side_sign * bow_mag * final_left[1],
    )

    points: list[tuple[float, float]] = []
    for i in range(1, num_segments + 1):
        a = float(i) / float(num_segments)
        gx, gy = cubic_bezier_point(p0, p1, p2, p3, a)
        points.append((gx, gy))

    goals: list[GoalNode] = []
    speeds: list[float] = []
    for i, (gx, gy) in enumerate(points):
        if i < len(points) - 1:
            nx, ny = points[i + 1]
            gyaw = math.atan2(ny - gy, nx - gx)
        else:
            gyaw = float(final_goal.heading)
        goals.append(GoalNode(Pose2D(gx, gy), wrap_to_pi(gyaw)))
        speeds.append(float(final_speed) if i == len(points) - 1 else float(interp_speed))

    return goals, speeds


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="按 G 采样一个沿当前 heading 前方的 target position，并持续发送 planner 指令"
    )
    p.add_argument("--host", default="127.0.0.1", help="deploy 所在主机，默认 127.0.0.1")
    p.add_argument(
        "--in-port",
        type=int,
        default=5556,
        help="终端 C -> 终端 B 的 planner/command ZMQ 端口，默认 5556",
    )
    p.add_argument(
        "--out-port",
        type=int,
        default=5557,
        help="终端 B -> 调试订阅者 的 realtime debug ZMQ 端口，默认 5557",
    )
    p.add_argument(
        "--debug-topic",
        default="g1_debug",
        help="deploy realtime debug 话题前缀，默认 g1_debug",
    )
    p.add_argument("--loop-hz", type=float, default=20.0, help="终端 C 发送频率，默认 20Hz")
    p.add_argument("--mode", type=int, default=2, help="planner mode，默认 2=walk")
    p.add_argument("--speed", type=float, default=0.30, help="最终目标阶段速度 m/s，默认 0.30")
    p.add_argument(
        "--interp-speed",
        type=float,
        default=0.25,
        help="中间插值 goal 阶段速度 m/s，默认 0.25",
    )
    p.add_argument(
        "--arrive-threshold",
        type=float,
        default=0.10,
        help="到达目标的平面距离阈值，默认 0.10m",
    )
    p.add_argument(
        "--goal-dist-min",
        type=float,
        default=0.45,
        help="采样目标距离下限（沿当前 heading 前方），默认 0.45m",
    )
    p.add_argument(
        "--goal-dist-max",
        type=float,
        default=0.90,
        help="采样目标距离上限（沿当前 heading 前方），默认 0.90m",
    )
    p.add_argument(
        "--far-goal-dist-min",
        type=float,
        default=1.00,
        help="按 H 时采样更远目标的距离下限，默认 1.00m",
    )
    p.add_argument(
        "--far-goal-dist-max",
        type=float,
        default=1.60,
        help="按 H 时采样更远目标的距离上限，默认 1.60m",
    )
    p.add_argument(
        "--long-goal-dist-min",
        type=float,
        default=9.0,
        help="按 J 时采样超远目标的距离下限，默认 9.0m",
    )
    p.add_argument(
        "--long-goal-dist-max",
        type=float,
        default=11.0,
        help="按 J 时采样超远目标的距离上限，默认 11.0m",
    )
    p.add_argument(
        "--heading-bias-deg",
        type=float,
        default=10.0,
        help="相对当前 heading 的固定偏移角（左右随机号），默认 10 度",
    )
    p.add_argument(
        "--heading-jitter-deg",
        type=float,
        default=4.0,
        help="在固定偏移角基础上的额外随机扰动，默认 4 度",
    )
    p.add_argument(
        "--facing-blend",
        type=float,
        default=0.35,
        help=(
            "facing 里保留目标 heading 的比例，剩余部分保留当前 heading。"
            "值越小，heading 变化越保守。默认 0.35"
        ),
    )
    p.add_argument("--seed", type=int, default=0, help="随机种子")
    p.add_argument(
        "--overlay-json",
        type=Path,
        default=Path("ydy_scripts/outputs/mujoco_target_points_track.json"),
        help="终端 A 用来显示 goal 大点的 JSON 文件路径",
    )
    p.add_argument(
        "--live-root-json",
        type=Path,
        default=Path("ydy_scripts/outputs/mujoco_live_root_pose.json"),
        help="终端 A 导出的 live robot root pose JSON；终端 C 优先用它做目标规划",
    )
    p.add_argument(
        "--editable-goal-json",
        type=Path,
        default=Path("ydy_scripts/outputs/mujoco_editable_goal_pose.json"),
        help="终端 A 导出的手工可编辑 goal pose JSON；按 G 时优先采用它",
    )
    p.add_argument(
        "--interp-dist-per-goal",
        type=float,
        default=5.0,
        help="距离每超过多少米增加 1 个中间 goal，默认 5.0m",
    )
    p.add_argument(
        "--interp-angle-step-deg",
        type=float,
        default=5.0,
        help="朝向差每超过多少度增加 1 个中间 goal，默认 5.0deg",
    )
    p.add_argument(
        "--interp-switch-threshold",
        type=float,
        default=1.0,
        help="中间插值 goal 的切换阈值；进入这个范围后切下一个，默认 1.0m",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    random.seed(args.seed)

    ctx = zmq.Context.instance()

    # 终端 C 作为发布者，给 deploy 的 ZMQManager 发 planner / command。
    # deploy 侧是 connect()，所以这里必须 bind()。
    pub = ctx.socket(zmq.PUB)
    pub.setsockopt(zmq.SNDHWM, 3)
    pub.setsockopt(zmq.LINGER, 0)
    pub.bind(f"tcp://*:{args.in_port}")

    # 订阅 deploy 实时 debug，用于读取当前 target pose / measured pose。
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.RCVHWM, 3)
    sub.setsockopt(zmq.LINGER, 0)
    sub.setsockopt_string(zmq.SUBSCRIBE, args.debug_topic)
    sub.connect(f"tcp://{args.host}:{args.out_port}")

    print("[INFO] 已启动 target-position planner demo")
    print(f"[INFO] PUB  -> tcp://*:{args.in_port}  (command / planner)")
    print(f"[INFO] SUB  <- tcp://{args.host}:{args.out_port}  topic='{args.debug_topic}'")
    print("[INFO] 按键：g=优先采用终端A手工goal，h=更远随机目标，j=约10m随机目标，r=回 idle，x=stop，q=退出")
    print("[INFO] 目标采样策略：G 优先读取终端 A 手工 goal；若不可用，则退回随机近目标")
    print(
        "[INFO] 插值规则：每 5m 或每 5deg 至少补 1 个中间 goal；"
        "中间 goal 走弧线轨迹，进入 1m 内就切下一个"
    )
    print(f"[INFO] Goal overlay JSON: {args.overlay_json}")
    print(f"[INFO] Live root JSON: {args.live_root_json}")
    print(f"[INFO] Editable goal JSON: {args.editable_goal_json}")

    latest_pose: Optional[Pose2D] = None
    latest_target_qpos: Optional[list[float]] = None
    latest_measured_qpos: Optional[list[float]] = None
    latest_live_pose: Optional[Pose2D] = None
    latest_live_yaw: Optional[float] = None
    latest_live_root_z: Optional[float] = None

    goal_active = False
    goal_pose: Optional[Pose2D] = None
    goal_heading: Optional[float] = None
    goal_queue: list[GoalNode] = []
    goal_speed_queue: list[float] = []
    goal_index = 0
    last_track_log_t = 0.0

    # 启动时发一小段 start burst，避免 PUB/SUB 首包丢失导致 deploy 没切到 planner 模式。
    clear_goal_overlay_json(args.overlay_json)
    start_burst_deadline = time.time() + 1.0
    while time.time() < start_burst_deadline:
        pub.send(build_command_message(start=True, stop=False, planner=True))
        time.sleep(0.05)
    print("[INFO] 已发送 start + planner command burst")

    # 等一帧 realtime debug，确保当前位姿可用。
    warmup_deadline = time.time() + 8.0
    while time.time() < warmup_deadline and latest_pose is None:
        live_root = load_live_root_pose_json(args.live_root_json)
        if live_root is not None:
            latest_live_pose, latest_live_yaw, latest_live_root_z = live_root
            latest_pose = latest_live_pose
        else:
            latest_live_pose = None
            latest_live_yaw = None
            latest_live_root_z = None

        try:
            msg = sub.recv(flags=zmq.NOBLOCK)
        except zmq.Again:
            pub.send(build_command_message(start=False, stop=False, planner=True))
            time.sleep(0.01)
            continue

        if not msg.startswith(args.debug_topic.encode()):
            continue
        payload = msg[len(args.debug_topic) :]
        try:
            data = msgpack.unpackb(payload, raw=False)
        except Exception:
            continue

        bt = data.get("base_trans_target", None)
        if latest_live_pose is None and isinstance(bt, (list, tuple)) and len(bt) >= 2:
            latest_pose = Pose2D(float(bt[0]), float(bt[1]))
        qpos_t = build_qpos_from_debug(data, "target")
        if qpos_t is not None:
            latest_target_qpos = qpos_t
        qpos_m = build_measured_qpos_from_debug(data)
        if qpos_m is not None:
            latest_measured_qpos = qpos_m

    if latest_pose is None:
        print("[ERROR] 一直没有收到 g1_debug。")
        print("[ERROR] 请检查终端 B 是否开启了 --output-type zmq/all 以及端口/话题是否一致。")
        return 1

    # 启动后持续维持 planner 模式。
    pub.send(build_command_message(start=False, stop=False, planner=True))

    dt = 1.0 / max(args.loop_hz, 1e-6)
    facing_blend = max(0.0, min(1.0, float(args.facing_blend)))

    try:
        with KeyReader() as kr:
            while True:
                loop_t0 = time.time()

                live_root = load_live_root_pose_json(args.live_root_json)
                if live_root is not None:
                    latest_live_pose, latest_live_yaw, latest_live_root_z = live_root
                else:
                    latest_live_pose = None
                    latest_live_yaw = None
                    latest_live_root_z = None

                # 一次循环里尽可能把 SUB 队列清空，始终保留最新状态。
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
                    if latest_live_pose is None and isinstance(bt, (list, tuple)) and len(bt) >= 2:
                        latest_pose = Pose2D(float(bt[0]), float(bt[1]))

                    qpos_t = build_qpos_from_debug(data, "target")
                    if qpos_t is not None:
                        latest_target_qpos = qpos_t

                    qpos_m = build_measured_qpos_from_debug(data)
                    if qpos_m is not None:
                        latest_measured_qpos = qpos_m

                key = kr.read_key()

                if key in ("q", "Q"):
                    print("\n[INFO] 收到退出请求，先发送 idle 再退出。")
                    clear_goal_overlay_json(args.overlay_json)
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
                    print("\n[WARN] 已发送 stop。")
                    pub.send(build_command_message(start=False, stop=True, planner=True))
                    goal_active = False
                    goal_pose = None
                    goal_heading = None
                    goal_queue = []
                    goal_speed_queue = []
                    goal_index = 0
                    clear_goal_overlay_json(args.overlay_json)

                if key in ("r", "R"):
                    print("\n[RESET] 清除当前目标，切回 idle。")
                    goal_active = False
                    goal_pose = None
                    goal_heading = None
                    goal_queue = []
                    goal_speed_queue = []
                    goal_index = 0
                    clear_goal_overlay_json(args.overlay_json)

                if key in ("g", "G", "h", "H", "j", "J"):
                    if latest_pose is None:
                        print("\n[WARN] 当前还没有实时位姿，无法采样目标。")
                    else:
                        # heading 优先取 measured 四元数，退化时取 target 四元数。
                        heading_qpos = latest_measured_qpos if latest_measured_qpos is not None else latest_target_qpos
                        if heading_qpos is None:
                            print("\n[WARN] 当前没有 qpos，无法估计 heading。")
                        else:
                            current_pose_for_goal = latest_live_pose if latest_live_pose is not None else latest_pose
                            if current_pose_for_goal is None:
                                print("\n[WARN] 当前没有可用的 root pose，无法采样目标。")
                                continue

                            current_yaw = (
                                float(latest_live_yaw)
                                if latest_live_yaw is not None
                                else quat_wxyz_to_yaw(heading_qpos[3:7])
                            )
                            base_x = current_pose_for_goal.x
                            base_y = current_pose_for_goal.y
                            base_heading = current_yaw

                            use_far_goal = key in ("h", "H")
                            use_long_goal = key in ("j", "J")
                            manual_goal = load_editable_goal_pose_json(args.editable_goal_json)
                            if key in ("g", "G") and manual_goal is not None:
                                goal_tag = "MANUAL_GOAL"
                                goal_node = manual_goal
                                dist_min = 0.0
                                dist_max = 0.0
                            elif use_long_goal:
                                dist_min = args.long_goal_dist_min
                                dist_max = args.long_goal_dist_max
                                goal_tag = "LONG_GOAL"
                            elif use_far_goal:
                                dist_min = args.far_goal_dist_min
                                dist_max = args.far_goal_dist_max
                                goal_tag = "FAR_GOAL"
                            else:
                                dist_min = args.goal_dist_min
                                dist_max = args.goal_dist_max
                                goal_tag = "GOAL"

                            print(
                                f"\n[{goal_tag}] 开始生成单目标："
                                f" start=({current_pose_for_goal.x:.3f}, {current_pose_for_goal.y:.3f})"
                                f" dist_range=({dist_min:.2f}, {dist_max:.2f})"
                            )
                            if goal_tag != "MANUAL_GOAL":
                                goal_node = sample_single_goal(
                                    start_pose=Pose2D(base_x, base_y),
                                    start_yaw=base_heading,
                                    dist_min=dist_min,
                                    dist_max=dist_max,
                                    heading_bias_deg=args.heading_bias_deg,
                                    heading_jitter_deg=args.heading_jitter_deg,
                                )
                            gx = goal_node.pose.x
                            gy = goal_node.pose.y
                            sampled_heading = goal_node.heading
                            sampled_dist = math.hypot(gx - base_x, gy - base_y)

                            delta_deg = math.degrees(wrap_to_pi(sampled_heading - base_heading))
                            print(
                                f"  goal=({gx:.3f}, {gy:.3f}) "
                                f"goal_dist_init={sampled_dist:.3f}m "
                                f"heading_delta={delta_deg:.1f}deg"
                            )

                            goal_queue, goal_speed_queue = build_curved_interpolated_goals(
                                start_pose=current_pose_for_goal,
                                start_yaw=base_heading,
                                final_goal=goal_node,
                                interp_dist_per_goal=args.interp_dist_per_goal,
                                interp_angle_step_deg=args.interp_angle_step_deg,
                                interp_speed=args.interp_speed,
                                final_speed=args.speed,
                            )
                            goal_index = 0
                            goal_pose = goal_queue[goal_index].pose
                            goal_heading = goal_queue[goal_index].heading
                            goal_active = True
                            write_goal_overlay_json(
                                out_json=args.overlay_json,
                                goal_queue=goal_queue,
                                active_goal_index=goal_index,
                                root_z=(
                                    float(latest_live_root_z)
                                    if latest_live_root_z is not None
                                    else get_latest_root_z(latest_measured_qpos, latest_target_qpos)
                                ),
                            )

                            if len(goal_queue) > 1:
                                print(
                                    f"[{goal_tag}] 已加载 {len(goal_queue)} 个曲线插值 goal："
                                    f" 距离阈值 {args.interp_dist_per_goal:.2f}m/点，"
                                    f"角度阈值 {args.interp_angle_step_deg:.1f}deg/点，"
                                    f"中间段速度 {args.interp_speed:.2f} m/s，"
                                    f"最后一段速度 {args.speed:.2f} m/s"
                                )
                            else:
                                print(
                                    f"[{goal_tag}] 已加载单目标；后续会持续朝这个 goal 规划，"
                                    f"速度 {goal_speed_queue[0]:.2f} m/s，直到到达。"
                                )

                # 每一拍都重复发送一次 command，确保 deploy 留在 planner 模式。
                pub.send(build_command_message(start=False, stop=False, planner=True))

                current_track_pose = latest_live_pose if latest_live_pose is not None else latest_pose

                if goal_active and goal_pose is not None and current_track_pose is not None:
                    dx = goal_pose.x - current_track_pose.x
                    dy = goal_pose.y - current_track_pose.y
                    dist = math.hypot(dx, dy)

                    current_switch_threshold = (
                        float(args.interp_switch_threshold)
                        if goal_index < len(goal_queue) - 1
                        else float(args.arrive_threshold)
                    )

                    if dist <= current_switch_threshold:
                        if goal_index < len(goal_queue) - 1:
                            print(
                                f"[STEP] 中间 goal 已基本到达："
                                f"goal=({goal_pose.x:.3f}, {goal_pose.y:.3f}), goal_dist={dist:.3f}m"
                            )
                            goal_index += 1
                            goal_pose = goal_queue[goal_index].pose
                            goal_heading = goal_queue[goal_index].heading
                            write_goal_overlay_json(
                                out_json=args.overlay_json,
                                goal_queue=goal_queue,
                                active_goal_index=goal_index,
                                root_z=(
                                    float(latest_live_root_z)
                                    if latest_live_root_z is not None
                                    else get_latest_root_z(latest_measured_qpos, latest_target_qpos)
                                ),
                            )
                            print(
                                f"[STEP] 切到下一个 goal："
                                f"goal=({goal_pose.x:.3f}, {goal_pose.y:.3f}), "
                                f"speed={goal_speed_queue[goal_index]:.2f} m/s"
                            )
                        else:
                            print(
                                f"[DONE] 已到达目标点："
                                f"goal=({goal_pose.x:.3f}, {goal_pose.y:.3f}), goal_dist={dist:.3f}m"
                            )
                            goal_active = False
                            goal_pose = None
                            goal_heading = None
                            goal_queue = []
                            goal_speed_queue = []
                            goal_index = 0
                            clear_goal_overlay_json(args.overlay_json)
                            mode = 0
                            movement = [0.0, 0.0, 0.0]
                            facing = [1.0, 0.0, 0.0]
                            speed = -1.0
                            pub.send(
                                build_planner_message(
                                    mode=mode,
                                    movement=movement,
                                    facing=facing,
                                    speed=speed,
                                    height=-1.0,
                                )
                            )
                            elapsed = time.time() - loop_t0
                            if elapsed < dt:
                                time.sleep(dt - elapsed)
                            continue
                    else:
                        # movement 始终朝向目标点。
                        ux, uy = normalize_vec2(dx, dy)

                        # facing 希望“不要和当前 heading 差太大”。
                        # 做法：把当前朝向与采样目标 heading 做一个线性混合。
                        if latest_live_yaw is not None:
                            current_yaw = float(latest_live_yaw)
                        elif latest_measured_qpos is not None:
                            current_yaw = quat_wxyz_to_yaw(latest_measured_qpos[3:7])
                        elif latest_target_qpos is not None:
                            current_yaw = quat_wxyz_to_yaw(latest_target_qpos[3:7])
                        else:
                            current_yaw = math.atan2(uy, ux)

                        current_fx, current_fy = math.cos(current_yaw), math.sin(current_yaw)
                        desired_heading = goal_heading if goal_heading is not None else math.atan2(uy, ux)
                        desired_fx, desired_fy = math.cos(desired_heading), math.sin(desired_heading)
                        mix_fx = (1.0 - facing_blend) * current_fx + facing_blend * desired_fx
                        mix_fy = (1.0 - facing_blend) * current_fy + facing_blend * desired_fy
                        mix_fx, mix_fy = normalize_vec2(mix_fx, mix_fy)

                        mode = int(args.mode)
                        movement = [ux, uy, 0.0]
                        facing = [mix_fx, mix_fy, 0.0]
                        speed = (
                            float(goal_speed_queue[goal_index])
                            if goal_speed_queue and goal_index < len(goal_speed_queue)
                            else float(args.speed)
                        )

                        now = time.time()
                        if now - last_track_log_t > 0.5:
                            print(
                                f"[NAV] pose=({current_track_pose.x:.3f}, {current_track_pose.y:.3f}) "
                                f"goal=({goal_pose.x:.3f}, {goal_pose.y:.3f}) "
                                f"stage={goal_index + 1}/{max(1, len(goal_queue))} "
                                f"goal_dist={dist:.3f} "
                                f"speed={speed:.2f} "
                                f"movement=({ux:.3f}, {uy:.3f}) "
                                f"facing=({mix_fx:.3f}, {mix_fy:.3f})"
                            )
                            last_track_log_t = now
                else:
                    mode = 0
                    movement = [0.0, 0.0, 0.0]
                    facing = [1.0, 0.0, 0.0]
                    speed = -1.0

                # 直接发 planner message 即可；deploy 侧 ZMQManager 会把它转成 MovementState。
                pub.send(
                    build_planner_message(
                        mode=mode,
                        movement=movement,
                        facing=facing,
                        speed=speed,
                        height=-1.0,
                    )
                )

                elapsed = time.time() - loop_t0
                if elapsed < dt:
                    time.sleep(dt - elapsed)
    finally:
        clear_goal_overlay_json(args.overlay_json)
        sub.close(0)
        pub.close(0)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
