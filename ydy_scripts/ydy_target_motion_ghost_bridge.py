#!/usr/bin/env python3
"""Bridge deploy realtime target motion into terminal-A MuJoCo ghost qpos overlay."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import msgpack
import zmq


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Write deploy target qpos into MuJoCo ghost overlay JSON")
    p.add_argument("--host", default="127.0.0.1", help="Deploy realtime debug host")
    p.add_argument("--port", type=int, default=5557, help="Deploy realtime debug port")
    p.add_argument("--topic", default="g1_debug", help="Deploy realtime debug topic prefix")
    p.add_argument(
        "--out-json",
        default="ydy_scripts/outputs/mujoco_target_ghost_qpos.json",
        help="MuJoCo overlay JSON output path",
    )
    p.add_argument("--rate-limit-hz", type=float, default=30.0, help="Max JSON write rate")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_json = Path(args.out_json).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)

    ctx = zmq.Context.instance()
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.RCVHWM, 3)
    sub.setsockopt(zmq.LINGER, 0)
    sub.setsockopt_string(zmq.SUBSCRIBE, args.topic)
    sub.connect(f"tcp://{args.host}:{args.port}")

    print(f"[INFO] SUB <- tcp://{args.host}:{args.port} topic='{args.topic}'")
    print(f"[INFO] Ghost qpos JSON -> {out_json}")

    last_write_t = 0.0
    min_dt = 1.0 / max(args.rate_limit_hz, 1e-6)
    last_qpos = None

    try:
        while True:
            msg = sub.recv()
            if not msg.startswith(args.topic.encode()):
                continue

            payload = msg[len(args.topic) :]
            try:
                data = msgpack.unpackb(payload, raw=False)
            except Exception:
                continue

            bt = data.get("base_trans_target", None)
            bq = data.get("base_quat_target", None)
            jq = data.get("body_q_target", None)
            if not (isinstance(bt, (list, tuple)) and len(bt) >= 3):
                continue
            if not (isinstance(bq, (list, tuple)) and len(bq) >= 4):
                continue
            if not (isinstance(jq, (list, tuple)) and len(jq) >= 29):
                continue

            qpos = [float(v) for v in list(bt[:3]) + list(bq[:4]) + list(jq[:29])]
            if len(qpos) != 36:
                continue

            now = time.time()
            if last_qpos == qpos and (now - last_write_t) < min_dt:
                continue
            if (now - last_write_t) < min_dt:
                continue

            payload_out = {
                "qpos": qpos,
                "frame": "world",
                "timestamp": now,
                "source": "deploy_target_motion",
            }
            with out_json.open("w", encoding="utf-8") as f:
                json.dump(payload_out, f, indent=2)

            last_qpos = qpos
            last_write_t = now
    except KeyboardInterrupt:
        print("\n[INFO] Stopped ghost bridge.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
