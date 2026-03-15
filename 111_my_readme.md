# 111 验证说明：5点 Track + 实时跟踪误差（MuJoCo）

目标：
- 不再显示透明目标机器人（ghost）；
- 改为显示 5 点跟踪（目标点 + 当前点）；
- 终端 C 实时打印 5 点误差（`[ERR]`）。

## 1. 关键文件

- 触发脚本：`ydy_scripts/ydy_random_goal_planner_demo.py`
- MuJoCo overlay 渲染：`gear_sonic/utils/mujoco_sim/base_sim.py`
- 共享 track 文件：`ydy_scripts/outputs/mujoco_target_points_track.json`

## 2. 三终端启动顺序

### 终端 A：MuJoCo

```bash
cd /home/yangdianyi/my_project/Humanoid_WBC_sim/GR00T-WholeBodyControl
source .venv_sim/bin/activate
python gear_sonic/scripts/run_sim_loop.py
```

### 终端 B：Deploy

```bash
cd /home/yangdianyi/my_project/Humanoid_WBC_sim/GR00T-WholeBodyControl/gear_sonic_deploy
source ../.venv_sim/bin/activate
bash deploy.sh sim --input-type zmq_manager --output-type all --zmq-host localhost
```

出现 `Proceed with deployment? [Y/n]` 后输入 `y`。  
然后在 **终端 B** 按一次 `9`（放下机器人）。

### 终端 C：验证脚本

```bash
cd /home/yangdianyi/my_project/Humanoid_WBC_sim/GR00T-WholeBodyControl
source .venv_sim/bin/activate
python ydy_scripts/ydy_random_goal_planner_demo.py
```

## 3. 按键

- `g`：生成随机目标（先更新5点，再开始规划）
- `x`：急停
- `q`：退出

## 4. 预期现象

按 `g` 后：
1. MuJoCo 中出现两组点：
   - 目标点（红色）
   - 当前点（青色）
2. 终端 C 持续打印误差：

```text
[ERR] mean=...m max=...m head=... lh=... rh=... lf=... rf=...
```

3. 同时会有位姿跟踪日志：

```text
[TRACK] pose=(x,y) goal=(x,y) dist=...
```

## 5. 说明

- 5 点均在世界坐标系下计算并显示。
- 青色 current 点由终端 A（MuJoCo）直接从 `mj_data` 实时读取：
  - `left_wrist_yaw_link`, `right_wrist_yaw_link`
  - `left_ankle_roll_link`, `right_ankle_roll_link`
  - `head` 点由 `head_link`（若存在）或 `torso_link` + 头部偏移近似
- track payload 会持续写入：
  - `ydy_scripts/outputs/mujoco_target_points_track.json`

## 6. 常见问题

1. 看不到点
- 必须重启终端 A（run_sim_loop）加载最新 overlay 代码。
- 按 `g` 后检查 `mujoco_target_points_track.json` 是否更新。

2. 没有 `[ERR]`
- 确认 deploy 正常输出 debug（`--output-type all`）。
- 确认脚本已收到 measured qpos（否则无法算 current 5 点）。

3. 不动或不收敛
- 确认终端 B 已按 `9`。
- 看 `[TRACK] dist=...` 是否在下降。

## 7. 可选参数

```bash
python ydy_scripts/ydy_random_goal_planner_demo.py \
  --rand-min 0.4 --rand-max 1.0 \
  --arrive-threshold 0.10 \
  --mujoco-track-json ydy_scripts/outputs/mujoco_target_points_track.json
```
