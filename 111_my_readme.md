# 111 验证说明：5点 Track + 实时跟踪误差（MuJoCo）

目标：
- 不再显示透明目标机器人（ghost）；
- 改为显示 5 点跟踪（目标点 + 当前点）；
- 终端 A（MuJoCo）实时打印 5 点误差；
- 在 ZMQ planner 消息中持续注入 VR3 wrist condition；
- `G` 支持分段 waypoint 插值；
- 每次按 `G/H/J` 时，红色 target 会先重置到机器人当前位姿，再切到新目标。
- 红色 target 与青色 current 现在统一由终端 A 的 MuJoCo world frame 计算，不再由终端 C 预先算红点。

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
python ydy_scripts/ydy_random_goal_planner_demo.py \
  --goal-interp-steps 3 \
  --rand-min 0.35 \
  --rand-max 0.70 \
  --goal-bias-deg 12 \
  --goal-jitter-deg 3
```

## 3. 按键

- `g`：生成一个前向偏置的小范围行走目标
- `h`：保持站立，只把双手条件向前推一点
- `j`：保持站立，只把双手条件向上抬一点
- `r`：把当前红色 target 直接重置到机器人此刻的位置，并清零误差
- `x`：急停
- `q`：退出

说明：
- 按 `G/H/J` 时，红点都会先回到当前机器人位置；
- 然后下一轮再生成新的 target；
- `G` 会把最终目标切成多个 waypoint，机器人按序走过去；
- `H/J` 不走路，只更新手部 condition。
- 按 `R` 时，不生成新目标，只把 red target 切到 `live_current` 模式，所以红点会直接与青点重合。

## 4. 预期现象

按 `g` 后：
1. MuJoCo 中出现两组点：
   - 目标点（红色）
   - 当前点（青色）
2. 红点会先回到当前机器人位置，然后切到新的 waypoint / target。
3. 终端 A 持续打印误差：

```text
[TrackErr] mean=...m max=...m head=... lh=... rh=... lf=... rf=...
```

4. 同时会有位姿跟踪日志：

```text
[TRACK] pose=(x,y) wp=(x,y) step=i/n dist_wp=... dist_final=...
[STEP] waypoint k/n -> (x,y)
[RESET] Target reset to current robot pose. error -> 0
```

## 5. 说明

- 5 点均在终端 A 的 MuJoCo 世界坐标系下计算并显示。
- red target 的来源只有两种：
  - `live_current`：直接取 MuJoCo 当前 live 5 点，`R` 和启动初始化用这个模式；
  - `qpos`：终端 C 只发送目标 `qpos` 和可选手部覆盖点，终端 A 再用 MuJoCo FK 生成红点。
- 青色 current 点由终端 A（MuJoCo）直接从 `mj_data` 实时读取：
  - `left_wrist_yaw_link`, `right_wrist_yaw_link`
  - `left_ankle_roll_link`, `right_ankle_roll_link`
  - `head` 点由 `head_link`（若存在）或 `torso_link` + 头部偏移近似
- track payload 会持续写入：
  - `ydy_scripts/outputs/mujoco_target_points_track.json`

## 6. 常见问题

1. 看不到点
- 必须重启终端 A（run_sim_loop）加载最新 overlay 代码。
- 按 `g/h/j` 后检查 `mujoco_target_points_track.json` 是否更新。

2. 没有 `[TrackErr]`
- 确认 deploy 正常输出 debug（`--output-type all`）。
- 确认脚本已收到 measured qpos（否则无法算 current 5 点）。

3. 不动或不收敛
- 确认终端 B 已按 `9`。
- 看 `[TRACK] dist_wp=...` 和 `dist_final=...` 是否在下降。

## 7. 可选参数

```bash
python ydy_scripts/ydy_random_goal_planner_demo.py \
  --rand-min 0.35 --rand-max 0.70 \
  --arrive-threshold 0.10 \
  --goal-interp-steps 3 \
  --mujoco-track-json ydy_scripts/outputs/mujoco_target_points_track.json
```

## 8. Wrist Condition（新增）

默认开启：脚本会在每帧 planner 消息里附带：
- `vr_3pt_position`（9维，left/right wrist + head，root局部坐标）
- `vr_3pt_orientation`（12维，3个四元数，root局部坐标）

按 `g/h/j` 时，会基于当前 `qpos` 重新生成一次 wrist 条件目标：
- `g`：冻结当前手，不额外加手偏移；
- `h`：按步长增加双手前伸；
- `j`：按步长增加双手抬高。

相关参数：
- `--wrist-forward-offset`（默认 `0.00` m）
- `--wrist-up-offset`（默认 `0.00` m）
- `--wrist-lateral-offset`（默认 `0.00` m，左右手对称）
- `--wrist-forward-step`（默认 `0.05` m）
- `--wrist-up-step`（默认 `0.05` m）

关闭该功能：

```bash
python ydy_scripts/ydy_random_goal_planner_demo.py --disable-vr3-wrist-condition
```

## 9. 终端 A 可视化整台 Target Motion Robot（新增）

如果你不想看终端 3 的独立 viewer，而是想直接在终端 A 的 MuJoCo 里看整台 target/ref robot，可以用 ghost qpos 桥接脚本。

终端 A：

```bash
cd /home/yangdianyi/my_project/Humanoid_WBC_sim/GR00T-WholeBodyControl
source .venv_sim/bin/activate
python gear_sonic/scripts/run_sim_loop.py \
  --target-ghost-qpos-file ydy_scripts/outputs/mujoco_target_ghost_qpos.json \
  --target-ghost-alpha 0.35
```

终端 B：

```bash
cd /home/yangdianyi/my_project/Humanoid_WBC_sim/GR00T-WholeBodyControl/gear_sonic_deploy
source ../.venv_sim/bin/activate
bash deploy.sh sim --input-type zmq_manager --output-type all --zmq-host localhost
```

终端 C：

```bash
cd /home/yangdianyi/my_project/Humanoid_WBC_sim/GR00T-WholeBodyControl
source .venv_sim/bin/activate
python ydy_scripts/ydy_target_motion_ghost_bridge.py \
  --host 127.0.0.1 \
  --port 5557 \
  --topic g1_debug \
  --out-json ydy_scripts/outputs/mujoco_target_ghost_qpos.json
```

说明：
- 这个 ghost robot 显示的是 deploy 当前输出的 `target/ref motion`；
- 不是 measured robot；
- 数据来自 `base_trans_target + base_quat_target + body_q_target`；
- 如果你还在用 5 点 track，请不要和这个 ghost qpos 文件共用同一个 JSON 路径。

## 10. 补充：Target Position Planner Demo（当前推荐）

这一部分对应当前新的脚本：
- `ydy_scripts/ydy_target_position_planner_demo.py`

它和前面 `ydy_random_goal_planner_demo.py` 的区别是：
- 不再做 5 点 target/current track 验证；
- 改成“给 planner 一个 root-level 的目标点 / 目标朝向”；
- 终端 A 负责：
  - 显示 deploy 输出的 `ref robot`
  - 显示手工可编辑的 goal pose
  - 打印 `live robot` 和 `ref robot` 的 root pose 误差
- 终端 C 负责：
  - 读取终端 A 导出的 `live root`
  - 读取终端 A 导出的 `editable goal`
  - 按键后给终端 B 持续发送 planner 指令

### 10.0 初版 Target Goal 运行方式（不包含上半身约束）

这里记录当前这套“root-level target goal”最基本的运行命令。

说明：
- 这是初版 target goal 运行方式；
- 只做 locomotion / root goal 导航；
- 不包含 upper body / hand action constraint；
- 终端 A 负责显示 live robot、ref robot、goal arrows 和 root error；
- 终端 C 只给终端 B 发送 planner 的目标位置 / 朝向相关指令。

终端 A：

```bash
cd /home/yangdianyi/my_project/Humanoid_WBC_sim/GR00T-WholeBodyControl
source .venv_sim/bin/activate
python gear_sonic/scripts/run_sim_loop.py \
  --target-ghost-zmq-enable \
  --target-ghost-zmq-host 127.0.0.1 \
  --target-ghost-zmq-port 5557 \
  --target-ghost-zmq-topic g1_debug \
  --target-ghost-alpha 0.35
```

终端 B：

```bash
cd /home/yangdianyi/my_project/Humanoid_WBC_sim/GR00T-WholeBodyControl/gear_sonic_deploy
source ../.venv_sim/bin/activate
bash deploy.sh sim \
  --input-type zmq_manager \
  --output-type zmq \
  --zmq-host localhost \
  --zmq-out-port 5557 \
  --zmq-out-topic g1_debug
```

终端 C：

```bash
cd /home/yangdianyi/my_project/Humanoid_WBC_sim/GR00T-WholeBodyControl
source .venv_sim/bin/activate
python ydy_scripts/ydy_target_position_planner_demo.py \
  --host 127.0.0.1 \
  --in-port 5556 \
  --out-port 5557 \
  --debug-topic g1_debug
```

### 10.1 关键文件

- 终端 A MuJoCo / overlay / root error：
  - `gear_sonic/utils/mujoco_sim/base_sim.py`
- 终端 A 导出的 live root：
  - `ydy_scripts/outputs/mujoco_live_root_pose.json`
- 终端 A 导出的手工 goal：
  - `ydy_scripts/outputs/mujoco_editable_goal_pose.json`
- 终端 A / C 共用的 goal marker overlay：
  - `ydy_scripts/outputs/mujoco_target_points_track.json`
- 终端 C planner demo：
  - `ydy_scripts/ydy_target_position_planner_demo.py`

### 10.2 三终端命令

#### 终端 A：MuJoCo

```bash
cd /home/yangdianyi/my_project/Humanoid_WBC_sim/GR00T-WholeBodyControl
source .venv_sim/bin/activate
python gear_sonic/scripts/run_sim_loop.py \
  --target-ghost-zmq-enable \
  --target-ghost-zmq-host 127.0.0.1 \
  --target-ghost-zmq-port 5557 \
  --target-ghost-zmq-topic g1_debug \
  --target-ghost-alpha 0.35
```

#### 终端 B：Deploy

```bash
cd /home/yangdianyi/my_project/Humanoid_WBC_sim/GR00T-WholeBodyControl/gear_sonic_deploy
source ../.venv_sim/bin/activate
bash deploy.sh sim \
  --input-type zmq_manager \
  --output-type zmq \
  --zmq-host localhost \
  --zmq-out-port 5557 \
  --zmq-out-topic g1_debug
```

#### 终端 C：Target Position Planner Demo

```bash
cd /home/yangdianyi/my_project/Humanoid_WBC_sim/GR00T-WholeBodyControl
source .venv_sim/bin/activate
python ydy_scripts/ydy_target_position_planner_demo.py \
  --host 127.0.0.1 \
  --in-port 5556 \
  --out-port 5557 \
  --debug-topic g1_debug
```

### 10.3 终端 A：新增交互

终端 A 现在除了显示 `ref robot`，还会显示一个“可编辑 goal pose”：
- 黄色大点：goal 的 root position
- 橙色小点：goal 的 facing 方向（只表示水平 yaw）
- 这个 goal 与机器人 root 在同一个水平面上，只调 `x/y/yaw`

键位说明（焦点必须在 MuJoCo viewer 上）：
- `M`：把 editable goal 重置到当前机器人 root pose
- `I` / `K`：沿 world `x` 正 / 负方向移动 goal（每次约 `1m`）
- `J` / `L`：沿 world `y` 负 / 正方向移动 goal（每次约 `1m`）
- `U` / `O`：goal yaw 左转 / 右转（每次约 `5deg`）
- `Enter`：把当前 `ref motion` 的 root position 一次性平移到当前 live robot 位置

说明：
- `Enter` 不是持续绑定，只是“一次性重锚定”；
- 现在 `Enter` 只改 `ref robot` 的 root position，不改 ref 的 quaternion；
- 因此可以用它来消除累计偏差，再看这一轮规划误差。

### 10.4 终端 A：现在会打印什么

终端 A 每隔一段时间会打印 `live robot` 和 `ref robot` 的 root pose 误差，例如：

```text
[RefRootErr] live=(...) ref=(...) dx=... dy=... dz=... dist_xy=... dist_xyz=... yaw_err=...deg
```

这里的语义是：
- `dist_xy`：live root 和 ref root 的平面距离
- `dist_xyz`：三维距离
- `yaw_err`：两者的水平朝向误差

这部分误差现在统一由终端 A 计算，因为 A 同时持有：
- live robot 的 `mj_data`
- ref robot 的 ghost / target root pose

### 10.5 终端 C：现在的按键语义

终端 C 当前的按键：
- `g`：优先读取终端 A 的手工 editable goal，并把它作为 planner goal
- `h`：忽略手工 goal，采样一个更远一些的随机目标
- `j`：忽略手工 goal，采样一个约 `10m` 的随机远目标
- `r`：清掉当前 goal，回 idle
- `x`：发送 stop
- `q`：退出前先发 idle

注意：
- 当前 `g` 已经不是“随机近目标优先”，而是“手工 goal 优先”；
- 如果终端 A 的 `mujoco_editable_goal_pose.json` 不存在或过期，`g` 才会退回随机近目标；
- `h/j` 一直是随机目标，不读手工 goal。
- 终端 C 不再使用 `pre-target`；
- 现在会从当前 root 到最终 goal 自动插值出若干个中间 goal；
- 插值点数有两个依据，取两者较大值：
  - 距离：默认每 `5m` 至少增加 `1` 个中间 goal；
  - 朝向：默认每 `5deg` 至少增加 `1` 个中间 goal；
- 中间 goal 的位置会插值；
- 中间 goal 的 heading 不再单独做角度插值，而是直接指向“下一个 goal”；
- 最后一个 goal 才保留最终 target heading；
- 当当前朝向和目标朝向差小于阈值时，不再鼓弧，所有 subgoal 都落在当前位置到目标位置的连线上；
- 当朝向差大于阈值时，才生成弧线；
- 弧线往哪边鼓只由“目标朝向相对当前朝向偏左还是偏右”决定：
  - 目标朝向偏右：从左边过去；
  - 目标朝向偏左：从右边过去；
- 每个时刻发给 planner 的 `movement_direction` 和 `facing_direction`，
  都统一取“当前 root 指向当前 active goal 的连线方向”；
- 空间轨迹不是“当前 root 到目标 root 的直线连线”，而是带弧度的曲线轨迹；
- 当前正在 follow 的 active goal 会在终端 A 里被额外高亮显示；
- 中间 goal 进入约 `1.0m` 范围内就切到下一个；
- 中间插值 goal 默认速度是 `0.25 m/s`；
- 最后一个 goal 默认速度是 `0.30 m/s`。
- 终端 A 里这些 goal 现在显示为箭头，不再只是点；箭头方向就是各自的 heading。

### 10.6 终端 C：现在打印的日志含义

终端 C 现在会打印：

```text
[NAV] pose=(x,y) goal=(x,y) stage=i/n goal_dist=... speed=...
```

这里的 `goal_dist` 只是：
- 当前 live root 到 goal 的导航距离

它不是 tracking error。  
真正的 `robot vs ref_robot` root pose 误差已经挪到终端 A 打印。

### 10.7 当前链路的数据流

1. 终端 A MuJoCo 运行时，会持续写：
   - `mujoco_live_root_pose.json`
   - `mujoco_editable_goal_pose.json`
2. 终端 C 读取这两个文件：
   - `live_root` 用来确定“当前机器人 root 在哪里、朝哪”
   - `editable_goal` 用来确定 `g` 时的目标点和目标朝向
3. 终端 C 把 goal 转成持续的 planner 指令，通过 `5556` 发给终端 B
4. 终端 B 生成新的 ref motion，并通过 `5557/g1_debug` 输出
5. 终端 A 订阅 `g1_debug`，显示 ref robot，并打印 root pose error

### 10.8 关于鼠标拖动

当前版本还没有做“直接用鼠标在 MuJoCo 里拖 goal”。

原因：
- 当前终端 A 用的是 `mujoco.viewer.launch_passive(..., key_callback=...)`
- 这条链路目前稳定可控的是键盘回调
- 鼠标拖动如果硬接，比较容易把现有 viewer 交互弄得不稳定

所以目前先采用：
- MuJoCo 内可视化 goal
- 键盘微调 `x/y/yaw`
- 终端 C 按 `g` 读取这个手工 goal

如果后面要继续扩展，可以考虑做：
- 鼠标点地面设置 goal 的 `x/y`
- 键盘只负责调 `yaw`
