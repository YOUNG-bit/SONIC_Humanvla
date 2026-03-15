"""MuJoCo simulation environment and loop for the G1 (and H1) humanoid robots.

DefaultEnv owns the MuJoCo model/data, computes PD torques from Unitree SDK
commands, steps physics, and publishes observations back via the SDK bridge.
BaseSimulator wraps DefaultEnv with rate-limiting and viewer/image update loops.
"""

import os
import pathlib
import json
from pathlib import Path
import pickle
import tempfile
from threading import Lock, Thread
import time
from typing import Dict
import xml.etree.ElementTree as ET

import mujoco
import mujoco.viewer
import numpy as np
from scipy.spatial.transform import Rotation
from unitree_sdk2py.core.channel import ChannelFactoryInitialize

from gear_sonic.utils.mujoco_sim.metric_utils import check_contact, check_height
from gear_sonic.utils.mujoco_sim.sim_utils import get_subtree_body_names
from gear_sonic.utils.mujoco_sim.unitree_sdk2py_bridge import ElasticBand, UnitreeSdk2Bridge
from gear_sonic.utils.mujoco_sim.robot import Robot

GEAR_SONIC_ROOT = Path(__file__).resolve().parent.parent.parent.parent


class DefaultEnv:
    """Base environment class that handles simulation environment setup and step"""

    def __init__(
        self,
        config: Dict[str, any],
        env_name: str = "default",
        camera_configs: Dict[str, any] = {},
        onscreen: bool = False,
        offscreen: bool = False,
        enable_image_publish: bool = False,
    ):
        self.config = config
        self.env_name = env_name
        self.robot = Robot(self.config)
        self.num_body_dof = self.robot.NUM_JOINTS
        self.num_hand_dof = self.robot.NUM_HAND_JOINTS
        self.sim_dt = self.config["SIMULATE_DT"]
        self.obs = None
        self.torques = np.zeros(self.num_body_dof + self.num_hand_dof * 2)
        self.torque_limit = np.array(self.robot.MOTOR_EFFORT_LIMIT_LIST)
        self.camera_configs = camera_configs

        self.reward_lock = Lock()
        self.unitree_bridge = None
        self.onscreen = onscreen

        self.init_scene()
        self.last_reward = 0

        self.offscreen = offscreen
        if self.offscreen:
            self.init_renderers()
        self.image_dt = self.config.get("IMAGE_DT", 0.033333)
        self.image_publish_process = None

    def start_image_publish_subprocess(self, start_method: str = "spawn", camera_port: int = 5555):
        from gear_sonic.utils.mujoco_sim.image_publish_utils import ImagePublishProcess

        if len(self.camera_configs) == 0:
            print(
                "Warning: No camera configs provided, image publishing subprocess will not be started"
            )
            return
        start_method = self.config.get("MP_START_METHOD", "spawn")
        self.image_publish_process = ImagePublishProcess(
            camera_configs=self.camera_configs,
            image_dt=self.image_dt,
            zmq_port=camera_port,
            start_method=start_method,
            verbose=self.config.get("verbose", False),
        )
        self.image_publish_process.start_process()

    def _get_dof_indices_by_class(self):
        with tempfile.NamedTemporaryFile(mode="w+", delete=False, suffix=".xml") as f:
            mujoco.mj_saveLastXML(f.name, self.mj_model)
            temp_xml_path = f.name

        try:
            tree = ET.parse(temp_xml_path)
            root = tree.getroot()

            joint_class_map = {}
            for joint_element in root.findall(".//joint[@class]"):
                joint_name = joint_element.get("name")
                joint_class = joint_element.get("class")
                if joint_name and joint_class:
                    joint_id = mujoco.mj_name2id(
                        self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
                    )
                    if joint_id != -1:
                        dof_adr = self.mj_model.jnt_dofadr[joint_id]
                        if joint_class not in joint_class_map:
                            joint_class_map[joint_class] = []
                        joint_class_map[joint_class].append(dof_adr)
        finally:
            os.remove(temp_xml_path)

        return joint_class_map

    def _get_default_dof_properties(self):
        with tempfile.NamedTemporaryFile(mode="w+", delete=False, suffix=".xml") as f:
            mujoco.mj_saveLastXML(f.name, self.mj_model)
            temp_xml_path = f.name

        try:
            tree = ET.parse(temp_xml_path)
            root = tree.getroot()

            default_dof_properties = {}
            for default_element in root.findall(".//default/default[@class]"):
                class_name = default_element.get("class")
                joint_element = default_element.find("joint")
                if class_name and joint_element is not None:
                    properties = {}
                    if "damping" in joint_element.attrib:
                        properties["damping"] = float(joint_element.get("damping"))
                    if "armature" in joint_element.attrib:
                        properties["armature"] = float(joint_element.get("armature"))
                    if "frictionloss" in joint_element.attrib:
                        properties["frictionloss"] = float(joint_element.get("frictionloss"))

                    if properties:
                        default_dof_properties[class_name] = properties
        finally:
            os.remove(temp_xml_path)

        return default_dof_properties

    def init_scene(self):
        """Initialize the default robot scene"""
        xml_path = str(pathlib.Path(GEAR_SONIC_ROOT) / self.config["ROBOT_SCENE"])
        self.mj_model = mujoco.MjModel.from_xml_path(xml_path)
        self.mj_data = mujoco.MjData(self.mj_model)
        self.mj_model.opt.timestep = self.sim_dt
        self.torso_index = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.root_body = "pelvis"
        self.root_body_id = self.mj_model.body(self.root_body).id

        self.joint_class_map = self._get_dof_indices_by_class()

        self.perform_sysid_search = self.config.get("perform_sysid_search", False)

        # Check for static root link (fixed base)
        self.use_floating_root_link = "floating_base_joint" in [
            self.mj_model.joint(i).name for i in range(self.mj_model.njnt)
        ]
        self.use_constrained_root_link = "constrained_base_joint" in [
            self.mj_model.joint(i).name for i in range(self.mj_model.njnt)
        ]

        # MuJoCo qpos/qvel arrays start with root DOFs before joint DOFs:
        # floating base has 7 qpos (pos + quat) and 6 qvel (lin + ang velocity)
        if self.use_floating_root_link:
            self.qpos_offset = 7
            self.qvel_offset = 6
        else:
            if self.use_constrained_root_link:
                self.qpos_offset = 1
                self.qvel_offset = 1
            else:
                raise ValueError(
                    "No root link found --"
                    "The absolute static root will make the simulation unstable."
                )

        # Enable the elastic band
        if self.config["ENABLE_ELASTIC_BAND"] and self.use_floating_root_link:
            self.elastic_band = ElasticBand()
            if "g1" in self.config["ROBOT_TYPE"]:
                if self.config["enable_waist"]:
                    self.band_attached_link = self.mj_model.body("pelvis").id
                else:
                    self.band_attached_link = self.mj_model.body("torso_link").id
            elif "h1" in self.config["ROBOT_TYPE"]:
                self.band_attached_link = self.mj_model.body("torso_link").id
            else:
                self.band_attached_link = self.mj_model.body("base_link").id

            if self.onscreen:
                self.viewer = mujoco.viewer.launch_passive(
                    self.mj_model,
                    self.mj_data,
                    key_callback=self.elastic_band.MujuocoKeyCallback,
                    show_left_ui=False,
                    show_right_ui=False,
                )
            else:
                mujoco.mj_forward(self.mj_model, self.mj_data)
                self.viewer = None
        else:
            if self.onscreen:
                self.viewer = mujoco.viewer.launch_passive(
                    self.mj_model, self.mj_data, show_left_ui=False, show_right_ui=False
                )
            else:
                mujoco.mj_forward(self.mj_model, self.mj_data)
                self.viewer = None

        if self.viewer:
            self.viewer.cam.azimuth = 120
            self.viewer.cam.elevation = -30
            self.viewer.cam.distance = 2.0
            self.viewer.cam.lookat = np.array([0, 0, 0.5])
            self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            self.viewer.cam.trackbodyid = self.mj_model.body("pelvis").id

        # Optional external ghost-target overlay in MuJoCo viewer.
        # This is visual-only (user_scn), so there is no physical interaction.
        target_ghost_qpos_file = self.config.get("TARGET_GHOST_QPOS_FILE", "")
        self.target_ghost_qpos_file = (
            Path(target_ghost_qpos_file) if target_ghost_qpos_file else None
        )
        self.target_ghost_alpha = float(self.config.get("TARGET_GHOST_ALPHA", 0.45))
        self._target_ghost_mtime = -1.0
        self._target_ghost_qpos: np.ndarray | None = None
        self._target_track_target_points: dict[str, np.ndarray] = {}
        self._target_track_current_points: dict[str, np.ndarray] = {}
        self._target_ghost_data = mujoco.MjData(self.mj_model)
        self._target_ghost_warned_no_scene = False
        self._target_ghost_loaded_once = False
        self._target_ghost_drawn_once = False
        robot_body_names = get_subtree_body_names(self.mj_model, self.mj_model.body(self.root_body).id)
        robot_body_ids = {self.mj_model.body(n).id for n in robot_body_names}
        # Render robot geoms as a visual-only ghost (excluding planes).
        self._target_ghost_geom_ids = [
            gid
            for gid in range(self.mj_model.ngeom)
            if int(self.mj_model.geom_bodyid[gid]) in robot_body_ids
            and int(self.mj_model.geom_type[gid]) != int(mujoco.mjtGeom.mjGEOM_PLANE)
        ]
        # Live current-point tracking anchors (from sim mj_data, not external JSON).
        self._track_head_offset_local = np.array([0.0, 0.0, 0.24], dtype=np.float64)
        self._track_head_render_offset = 0.20  # 20 cm along torso->head direction
        self._track_anchor_ids: dict[str, int] = {}
        anchor_candidates = {
            "head": ["head_link", "torso_link"],
            "left_hand": ["left_wrist_yaw_link", "left_wrist_pitch_link", "left_wrist_roll_link"],
            "right_hand": ["right_wrist_yaw_link", "right_wrist_pitch_link", "right_wrist_roll_link"],
            "left_foot": ["left_ankle_roll_link", "left_ankle_pitch_link"],
            "right_foot": ["right_ankle_roll_link", "right_ankle_pitch_link"],
        }
        for label, names in anchor_candidates.items():
            for name in names:
                body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, name)
                if body_id >= 0:
                    self._track_anchor_ids[label] = int(body_id)
                    break
        self._track_torso_body_id = -1
        self._track_head_body_id = -1
        torso_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        if torso_id >= 0:
            self._track_torso_body_id = int(torso_id)
        head_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "head_link")
        if head_id >= 0:
            self._track_head_body_id = int(head_id)

        self.body_joint_index = []
        self.left_hand_index = []
        self.right_hand_index = []
        for i in range(self.mj_model.njnt):
            name = self.mj_model.joint(i).name
            if any(
                [
                    part_name in name
                    for part_name in ["hip", "knee", "ankle", "waist", "shoulder", "elbow", "wrist"]
                ]
            ):
                self.body_joint_index.append(i)
            elif "left_hand" in name:
                self.left_hand_index.append(i)
            elif "right_hand" in name:
                self.right_hand_index.append(i)

        assert len(self.body_joint_index) == self.robot.NUM_JOINTS
        assert len(self.left_hand_index) == self.robot.NUM_HAND_JOINTS
        assert len(self.right_hand_index) == self.robot.NUM_HAND_JOINTS

        self.body_joint_index = np.array(self.body_joint_index)
        self.left_hand_index = np.array(self.left_hand_index)
        self.right_hand_index = np.array(self.right_hand_index)

    def init_renderers(self):
        self.renderers = {}
        for camera_name, camera_config in self.camera_configs.items():
            renderer = mujoco.Renderer(
                self.mj_model, height=camera_config["height"], width=camera_config["width"]
            )
            self.renderers[camera_name] = renderer

    def compute_body_torques(self) -> np.ndarray:
        # PD control: tau = tau_ff + kp * (q_des - q) + kd * (dq_des - dq)
        body_torques = np.zeros(self.num_body_dof)
        if self.unitree_bridge is not None and self.unitree_bridge.low_cmd:
            for i in range(self.unitree_bridge.num_body_motor):
                if self.unitree_bridge.use_sensor:
                    body_torques[i] = (
                        self.unitree_bridge.low_cmd.motor_cmd[i].tau
                        + self.unitree_bridge.low_cmd.motor_cmd[i].kp
                        * (self.unitree_bridge.low_cmd.motor_cmd[i].q - self.mj_data.sensordata[i])
                        + self.unitree_bridge.low_cmd.motor_cmd[i].kd
                        * (
                            self.unitree_bridge.low_cmd.motor_cmd[i].dq
                            - self.mj_data.sensordata[i + self.unitree_bridge.num_body_motor]
                        )
                    )
                else:
                    body_torques[i] = (
                        self.unitree_bridge.low_cmd.motor_cmd[i].tau
                        + self.unitree_bridge.low_cmd.motor_cmd[i].kp
                        * (
                            self.unitree_bridge.low_cmd.motor_cmd[i].q
                            - self.mj_data.qpos[self.body_joint_index[i] + self.qpos_offset - 1]
                        )
                        + self.unitree_bridge.low_cmd.motor_cmd[i].kd
                        * (
                            self.unitree_bridge.low_cmd.motor_cmd[i].dq
                            - self.mj_data.qvel[self.body_joint_index[i] + self.qvel_offset - 1]
                        )
                    )
        return body_torques

    def get_head_pose(self) -> np.ndarray:
        root_pos = self.mj_data.body("torso_link").xpos.copy()
        # Reorder quaternion from MuJoCo [w,x,y,z] to scipy [x,y,z,w]
        root_quat = self.mj_data.body("torso_link").xquat.copy()[[1, 2, 3, 0]]
        head_pos = root_pos + Rotation.from_quat(root_quat).apply(np.array([0.0, 0.0, -0.044]))
        return np.concatenate((head_pos, root_quat))

    def get_root_vel(self) -> np.ndarray:
        return self.mj_data.qvel[:6]

    def compute_hand_torques(self) -> np.ndarray:
        left_hand_torques = np.zeros(self.num_hand_dof)
        right_hand_torques = np.zeros(self.num_hand_dof)
        if self.unitree_bridge is not None and self.unitree_bridge.low_cmd:
            for i in range(self.unitree_bridge.num_hand_motor):
                left_hand_torques[i] = (
                    self.unitree_bridge.left_hand_cmd.motor_cmd[i].tau
                    + self.unitree_bridge.left_hand_cmd.motor_cmd[i].kp
                    * (
                        self.unitree_bridge.left_hand_cmd.motor_cmd[i].q
                        - self.mj_data.qpos[self.left_hand_index[i] + self.qpos_offset - 1]
                    )
                    + self.unitree_bridge.left_hand_cmd.motor_cmd[i].kd
                    * (
                        self.unitree_bridge.left_hand_cmd.motor_cmd[i].dq
                        - self.mj_data.qvel[self.left_hand_index[i] + self.qvel_offset - 1]
                    )
                )
                right_hand_torques[i] = (
                    self.unitree_bridge.right_hand_cmd.motor_cmd[i].tau
                    + self.unitree_bridge.right_hand_cmd.motor_cmd[i].kp
                    * (
                        self.unitree_bridge.right_hand_cmd.motor_cmd[i].q
                        - self.mj_data.qpos[self.right_hand_index[i] + self.qpos_offset - 1]
                    )
                    + self.unitree_bridge.right_hand_cmd.motor_cmd[i].kd
                    * (
                        self.unitree_bridge.right_hand_cmd.motor_cmd[i].dq
                        - self.mj_data.qvel[self.right_hand_index[i] + self.qvel_offset - 1]
                    )
                )
        return np.concatenate((left_hand_torques, right_hand_torques))

    def compute_body_qpos(self) -> np.ndarray:
        body_qpos = np.zeros(self.num_body_dof)
        if self.unitree_bridge is not None and self.unitree_bridge.low_cmd:
            for i in range(self.unitree_bridge.num_body_motor):
                body_qpos[i] = self.unitree_bridge.low_cmd.motor_cmd[i].q
        return body_qpos

    def compute_hand_qpos(self) -> np.ndarray:
        hand_qpos = np.zeros(self.num_hand_dof * 2)
        if self.unitree_bridge is not None and self.unitree_bridge.low_cmd:
            for i in range(self.unitree_bridge.num_hand_motor):
                hand_qpos[i] = self.unitree_bridge.left_hand_cmd.motor_cmd[i].q
                hand_qpos[i + self.num_hand_dof] = self.unitree_bridge.right_hand_cmd.motor_cmd[i].q
        return hand_qpos

    def prepare_obs(self) -> Dict[str, any]:
        obs = {}
        if self.use_floating_root_link:
            obs["floating_base_pose"] = self.mj_data.qpos[:7]
            obs["floating_base_vel"] = self.mj_data.qvel[:6]
            obs["floating_base_acc"] = self.mj_data.qacc[:6]
        else:
            obs["floating_base_pose"] = np.zeros(7)
            obs["floating_base_vel"] = np.zeros(6)
            obs["floating_base_acc"] = np.zeros(6)

        obs["secondary_imu_quat"] = self.mj_data.xquat[self.torso_index]

        pose = np.zeros(13)
        torso_link = self.mj_model.body("torso_link").id
        # mj_objectVelocity returns [ang_vel, lin_vel]; swap to [lin_vel, ang_vel]
        mujoco.mj_objectVelocity(
            self.mj_model, self.mj_data, mujoco.mjtObj.mjOBJ_BODY, torso_link, pose[7:13], 1
        )
        pose[7:10], pose[10:13] = (
            pose[10:13],
            pose[7:10].copy(),
        )
        obs["secondary_imu_vel"] = pose[7:13]

        obs["body_q"] = self.mj_data.qpos[self.body_joint_index + 7 - 1]
        obs["body_dq"] = self.mj_data.qvel[self.body_joint_index + 6 - 1]
        obs["body_ddq"] = self.mj_data.qacc[self.body_joint_index + 6 - 1]
        obs["body_tau_est"] = self.mj_data.actuator_force[self.body_joint_index - 1]
        if self.num_hand_dof > 0:
            obs["left_hand_q"] = self.mj_data.qpos[self.left_hand_index + self.qpos_offset - 1]
            obs["left_hand_dq"] = self.mj_data.qvel[self.left_hand_index + self.qvel_offset - 1]
            obs["left_hand_ddq"] = self.mj_data.qacc[self.left_hand_index + self.qvel_offset - 1]
            obs["left_hand_tau_est"] = self.mj_data.actuator_force[self.left_hand_index - 1]
            obs["right_hand_q"] = self.mj_data.qpos[self.right_hand_index + self.qpos_offset - 1]
            obs["right_hand_dq"] = self.mj_data.qvel[self.right_hand_index + self.qvel_offset - 1]
            obs["right_hand_ddq"] = self.mj_data.qacc[self.right_hand_index + self.qvel_offset - 1]
            obs["right_hand_tau_est"] = self.mj_data.actuator_force[self.right_hand_index - 1]
        obs["time"] = self.mj_data.time
        return obs

    def sim_step(self):
        self.obs = self.prepare_obs()
        self.unitree_bridge.PublishLowState(self.obs)
        if self.unitree_bridge.joystick:
            self.unitree_bridge.PublishWirelessController()
        if self.elastic_band:
            if self.elastic_band.enable and self.use_floating_root_link:
                pose = np.concatenate(
                    [
                        self.mj_data.xpos[self.band_attached_link],
                        self.mj_data.xquat[self.band_attached_link],
                        np.zeros(6),
                    ]
                )
                mujoco.mj_objectVelocity(
                    self.mj_model,
                    self.mj_data,
                    mujoco.mjtObj.mjOBJ_BODY,
                    self.band_attached_link,
                    pose[7:13],
                    0,
                )
                pose[7:10], pose[10:13] = pose[10:13], pose[7:10].copy()
                self.mj_data.xfrc_applied[self.band_attached_link] = self.elastic_band.Advance(pose)
            else:
                self.mj_data.xfrc_applied[self.band_attached_link] = np.zeros(6)
        body_torques = self.compute_body_torques()
        hand_torques = self.compute_hand_torques()
        # -1: actuator array is 0-based while joint indices from the model are 1-based
        self.torques[self.body_joint_index - 1] = body_torques
        if self.num_hand_dof > 0:
            self.torques[self.left_hand_index - 1] = hand_torques[: self.num_hand_dof]
            self.torques[self.right_hand_index - 1] = hand_torques[self.num_hand_dof :]

        self.torques = np.clip(self.torques, -self.torque_limit, self.torque_limit)

        if self.config["FREE_BASE"]:
            # Prepend 6 zeros for the floating-base root DOF actuators
            self.mj_data.ctrl = np.concatenate((np.zeros(6), self.torques))
        else:
            self.mj_data.ctrl = self.torques
        mujoco.mj_step(self.mj_model, self.mj_data)

        self.check_fall()

    def apply_perturbation(self, key):
        perturbation_x_body = 0.0
        perturbation_y_body = 0.0
        if key == "up":
            perturbation_x_body = 1.0
        elif key == "down":
            perturbation_x_body = -1.0
        elif key == "left":
            perturbation_y_body = 1.0
        elif key == "right":
            perturbation_y_body = -1.0

        vel_body = np.array([perturbation_x_body, perturbation_y_body, 0.0])
        vel_world = np.zeros(3)
        base_quat = self.mj_data.qpos[3:7]
        mujoco.mju_rotVecQuat(vel_world, vel_body, base_quat)

        self.mj_data.qvel[0] += vel_world[0]
        self.mj_data.qvel[1] += vel_world[1]
        mujoco.mj_forward(self.mj_model, self.mj_data)

    def update_viewer(self):
        if self.viewer is not None:
            self._update_target_ghost_overlay()
            self.viewer.sync()

    def _update_target_ghost_overlay(self):
        if self.viewer is None or self.target_ghost_qpos_file is None:
            return
        if not self.target_ghost_qpos_file.exists():
            return

        try:
            mtime = self.target_ghost_qpos_file.stat().st_mtime
            if mtime > self._target_ghost_mtime:
                with self.target_ghost_qpos_file.open("r", encoding="utf-8") as f:
                    raw = json.load(f)

                # Track mode payload:
                # {"target": {k:[x,y,z]}, "current": {k:[x,y,z]}, "error": {...}}
                if isinstance(raw, dict) and (
                    isinstance(raw.get("target"), dict) or isinstance(raw.get("current"), dict)
                ):
                    def _to_points_dict(obj):
                        out = {}
                        if not isinstance(obj, dict):
                            return out
                        for k, v in obj.items():
                            if isinstance(v, (list, tuple)) and len(v) >= 3:
                                out[k] = np.array([float(v[0]), float(v[1]), float(v[2])], dtype=np.float64)
                        return out

                    self._target_track_target_points = _to_points_dict(raw.get("target", {}))
                    self._target_track_current_points = _to_points_dict(raw.get("current", {}))
                    self._target_ghost_qpos = None
                    self._target_ghost_mtime = mtime
                    if not self._target_ghost_loaded_once:
                        print(
                            f"[GhostOverlay] loaded 5-point track payload from {self.target_ghost_qpos_file}"
                        )
                        self._target_ghost_loaded_once = True

                qpos = None
                # Support {"qpos":[...]} and raw list formats.
                if isinstance(raw, dict) and isinstance(raw.get("qpos"), (list, tuple)):
                    qpos = np.asarray(raw["qpos"], dtype=np.float64)
                elif isinstance(raw, (list, tuple)):
                    qpos = np.asarray(raw, dtype=np.float64)

                if qpos is not None and qpos.size >= self.mj_model.nq:
                    self._target_ghost_qpos = qpos[: self.mj_model.nq].copy()
                    self._target_ghost_mtime = mtime
                    if not self._target_ghost_loaded_once:
                        print(
                            f"[GhostOverlay] loaded qpos from {self.target_ghost_qpos_file} "
                            f"(nq={self._target_ghost_qpos.size})"
                        )
                        self._target_ghost_loaded_once = True
        except Exception:
            return

        try:
            with self.viewer.lock():
                scn = self.viewer.user_scn
                if scn.maxgeom <= 0:
                    if not self._target_ghost_warned_no_scene:
                        print("[GhostOverlay] user_scn.maxgeom=0, cannot draw ghost.")
                        self._target_ghost_warned_no_scene = True
                    return
                scn.ngeom = 0
                # Draw point-track overlay when provided.
                if self._target_track_target_points or self._target_track_current_points:
                    # Use large, bright markers for easy visibility in MuJoCo viewer.
                    target_radius = np.array([0.023, 0.023, 0.023], dtype=np.float64)
                    current_radius = np.array([0.038, 0.038, 0.038], dtype=np.float64)
                    target_head_radius = np.array([0.031, 0.031, 0.031], dtype=np.float64)
                    current_head_radius = np.array([0.050, 0.050, 0.050], dtype=np.float64)
                    mat = np.eye(3, dtype=np.float64).flatten()
                    live_current_points = self._get_live_track_current_points()

                    for label, p in self._target_track_target_points.items():
                        if scn.ngeom >= scn.maxgeom:
                            break
                        p_draw = p.copy()
                        if label == "head":
                            p_draw = p_draw + self._get_head_link_direction_world() * self._track_head_render_offset
                        geom = scn.geoms[scn.ngeom]
                        mujoco.mjv_initGeom(
                            geom,
                            int(mujoco.mjtGeom.mjGEOM_SPHERE),
                            target_head_radius if label == "head" else target_radius,
                            p_draw,
                            mat,
                            np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32),
                        )
                        geom.category = int(mujoco.mjtCatBit.mjCAT_DECOR)
                        geom.emission = 0.8
                        scn.ngeom += 1

                    for label, p in live_current_points.items():
                        if scn.ngeom >= scn.maxgeom:
                            break
                        p_draw = p.copy()
                        if label == "head":
                            p_draw = p_draw + self._get_head_link_direction_world() * self._track_head_render_offset
                        geom = scn.geoms[scn.ngeom]
                        mujoco.mjv_initGeom(
                            geom,
                            int(mujoco.mjtGeom.mjGEOM_SPHERE),
                            current_head_radius if label == "head" else current_radius,
                            p_draw,
                            mat,
                            np.array([0.0, 1.0, 1.0, 1.0], dtype=np.float32),
                        )
                        geom.category = int(mujoco.mjtCatBit.mjCAT_DECOR)
                        geom.emission = 1.0
                        scn.ngeom += 1

                    if (not self._target_ghost_drawn_once) and scn.ngeom > 0:
                        print(
                            f"[GhostOverlay] drew {scn.ngeom} tracking points "
                            f"(target + live current from sim joints)"
                        )
                        self._target_ghost_drawn_once = True
                    return

                if self._target_ghost_qpos is None:
                    return

                self._target_ghost_data.qpos[:] = self._target_ghost_qpos
                self._target_ghost_data.qvel[:] = 0.0
                mujoco.mj_forward(self.mj_model, self._target_ghost_data)

                for gid in self._target_ghost_geom_ids:
                    if scn.ngeom >= scn.maxgeom:
                        break
                    geom = scn.geoms[scn.ngeom]
                    geom_type = int(self.mj_model.geom_type[gid])
                    size = np.asarray(self.mj_model.geom_size[gid], dtype=np.float64)
                    pos = np.asarray(self._target_ghost_data.geom_xpos[gid], dtype=np.float64).copy()
                    pos[2] += 0.002  # Avoid z-fighting when close to the real robot.
                    mat = np.asarray(self._target_ghost_data.geom_xmat[gid], dtype=np.float64)
                    base_rgba = np.asarray(self.mj_model.geom_rgba[gid], dtype=np.float32)
                    rgb = 0.35 * base_rgba[:3] + 0.65 * np.array([1.0, 0.15, 0.15], dtype=np.float32)
                    rgba = np.array([rgb[0], rgb[1], rgb[2], self.target_ghost_alpha], dtype=np.float32)
                    mujoco.mjv_initGeom(
                        geom,
                        geom_type,
                        size,
                        pos,
                        mat,
                        rgba,
                    )
                    geom.dataid = int(self.mj_model.geom_dataid[gid])
                    geom.objtype = int(mujoco.mjtObj.mjOBJ_GEOM)
                    geom.objid = int(gid)
                    geom.category = int(mujoco.mjtCatBit.mjCAT_DECOR)
                    geom.emission = 0.35
                    scn.ngeom += 1

                if (not self._target_ghost_drawn_once) and scn.ngeom > 0:
                    print(f"[GhostOverlay] drew {scn.ngeom} ghost geoms (alpha={self.target_ghost_alpha:.2f})")
                    self._target_ghost_drawn_once = True
        except Exception:
            return

    def _get_live_track_current_points(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for label, body_id in self._track_anchor_ids.items():
            p = np.asarray(self.mj_data.xpos[body_id], dtype=np.float64).copy()
            if label == "head":
                body_name = mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, body_id)
                # If no explicit head body exists, lift torso point to approximate head position.
                if body_name != "head_link":
                    quat_wxyz = np.asarray(self.mj_data.xquat[body_id], dtype=np.float64)
                    quat_xyzw = np.array(
                        [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]],
                        dtype=np.float64,
                    )
                    p = p + Rotation.from_quat(quat_xyzw).apply(self._track_head_offset_local)
            out[label] = p
        return out

    def _get_head_link_direction_world(self) -> np.ndarray:
        # Direction from torso toward head in world frame.
        # Falls back to torso local +Z if head_link is unavailable.
        if self._track_torso_body_id >= 0 and self._track_head_body_id >= 0:
            torso = np.asarray(self.mj_data.xpos[self._track_torso_body_id], dtype=np.float64)
            head = np.asarray(self.mj_data.xpos[self._track_head_body_id], dtype=np.float64)
            v = head - torso
            n = np.linalg.norm(v)
            if n > 1e-6:
                return v / n

        if self._track_torso_body_id >= 0:
            quat_wxyz = np.asarray(self.mj_data.xquat[self._track_torso_body_id], dtype=np.float64)
            quat_xyzw = np.array([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]], dtype=np.float64)
            v = Rotation.from_quat(quat_xyzw).apply(np.array([0.0, 0.0, 1.0], dtype=np.float64))
            n = np.linalg.norm(v)
            if n > 1e-6:
                return v / n

        return np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def update_viewer_camera(self):
        if self.viewer is not None:
            if self.viewer.cam.type == mujoco.mjtCamera.mjCAMERA_TRACKING:
                self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            else:
                self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING

    def update_reward(self):
        with self.reward_lock:
            self.last_reward = 0

    def get_reward(self):
        with self.reward_lock:
            return self.last_reward

    def set_unitree_bridge(self, unitree_bridge):
        self.unitree_bridge = unitree_bridge

    def get_privileged_obs(self):
        return {}

    def update_render_caches(self):
        render_caches = {}
        for camera_name, camera_config in self.camera_configs.items():
            renderer = self.renderers[camera_name]
            if "params" in camera_config:
                renderer.update_scene(self.mj_data, camera=camera_config["params"])
            else:
                renderer.update_scene(self.mj_data, camera=camera_name)
            render_caches[camera_name + "_image"] = renderer.render()

        if self.image_publish_process is not None:
            self.image_publish_process.update_shared_memory(render_caches)

        return render_caches

    def handle_keyboard_button(self, key):
        if self.elastic_band:
            self.elastic_band.handle_keyboard_button(key)

        if key == "backspace":
            self.reset()
        if key == "v":
            self.update_viewer_camera()
        if key in ["up", "down", "left", "right"]:
            self.apply_perturbation(key)

    def check_fall(self):
        self.fall = False
        if self.mj_data.qpos[2] < 0.2:
            self.fall = True
            print(f"Warning: Robot has fallen, height: {self.mj_data.qpos[2]:.3f} m")

        if self.fall:
            self.reset()

    def check_self_collision(self):
        robot_bodies = get_subtree_body_names(self.mj_model, self.mj_model.body(self.root_body).id)
        self_collision, contact_bodies = check_contact(
            self.mj_model, self.mj_data, robot_bodies, robot_bodies, return_all_contact_bodies=True
        )
        if self_collision:
            print(f"Warning: Self-collision detected: {contact_bodies}")
        return self_collision

    def reset(self):
        mujoco.mj_resetData(self.mj_model, self.mj_data)


class BaseSimulator:
    """Base simulator class that handles initialization and running of simulations"""

    def __init__(
        self, config: Dict[str, any], env_name: str = "default", redis_client=None, **kwargs
    ):
        self.config = config
        self.env_name = env_name
        self.redis_client = redis_client
        if self.redis_client is not None:
            self.redis_client.set("push_left_hand", "false")
            self.redis_client.set("push_right_hand", "false")
            self.redis_client.set("push_torso", "false")

        # Create rate objects
        self.sim_dt = self.config["SIMULATE_DT"]
        self.reward_dt = self.config.get("REWARD_DT", 0.02)
        self.image_dt = self.config.get("IMAGE_DT", 0.033333)
        self.viewer_dt = self.config.get("VIEWER_DT", 0.02)
        self._running = True

        self.robot = Robot(self.config)

        # Create the environment
        if env_name == "default":
            self.sim_env = DefaultEnv(config, env_name, **kwargs)
        else:
            raise ValueError(
                f"Invalid environment name: {env_name}. "
                f"Only 'default' is supported in this minimal build."
            )

        try:
            if self.config.get("INTERFACE", None):
                ChannelFactoryInitialize(self.config["DOMAIN_ID"], self.config["INTERFACE"])
            else:
                ChannelFactoryInitialize(self.config["DOMAIN_ID"])
        except Exception as e:
            print(f"Note: Channel factory initialization attempt: {e}")

        self.init_unitree_bridge()
        self.sim_env.set_unitree_bridge(self.unitree_bridge)

        self.init_subscriber()
        self.init_publisher()

        self.sim_thread = None

    def start_as_thread(self):
        self.sim_thread = Thread(target=self.start)
        self.sim_thread.start()

    def start_image_publish_subprocess(self, start_method: str = "spawn", camera_port: int = 5555):
        self.sim_env.start_image_publish_subprocess(start_method, camera_port)

    def init_subscriber(self):
        pass

    def init_publisher(self):
        pass

    def init_unitree_bridge(self):
        self.unitree_bridge = UnitreeSdk2Bridge(self.config)
        if self.config["USE_JOYSTICK"]:
            self.unitree_bridge.SetupJoystick(
                device_id=self.config["JOYSTICK_DEVICE"], js_type=self.config["JOYSTICK_TYPE"]
            )

    def start(self):
        """Main simulation loop"""
        sim_cnt = 0
        ts = time.time()

        try:
            while self._running and (
                (self.sim_env.viewer and self.sim_env.viewer.is_running())
                or (self.sim_env.viewer is None)
            ):
                step_start = time.monotonic()

                self.sim_env.sim_step()
                now = time.time()
                if now - ts > 1 / 10.0 and self.redis_client is not None:
                    head_pose = self.sim_env.get_head_pose()
                    self.redis_client.set("head_pos", pickle.dumps(head_pose[:3]))
                    self.redis_client.set("head_quat", pickle.dumps(head_pose[3:]))
                    ts = now

                if sim_cnt % int(self.viewer_dt / self.sim_dt) == 0:
                    self.sim_env.update_viewer()

                if sim_cnt % int(self.reward_dt / self.sim_dt) == 0:
                    self.sim_env.update_reward()

                if sim_cnt % int(self.image_dt / self.sim_dt) == 0:
                    self.sim_env.update_render_caches()

                # Simple rate limiter (replaces ROS rate)
                elapsed = time.monotonic() - step_start
                sleep_time = self.sim_dt - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

                sim_cnt += 1
        except KeyboardInterrupt:
            print("Simulator interrupted by user.")
        finally:
            self.close()

    def __del__(self):
        self.close()

    def reset(self):
        self.sim_env.reset()

    def close(self):
        self._running = False
        try:
            if self.sim_env.image_publish_process is not None:
                self.sim_env.image_publish_process.stop()
            if self.sim_env.viewer is not None:
                self.sim_env.viewer.close()
        except Exception as e:
            print(f"Warning during close: {e}")

    def get_privileged_obs(self):
        return self.sim_env.get_privileged_obs()

    def handle_keyboard_button(self, key):
        self.sim_env.handle_keyboard_button(key)
