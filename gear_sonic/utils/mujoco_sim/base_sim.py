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
import zmq
import msgpack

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

    def _load_mj_model_with_target_ref_robot(self, xml_path: str) -> mujoco.MjModel:
        if not bool(self.config.get("TARGET_GHOST_ZMQ_ENABLE", False)):
            return mujoco.MjModel.from_xml_path(xml_path)

        prefix = "target_ghost_"
        base_xml_path = pathlib.Path(xml_path).resolve()
        ghost_xml_path = (
            pathlib.Path(GEAR_SONIC_ROOT) / "gear_sonic_deploy" / "g1" / "g1_29dof_old.xml"
        ).resolve()
        ghost_alpha = float(self.config.get("TARGET_GHOST_ALPHA", 0.35))

        with tempfile.NamedTemporaryFile(
            mode="w+", delete=False, suffix=".xml", dir=str(base_xml_path.parent)
        ) as expanded_file:
            expanded_xml_path = expanded_file.name

        base_model = mujoco.MjModel.from_xml_path(str(base_xml_path))
        mujoco.mj_saveLastXML(expanded_xml_path, base_model)
        merged_xml_path = ""

        try:
            main_tree = ET.parse(expanded_xml_path)
            main_root = main_tree.getroot()
            ghost_tree = ET.parse(str(ghost_xml_path))
            ghost_root = ghost_tree.getroot()

            def prefix_name_attrs(elem: ET.Element):
                if "name" in elem.attrib:
                    elem.attrib["name"] = prefix + elem.attrib["name"]
                for child in elem:
                    prefix_name_attrs(child)

            def prefix_ref_attrs(elem: ET.Element):
                for attr in ["mesh", "material", "class", "childclass"]:
                    if attr in elem.attrib:
                        elem.attrib[attr] = prefix + elem.attrib[attr]
                for child in elem:
                    prefix_ref_attrs(child)

            def tint_ghost_geoms(elem: ET.Element):
                if elem.tag == "geom":
                    elem.attrib["contype"] = "0"
                    elem.attrib["conaffinity"] = "0"
                    elem.attrib["density"] = "0"
                    elem.attrib["group"] = "1"
                    elem.attrib["rgba"] = f"0.95 0.15 0.15 {ghost_alpha:.3f}"
                for child in elem:
                    tint_ghost_geoms(child)

            main_asset = main_root.find("asset")
            if main_asset is None:
                main_asset = ET.SubElement(main_root, "asset")
            ghost_asset = ghost_root.find("asset")
            if ghost_asset is not None:
                for asset_child in list(ghost_asset):
                    prefix_name_attrs(asset_child)
                    prefix_ref_attrs(asset_child)
                    if asset_child.tag == "mesh" and "file" in asset_child.attrib:
                        asset_child.attrib["file"] = str(
                            (ghost_xml_path.parent / "meshes" / asset_child.attrib["file"]).resolve()
                        )
                    main_asset.append(asset_child)

            main_default = main_root.find("default")
            if main_default is None:
                main_default = ET.SubElement(main_root, "default")
            ghost_default = ghost_root.find("default")
            if ghost_default is not None:
                for default_child in list(ghost_default):
                    prefix_name_attrs(default_child)
                    prefix_ref_attrs(default_child)
                    main_default.append(default_child)

            main_worldbody = main_root.find("worldbody")
            ghost_worldbody = ghost_root.find("worldbody")
            if main_worldbody is None or ghost_worldbody is None:
                raise ValueError("Failed to locate worldbody while merging target ref robot.")
            ghost_body = ghost_worldbody.find("body")
            if ghost_body is None:
                raise ValueError("Failed to locate ghost root body while merging target ref robot.")
            prefix_name_attrs(ghost_body)
            prefix_ref_attrs(ghost_body)
            tint_ghost_geoms(ghost_body)
            main_worldbody.append(ghost_body)

            with tempfile.NamedTemporaryFile(
                mode="w+", delete=False, suffix=".xml", dir=str(base_xml_path.parent)
            ) as merged_file:
                merged_file.write(ET.tostring(main_root, encoding="unicode"))
                merged_xml_path = merged_file.name

            print(f"[GhostOverlay] merged target ref robot into scene from {ghost_xml_path.name}")
            return mujoco.MjModel.from_xml_path(merged_xml_path)
        finally:
            if os.path.exists(expanded_xml_path):
                os.remove(expanded_xml_path)
            if merged_xml_path and os.path.exists(merged_xml_path):
                os.remove(merged_xml_path)

    def init_scene(self):
        """Initialize the default robot scene"""
        xml_path = str(pathlib.Path(GEAR_SONIC_ROOT) / self.config["ROBOT_SCENE"])
        self._target_ref_prefix = "target_ghost_"
        self._primary_robot_nq = self.qpos_offset + self.num_body_dof + 2 * self.num_hand_dof if hasattr(self, "qpos_offset") else 50
        self._target_ref_root_qpos_adr = None
        self._target_ref_root_qvel_adr = None
        self._target_ref_body_qpos_adrs = np.array([], dtype=np.int32)
        self._target_ref_body_qvel_adrs = np.array([], dtype=np.int32)
        self._target_ref_robot_active = bool(self.config.get("TARGET_GHOST_ZMQ_ENABLE", False))
        self.mj_model = self._load_mj_model_with_target_ref_robot(xml_path)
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
        self._primary_robot_nq = self.qpos_offset + self.num_body_dof + 2 * self.num_hand_dof

        if self._target_ref_robot_active:
            root_joint_name = f"{self._target_ref_prefix}floating_base_joint"
            root_joint_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, root_joint_name)
            if root_joint_id >= 0:
                self._target_ref_root_qpos_adr = int(self.mj_model.jnt_qposadr[root_joint_id])
                self._target_ref_root_qvel_adr = int(self.mj_model.jnt_dofadr[root_joint_id])
            ghost_joint_addrs = []
            ghost_dof_addrs = []
            for j in range(self.mj_model.njnt):
                name = self.mj_model.joint(j).name
                if not name.startswith(self._target_ref_prefix):
                    continue
                if name == root_joint_name:
                    continue
                ghost_joint_addrs.append(int(self.mj_model.jnt_qposadr[j]))
                ghost_dof_addrs.append(int(self.mj_model.jnt_dofadr[j]))
            if ghost_joint_addrs:
                order = np.argsort(np.asarray(ghost_joint_addrs))
                self._target_ref_body_qpos_adrs = np.asarray(ghost_joint_addrs, dtype=np.int32)[order]
                self._target_ref_body_qvel_adrs = np.asarray(ghost_dof_addrs, dtype=np.int32)[order]

        # Enable the elastic band
        self.elastic_band = None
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
                    key_callback=self._mujoco_key_callback,
                    show_left_ui=False,
                    show_right_ui=False,
                )
            else:
                mujoco.mj_forward(self.mj_model, self.mj_data)
                self.viewer = None
        else:
            if self.onscreen:
                self.viewer = mujoco.viewer.launch_passive(
                    self.mj_model,
                    self.mj_data,
                    key_callback=self._mujoco_key_callback,
                    show_left_ui=False,
                    show_right_ui=False,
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
        self._target_track_mode = "none"
        self._target_track_target_points: dict[str, np.ndarray] = {}
        self._target_track_current_points: dict[str, np.ndarray] = {}
        self._target_track_target_qpos: np.ndarray | None = None
        self._target_track_target_point_overrides: dict[str, np.ndarray] = {}
        self._goal_markers: list[dict[str, np.ndarray | float | str]] = []
        self._target_track_last_err_log_t = 0.0
        self._target_ref_root_err_last_log_t = 0.0
        self._target_track_drawn_once = False
        self._target_ghost_data = mujoco.MjData(self.mj_model)
        self._target_ghost_loaded_once = False
        self._target_ref_root_align_rot = Rotation.identity()
        self._target_ref_root_align_pos = np.zeros(3, dtype=np.float64)
        self._target_ref_root_reanchor_requested = False
        self._target_ghost_zmq_enabled = bool(self.config.get("TARGET_GHOST_ZMQ_ENABLE", False))
        self._target_ghost_zmq_socket = None
        self._target_ghost_zmq_topic = str(self.config.get("TARGET_GHOST_ZMQ_TOPIC", "g1_debug"))
        self._target_ghost_zmq_last_recv_t = 0.0
        self._target_ghost_zmq_logged_once = False
        live_root_pose_file = self.config.get("LIVE_ROOT_POSE_FILE", "")
        self.live_root_pose_file = Path(live_root_pose_file) if live_root_pose_file else None
        self._live_root_pose_last_write_t = 0.0
        self._live_root_pose_write_dt = 1.0 / 20.0
        editable_goal_file = self.config.get("EDITABLE_GOAL_FILE", "")
        self.editable_goal_file = Path(editable_goal_file) if editable_goal_file else None
        self._editable_goal_last_write_t = 0.0
        self._editable_goal_write_dt = 1.0 / 20.0
        self._editable_goal_initialized = False
        self._editable_goal_pos = np.zeros(3, dtype=np.float64)
        self._editable_goal_yaw = 0.0
        self._editable_goal_step_xy = 1.00
        self._editable_goal_step_yaw = np.deg2rad(5.0)
        self._editable_goal_help_printed = False
        if self._target_ghost_zmq_enabled:
            try:
                ctx = zmq.Context.instance()
                sock = ctx.socket(zmq.SUB)
                sock.setsockopt(zmq.RCVHWM, 3)
                sock.setsockopt(zmq.LINGER, 0)
                sock.setsockopt_string(zmq.SUBSCRIBE, self._target_ghost_zmq_topic)
                host = str(self.config.get("TARGET_GHOST_ZMQ_HOST", "127.0.0.1"))
                port = int(self.config.get("TARGET_GHOST_ZMQ_PORT", 5557))
                sock.connect(f"tcp://{host}:{port}")
                self._target_ghost_zmq_socket = sock
                print(
                    f"[GhostOverlay] direct ZMQ target enabled <- tcp://{host}:{port} "
                    f"topic='{self._target_ghost_zmq_topic}'"
                )
            except Exception as e:
                self._target_ghost_zmq_enabled = False
                self._target_ghost_zmq_socket = None
                print(f"[GhostOverlay] failed to init direct ZMQ target subscription: {e}")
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
            if name.startswith(self._target_ref_prefix):
                continue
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
        self._apply_target_ref_robot_pose()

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
            self._initialize_editable_goal_from_live_root()
            if self._target_ref_root_reanchor_requested:
                self._target_ref_root_reanchor_requested = False
                self._reanchor_target_ref_root_to_live_robot()
            self._write_live_root_pose_json()
            self._write_editable_goal_pose_json()
            self._poll_target_ghost_zmq()
            self._log_target_ref_root_error()
            self._update_target_ghost_overlay()
            self.viewer.sync()

    def _apply_target_ref_robot_pose(self):
        if (
            not self._target_ref_robot_active
            or self._target_ghost_qpos is None
            or self._target_ref_root_qpos_adr is None
        ):
            return
        aligned_qpos = self._get_aligned_target_ref_qpos(self._target_ghost_qpos)
        self.mj_data.qpos[
            self._target_ref_root_qpos_adr : self._target_ref_root_qpos_adr + 7
        ] = aligned_qpos[:7]
        if self._target_ref_root_qvel_adr is not None:
            self.mj_data.qvel[
                self._target_ref_root_qvel_adr : self._target_ref_root_qvel_adr + 6
            ] = 0.0
        n_body = min(self._target_ref_body_qpos_adrs.size, aligned_qpos.size - 7)
        if n_body > 0:
            self.mj_data.qpos[self._target_ref_body_qpos_adrs[:n_body]] = aligned_qpos[
                7 : 7 + n_body
            ]
            self.mj_data.qvel[self._target_ref_body_qvel_adrs[:n_body]] = 0.0
        mujoco.mj_forward(self.mj_model, self.mj_data)

    def _quat_wxyz_to_rotation(self, quat_wxyz: np.ndarray) -> Rotation:
        quat_xyzw = np.array(
            [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]], dtype=np.float64
        )
        return Rotation.from_quat(quat_xyzw)

    def _rotation_to_quat_wxyz(self, rot: Rotation) -> np.ndarray:
        quat_xyzw = rot.as_quat()
        return np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]], dtype=np.float64)

    def _quat_wxyz_to_yaw(self, quat_wxyz: np.ndarray) -> float:
        quat = np.asarray(quat_wxyz, dtype=np.float64)
        w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        return float(np.arctan2(siny_cosp, cosy_cosp))

    def _wrap_to_pi(self, angle: float) -> float:
        return float((angle + np.pi) % (2.0 * np.pi) - np.pi)

    def _initialize_editable_goal_from_live_root(self):
        """首次进入 viewer 时，把可编辑 goal 初始化到 live root。"""

        if self._editable_goal_initialized or self.mj_data.qpos.size < 7:
            return

        self._editable_goal_pos = np.asarray(self.mj_data.qpos[:3], dtype=np.float64).copy()
        self._editable_goal_yaw = self._quat_wxyz_to_yaw(np.asarray(self.mj_data.qpos[3:7], dtype=np.float64))
        self._editable_goal_initialized = True

        if not self._editable_goal_help_printed:
            print(
                "[EditableGoal] viewer 键位: "
                "M=重置到当前机器人, I/K=world x +/- , J/L=world y +/- , U/O=yaw +/-"
            )
            self._editable_goal_help_printed = True

    def _reset_editable_goal_to_live_root(self):
        """把可编辑 goal 重新贴到当前 live robot root pose。"""

        if self.mj_data.qpos.size < 7:
            return
        self._editable_goal_pos = np.asarray(self.mj_data.qpos[:3], dtype=np.float64).copy()
        self._editable_goal_yaw = self._quat_wxyz_to_yaw(np.asarray(self.mj_data.qpos[3:7], dtype=np.float64))
        self._editable_goal_initialized = True
        print(
            "[EditableGoal] reset -> "
            f"pos=({self._editable_goal_pos[0]:.3f}, {self._editable_goal_pos[1]:.3f}, {self._editable_goal_pos[2]:.3f}) "
            f"yaw={np.degrees(self._editable_goal_yaw):.1f}deg"
        )

    def _adjust_editable_goal(self, dx: float = 0.0, dy: float = 0.0, dyaw: float = 0.0):
        """用键盘微调可编辑 goal 的 world xy 与 yaw。"""

        self._initialize_editable_goal_from_live_root()
        if not self._editable_goal_initialized:
            return

        self._editable_goal_pos[0] += float(dx)
        self._editable_goal_pos[1] += float(dy)
        self._editable_goal_yaw = self._wrap_to_pi(self._editable_goal_yaw + float(dyaw))

        print(
            "[EditableGoal] set -> "
            f"pos=({self._editable_goal_pos[0]:.3f}, {self._editable_goal_pos[1]:.3f}, {self._editable_goal_pos[2]:.3f}) "
            f"yaw={np.degrees(self._editable_goal_yaw):.1f}deg"
        )

    def _write_editable_goal_pose_json(self):
        """把终端 A 当前可编辑 goal pose 导出给终端 C。"""

        if self.editable_goal_file is None or not self._editable_goal_initialized:
            return

        now = time.time()
        if now - self._editable_goal_last_write_t < self._editable_goal_write_dt:
            return

        payload = {
            "timestamp": now,
            "frame": "world",
            "active": True,
            "goal_pos": [
                float(self._editable_goal_pos[0]),
                float(self._editable_goal_pos[1]),
                float(self._editable_goal_pos[2]),
            ],
            "goal_yaw": float(self._editable_goal_yaw),
        }

        try:
            self.editable_goal_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.editable_goal_file.with_suffix(self.editable_goal_file.suffix + ".tmp")
            with tmp_path.open("w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            tmp_path.replace(self.editable_goal_file)
            self._editable_goal_last_write_t = now
        except Exception:
            return

    def _get_aligned_target_ref_qpos(self, qpos: np.ndarray) -> np.ndarray:
        """对 incoming ref motion 应用当前累计的 root 位置重锚定偏移。

        注意这里是“只平移、不旋转”：
        - root position 会整体加上一个世界系偏移
        - root quaternion 保持 planner / ref motion 原值不变
        """

        aligned = np.asarray(qpos, dtype=np.float64).copy()
        if aligned.size < 7:
            return aligned

        root_pos = aligned[:3].copy()
        root_pos = root_pos + self._target_ref_root_align_pos
        aligned[:3] = root_pos
        return aligned

    def _reanchor_target_ref_root_to_live_robot(self):
        """一次性把 ref motion 当前 root 位置重锚定到 live robot 当前 root 位置。

        这不是“持续绑定”。
        它做的是更新一个固定的 world-frame 平移偏移，使得当前 ref 帧的位置
        对齐到当前 live；后续 ref motion 继续按照这个新位置基准播放，但朝向
        仍然保持原来的 ref motion / planner 输出。
        """

        if not self._target_ref_robot_active or self._target_ghost_qpos is None:
            print("[GhostOverlay] Enter: 当前没有 ref motion，无法重锚定")
            return
        if self.mj_data.qpos.size < 7 or self._target_ghost_qpos.size < 7:
            print("[GhostOverlay] Enter: qpos 尺寸异常，无法重锚定")
            return

        current_ref_qpos = self._get_aligned_target_ref_qpos(self._target_ghost_qpos)
        live_root_pos = np.asarray(self.mj_data.qpos[:3], dtype=np.float64).copy()
        ref_root_pos = current_ref_qpos[:3].copy()
        delta_pos = live_root_pos - ref_root_pos
        self._target_ref_root_align_pos = self._target_ref_root_align_pos + delta_pos
        self._apply_target_ref_robot_pose()

        print(
            "[GhostOverlay] Enter: 已将 ref motion 当前 root position 平移到 live robot；"
            "root quaternion 保持不变"
        )

    def _mujoco_key_callback(self, key):
        """统一处理 MuJoCo viewer 键盘事件。"""

        try:
            import glfw
        except ImportError:
            glfw = None

        if self.elastic_band is not None:
            self.elastic_band.MujuocoKeyCallback(key)

        if glfw is None:
            return

        if key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
            self._target_ref_root_reanchor_requested = True
        elif key == glfw.KEY_M:
            self._reset_editable_goal_to_live_root()
        elif key == glfw.KEY_I:
            self._adjust_editable_goal(dx=self._editable_goal_step_xy)
        elif key == glfw.KEY_K:
            self._adjust_editable_goal(dx=-self._editable_goal_step_xy)
        elif key == glfw.KEY_L:
            self._adjust_editable_goal(dy=self._editable_goal_step_xy)
        elif key == glfw.KEY_J:
            self._adjust_editable_goal(dy=-self._editable_goal_step_xy)
        elif key == glfw.KEY_U:
            self._adjust_editable_goal(dyaw=self._editable_goal_step_yaw)
        elif key == glfw.KEY_O:
            self._adjust_editable_goal(dyaw=-self._editable_goal_step_yaw)

    def _poll_target_ghost_zmq(self):
        if not self._target_ghost_zmq_enabled or self._target_ghost_zmq_socket is None:
            return
        while True:
            try:
                msg = self._target_ghost_zmq_socket.recv(flags=zmq.NOBLOCK)
                # print(f"[GhostOverlay] recv raw message: {len(msg)} bytes")
            except zmq.Again:
                # print("[GhostOverlay] recv: no pending ZMQ message")
                break
            except Exception as e:
                print(f"[GhostOverlay] recv failed: {e}")
                return

            topic_bytes = self._target_ghost_zmq_topic.encode()
            if not msg.startswith(topic_bytes):
                preview = msg[: min(len(msg), 64)]
                # print(
                #     "[GhostOverlay] recv message with unexpected topic prefix: "
                #     f"expected={topic_bytes!r} got_prefix={preview!r}"
                # )
                continue
            payload = msg[len(topic_bytes) :]
            try:
                raw = msgpack.unpackb(payload, raw=False)
                if isinstance(raw, dict):
                    print(f"[GhostOverlay] unpack ok, keys={sorted(raw.keys())}")
                else:
                    print(f"[GhostOverlay] unpack ok, payload type={type(raw).__name__}")
            except Exception as e:
                print(f"[GhostOverlay] unpack failed: {e}")
                continue

            bt = raw.get("base_trans_target", None)
            bq = raw.get("base_quat_target", None)
            jq = raw.get("body_q_target", None)
            print(
                "[GhostOverlay] target fields lens: "
                f"bt={len(bt) if isinstance(bt, (list, tuple)) else 'NA'} "
                f"bq={len(bq) if isinstance(bq, (list, tuple)) else 'NA'} "
                f"jq={len(jq) if isinstance(jq, (list, tuple)) else 'NA'}"
            )
            if not (isinstance(bt, (list, tuple)) and len(bt) >= 3):
                continue
            if not (isinstance(bq, (list, tuple)) and len(bq) >= 4):
                continue
            if not (isinstance(jq, (list, tuple)) and len(jq) >= 29):
                continue

            qpos = np.asarray(list(bt[:3]) + list(bq[:4]) + list(jq[:29]), dtype=np.float64)
            if qpos.size < 36:
                print(
                    "[GhostOverlay] received direct ZMQ target qpos with insufficient size: "
                    f"{qpos.size} < 36"
                )
                continue
            self._target_ghost_qpos = qpos[:36].copy()
            self._target_track_mode = "none"
            self._target_track_target_points = {}
            self._target_track_current_points = {}
            self._target_track_target_qpos = None
            self._target_ghost_zmq_last_recv_t = time.time()
            self._apply_target_ref_robot_pose()
            if not self._target_ghost_zmq_logged_once:
                print(
                    "[GhostOverlay] received direct ZMQ target qpos "
                    f"root=({self._target_ghost_qpos[0]:.3f}, {self._target_ghost_qpos[1]:.3f}, {self._target_ghost_qpos[2]:.3f})"
                )
                self._target_ghost_zmq_logged_once = True

    def _write_live_root_pose_json(self):
        """把终端 A 当前 live robot 的 root pose 导出给外部工具使用。"""

        if self.live_root_pose_file is None or self.mj_data.qpos.size < 7:
            return

        now = time.time()
        if now - self._live_root_pose_last_write_t < self._live_root_pose_write_dt:
            return

        root_pos = np.asarray(self.mj_data.qpos[:3], dtype=np.float64)
        root_quat = np.asarray(self.mj_data.qpos[3:7], dtype=np.float64)
        payload = {
            "timestamp": now,
            "frame": "world",
            "root_pos": [float(root_pos[0]), float(root_pos[1]), float(root_pos[2])],
            "root_quat_wxyz": [
                float(root_quat[0]),
                float(root_quat[1]),
                float(root_quat[2]),
                float(root_quat[3]),
            ],
        }

        try:
            self.live_root_pose_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.live_root_pose_file.with_suffix(self.live_root_pose_file.suffix + ".tmp")
            with tmp_path.open("w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            tmp_path.replace(self.live_root_pose_file)
            self._live_root_pose_last_write_t = now
        except Exception:
            return

    def _log_target_ref_root_error(self):
        """在终端 A 打印 live robot 与 ref robot 的 root pose 误差。"""

        if (
            not self._target_ref_robot_active
            or self._target_ref_root_qpos_adr is None
            or self.mj_data.qpos.size < 7
        ):
            return

        now = time.time()
        if now - self._target_ref_root_err_last_log_t < 0.5:
            return

        ref_qpos_adr = int(self._target_ref_root_qpos_adr)
        if ref_qpos_adr + 7 > self.mj_data.qpos.size:
            return

        live_root_pos = np.asarray(self.mj_data.qpos[:3], dtype=np.float64)
        live_root_quat = np.asarray(self.mj_data.qpos[3:7], dtype=np.float64)
        ref_root_pos = np.asarray(self.mj_data.qpos[ref_qpos_adr : ref_qpos_adr + 3], dtype=np.float64)
        ref_root_quat = np.asarray(
            self.mj_data.qpos[ref_qpos_adr + 3 : ref_qpos_adr + 7], dtype=np.float64
        )

        dpos = ref_root_pos - live_root_pos
        dist_xy = float(np.linalg.norm(dpos[:2]))
        dist_xyz = float(np.linalg.norm(dpos))
        dyaw = self._wrap_to_pi(self._quat_wxyz_to_yaw(ref_root_quat) - self._quat_wxyz_to_yaw(live_root_quat))
        dyaw_deg = float(np.degrees(dyaw))

        print(
            "[RefRootErr] "
            f"live=({live_root_pos[0]:.3f}, {live_root_pos[1]:.3f}, {live_root_pos[2]:.3f}) "
            f"ref=({ref_root_pos[0]:.3f}, {ref_root_pos[1]:.3f}, {ref_root_pos[2]:.3f}) "
            f"dx={dpos[0]:+.3f} dy={dpos[1]:+.3f} dz={dpos[2]:+.3f} "
            f"dist_xy={dist_xy:.3f} dist_xyz={dist_xyz:.3f} yaw_err={dyaw_deg:+.1f}deg"
        )
        self._target_ref_root_err_last_log_t = now

    def _get_target_ref_root_error_state(self) -> dict[str, np.ndarray | float] | None:
        """返回 live/ref root error 的几何可视化信息。"""

        if (
            not self._target_ref_robot_active
            or self._target_ref_root_qpos_adr is None
            or self.mj_data.qpos.size < 7
        ):
            return None

        ref_qpos_adr = int(self._target_ref_root_qpos_adr)
        if ref_qpos_adr + 7 > self.mj_data.qpos.size:
            return None

        live_root_pos = np.asarray(self.mj_data.qpos[:3], dtype=np.float64).copy()
        live_root_quat = np.asarray(self.mj_data.qpos[3:7], dtype=np.float64).copy()
        ref_root_pos = np.asarray(self.mj_data.qpos[ref_qpos_adr : ref_qpos_adr + 3], dtype=np.float64).copy()
        ref_root_quat = np.asarray(
            self.mj_data.qpos[ref_qpos_adr + 3 : ref_qpos_adr + 7], dtype=np.float64
        ).copy()

        dpos = ref_root_pos - live_root_pos
        dist_xy = float(np.linalg.norm(dpos[:2]))
        dist_xyz = float(np.linalg.norm(dpos))
        dyaw = self._wrap_to_pi(
            self._quat_wxyz_to_yaw(ref_root_quat) - self._quat_wxyz_to_yaw(live_root_quat)
        )

        return {
            "live_root_pos": live_root_pos,
            "live_root_quat": live_root_quat,
            "ref_root_pos": ref_root_pos,
            "ref_root_quat": ref_root_quat,
            "dpos": dpos,
            "dist_xy": dist_xy,
            "dist_xyz": dist_xyz,
            "dyaw": float(dyaw),
        }

    def _parse_goal_markers(self, raw_markers) -> list[dict[str, np.ndarray | float | str]]:
        out: list[dict[str, np.ndarray | float | str]] = []
        if not isinstance(raw_markers, list):
            return out

        for idx, item in enumerate(raw_markers):
            if not isinstance(item, dict):
                continue

            position = item.get("position", None)
            if not (isinstance(position, (list, tuple)) and len(position) >= 3):
                continue

            rgba = item.get("rgba", [1.0, 0.0, 0.0, 1.0])
            if not (isinstance(rgba, (list, tuple)) and len(rgba) >= 4):
                rgba = [1.0, 0.0, 0.0, 1.0]

            heading = item.get("heading", None)
            width = item.get("width", item.get("radius", 0.014))
            length = item.get("length", 0.30)
            active = bool(item.get("active", False))
            radius = item.get("radius", 0.045)
            try:
                radius_val = float(radius)
            except Exception:
                radius_val = 0.045
            try:
                width_val = float(width)
            except Exception:
                width_val = 0.014
            try:
                length_val = float(length)
            except Exception:
                length_val = 0.30

            heading_val = None
            if isinstance(heading, (int, float)):
                heading_val = float(heading)

            out.append(
                {
                    "name": str(item.get("name", f"goal_{idx + 1}")),
                    "position": np.array(
                        [float(position[0]), float(position[1]), float(position[2])], dtype=np.float64
                    ),
                    "rgba": np.array(
                        [float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3])], dtype=np.float32
                    ),
                    "radius": max(0.005, radius_val),
                    "width": max(0.002, width_val),
                    "length": max(0.02, length_val),
                    "heading": heading_val,
                    "active": active,
                }
            )

        return out

    def _update_target_ghost_overlay(self):
        if self.viewer is None:
            return
        has_direct_zmq_payload = self._target_ghost_qpos is not None and self._target_ghost_zmq_enabled
        has_file_payload = self.target_ghost_qpos_file is not None and self.target_ghost_qpos_file.exists()
        has_editable_goal_payload = self._editable_goal_initialized
        if not has_file_payload and not has_direct_zmq_payload and not has_editable_goal_payload:
            return

        try:
            if has_file_payload:
                mtime = self.target_ghost_qpos_file.stat().st_mtime
                if mtime > self._target_ghost_mtime:
                    with self.target_ghost_qpos_file.open("r", encoding="utf-8") as f:
                        raw = json.load(f)

                    if isinstance(raw, dict):
                        self._goal_markers = self._parse_goal_markers(raw.get("goal_markers", []))
                    else:
                        self._goal_markers = []

                    # Track mode payload:
                    # {"target_mode":"live_current"|"qpos"|"none", "target_qpos":[...], "target_point_overrides":{...}}
                    if isinstance(raw, dict) and (
                        raw.get("target_mode") is not None
                        or isinstance(raw.get("target_qpos"), (list, tuple))
                        or isinstance(raw.get("target"), dict)
                    ):
                        def _to_points_dict(obj):
                            out = {}
                            if not isinstance(obj, dict):
                                return out
                            for k, v in obj.items():
                                if isinstance(v, (list, tuple)) and len(v) >= 3:
                                    out[k] = np.array([float(v[0]), float(v[1]), float(v[2])], dtype=np.float64)
                            return out

                        legacy_target_from_live_current = bool(raw.get("target_from_live_current", False))
                        self._target_track_mode = str(
                            raw.get("target_mode", "live_current" if legacy_target_from_live_current else "points")
                        )
                        self._target_track_target_points = _to_points_dict(raw.get("target", {}))
                        self._target_track_current_points = _to_points_dict(raw.get("current", {}))
                        self._target_track_target_point_overrides = _to_points_dict(
                            raw.get("target_point_overrides", {})
                        )
                        target_qpos = raw.get("target_qpos", None)
                        if isinstance(target_qpos, (list, tuple)) and len(target_qpos) >= self._primary_robot_nq:
                            self._target_track_target_qpos = np.asarray(
                                target_qpos[: self._primary_robot_nq], dtype=np.float64
                            )
                        else:
                            self._target_track_target_qpos = None
                        if not has_direct_zmq_payload:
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

                    if qpos is not None and qpos.size >= 36 and not has_direct_zmq_payload:
                        self._target_ghost_qpos = qpos[:36].copy()
                        self._apply_target_ref_robot_pose()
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
                    return
                scn.ngeom = 0
                drew_overlay = False

                # Draw goal markers when provided by an external JSON payload.
                if self._goal_markers:
                    mat = np.eye(3, dtype=np.float64).flatten()
                    for marker in self._goal_markers:
                        if scn.ngeom >= scn.maxgeom:
                            break
                        geom = scn.geoms[scn.ngeom]
                        heading = marker.get("heading", None)
                        if isinstance(heading, (int, float)):
                            start_pos = np.asarray(marker["position"], dtype=np.float64)
                            if bool(marker.get("active", False)):
                                mujoco.mjv_initGeom(
                                    geom,
                                    int(mujoco.mjtGeom.mjGEOM_SPHERE),
                                    np.array([0.060, 0.060, 0.060], dtype=np.float64),
                                    start_pos,
                                    mat,
                                    np.array([1.0, 1.0, 0.25, 0.50], dtype=np.float32),
                                )
                                geom.category = int(mujoco.mjtCatBit.mjCAT_DECOR)
                                geom.emission = 1.0
                                scn.ngeom += 1
                                drew_overlay = True
                                if scn.ngeom >= scn.maxgeom:
                                    break
                                geom = scn.geoms[scn.ngeom]
                            end_pos = start_pos.copy()
                            end_pos[0] += float(marker["length"]) * np.cos(float(heading))
                            end_pos[1] += float(marker["length"]) * np.sin(float(heading))
                            mujoco.mjv_initGeom(
                                geom,
                                int(mujoco.mjtGeom.mjGEOM_ARROW),
                                np.array([0.01, 0.01, 0.01], dtype=np.float64),
                                start_pos,
                                mat,
                                np.asarray(marker["rgba"], dtype=np.float32),
                            )
                            mujoco.mjv_connector(
                                geom,
                                int(mujoco.mjtGeom.mjGEOM_ARROW),
                                float(marker["width"]),
                                start_pos,
                                end_pos,
                            )
                        else:
                            radius = float(marker["radius"])
                            size = np.array([radius, radius, radius], dtype=np.float64)
                            mujoco.mjv_initGeom(
                                geom,
                                int(mujoco.mjtGeom.mjGEOM_SPHERE),
                                size,
                                np.asarray(marker["position"], dtype=np.float64),
                                mat,
                                np.asarray(marker["rgba"], dtype=np.float32),
                            )
                        geom.category = int(mujoco.mjtCatBit.mjCAT_DECOR)
                        geom.emission = 1.0
                        scn.ngeom += 1
                        drew_overlay = True

                if self._editable_goal_initialized:
                    mat = np.eye(3, dtype=np.float64).flatten()
                    goal_pos = self._editable_goal_pos.copy()
                    live_goal_anchor = np.asarray(self.mj_data.qpos[:3], dtype=np.float64).copy()
                    live_goal_anchor[2] = goal_pos[2]
                    heading_tip = goal_pos.copy()
                    heading_tip[0] += 0.20 * np.cos(self._editable_goal_yaw)
                    heading_tip[1] += 0.20 * np.sin(self._editable_goal_yaw)

                    # Cyan bead-chain from current live root to editable target root.
                    goal_vec = goal_pos - live_goal_anchor
                    goal_dist_xy = float(np.linalg.norm(goal_vec[:2]))
                    if goal_dist_xy > 1e-6:
                        n_goal_beads = int(min(220, max(2, np.ceil(goal_dist_xy / 0.05) + 1)))
                        for i in range(n_goal_beads):
                            if scn.ngeom >= scn.maxgeom:
                                break
                            a = float(i) / float(max(1, n_goal_beads - 1))
                            bead_pos = live_goal_anchor * (1.0 - a) + goal_pos * a
                            bead_pos[2] += 0.015
                            bead_radius = 0.014 if i not in (0, n_goal_beads - 1) else 0.018
                            geom = scn.geoms[scn.ngeom]
                            mujoco.mjv_initGeom(
                                geom,
                                int(mujoco.mjtGeom.mjGEOM_SPHERE),
                                np.array([bead_radius, bead_radius, bead_radius], dtype=np.float64),
                                bead_pos,
                                mat,
                                np.array([0.10, 0.95, 1.00, 0.92], dtype=np.float32),
                            )
                            geom.category = int(mujoco.mjtCatBit.mjCAT_DECOR)
                            geom.emission = 1.0
                            scn.ngeom += 1
                            drew_overlay = True

                    if scn.ngeom < scn.maxgeom:
                        geom = scn.geoms[scn.ngeom]
                        mujoco.mjv_initGeom(
                            geom,
                            int(mujoco.mjtGeom.mjGEOM_SPHERE),
                            np.array([0.060, 0.060, 0.060], dtype=np.float64),
                            goal_pos,
                            mat,
                            np.array([1.0, 0.85, 0.10, 0.95], dtype=np.float32),
                        )
                        geom.category = int(mujoco.mjtCatBit.mjCAT_DECOR)
                        geom.emission = 1.0
                        scn.ngeom += 1
                        drew_overlay = True

                    if scn.ngeom < scn.maxgeom:
                        geom = scn.geoms[scn.ngeom]
                        mujoco.mjv_initGeom(
                            geom,
                            int(mujoco.mjtGeom.mjGEOM_SPHERE),
                            np.array([0.028, 0.028, 0.028], dtype=np.float64),
                            heading_tip,
                            mat,
                            np.array([1.0, 0.45, 0.05, 0.98], dtype=np.float32),
                        )
                        geom.category = int(mujoco.mjtCatBit.mjCAT_DECOR)
                        geom.emission = 1.0
                        scn.ngeom += 1
                        drew_overlay = True

                root_err_state = self._get_target_ref_root_error_state()
                if root_err_state is not None:
                    live_root_pos = np.asarray(root_err_state["live_root_pos"], dtype=np.float64)
                    ref_root_pos = np.asarray(root_err_state["ref_root_pos"], dtype=np.float64)
                    live_root_quat = np.asarray(root_err_state["live_root_quat"], dtype=np.float64)
                    ref_root_quat = np.asarray(root_err_state["ref_root_quat"], dtype=np.float64)
                    dist_xy = float(root_err_state["dist_xy"])

                    mat = np.eye(3, dtype=np.float64).flatten()
                    live_vis = live_root_pos.copy()
                    ref_vis = ref_root_pos.copy()
                    live_vis[2] += 0.04
                    ref_vis[2] += 0.04

                    # Error color: green -> yellow -> red as dist_xy grows.
                    t = float(np.clip(dist_xy / 1.0, 0.0, 1.0))
                    err_rgba = np.array([1.0, 1.0 - 0.75 * t, 0.15, 0.95], dtype=np.float32)

                    # End-point markers for live/ref roots.
                    for pos, rgba, radius in (
                        (live_vis, np.array([0.15, 1.0, 0.15, 0.98], dtype=np.float32), 0.040),
                        (ref_vis, np.array([1.0, 0.20, 0.20, 0.98], dtype=np.float32), 0.040),
                    ):
                        if scn.ngeom >= scn.maxgeom:
                            break
                        geom = scn.geoms[scn.ngeom]
                        mujoco.mjv_initGeom(
                            geom,
                            int(mujoco.mjtGeom.mjGEOM_SPHERE),
                            np.array([radius, radius, radius], dtype=np.float64),
                            pos,
                            mat,
                            rgba,
                        )
                        geom.category = int(mujoco.mjtCatBit.mjCAT_DECOR)
                        geom.emission = 1.0
                        scn.ngeom += 1
                        drew_overlay = True

                    # Draw a bead-chain between live root and ref root so error magnitude is visible in scene.
                    n_beads = int(min(12, max(2, np.ceil(dist_xy / 0.08) + 1)))
                    for i in range(n_beads):
                        if scn.ngeom >= scn.maxgeom:
                            break
                        a = float(i) / float(max(1, n_beads - 1))
                        bead_pos = live_vis * (1.0 - a) + ref_vis * a
                        bead_radius = 0.018 if i not in (0, n_beads - 1) else 0.022
                        geom = scn.geoms[scn.ngeom]
                        mujoco.mjv_initGeom(
                            geom,
                            int(mujoco.mjtGeom.mjGEOM_SPHERE),
                            np.array([bead_radius, bead_radius, bead_radius], dtype=np.float64),
                            bead_pos,
                            mat,
                            err_rgba,
                        )
                        geom.category = int(mujoco.mjtCatBit.mjCAT_DECOR)
                        geom.emission = 1.0
                        scn.ngeom += 1
                        drew_overlay = True

                    # Heading indicator beads for live/ref yaw.
                    for base_pos, quat, rgba in (
                        (live_vis, live_root_quat, np.array([0.10, 0.90, 0.90, 0.98], dtype=np.float32)),
                        (ref_vis, ref_root_quat, np.array([1.0, 0.55, 0.10, 0.98], dtype=np.float32)),
                    ):
                        yaw = self._quat_wxyz_to_yaw(quat)
                        heading_tip = base_pos.copy()
                        heading_tip[0] += 0.18 * np.cos(yaw)
                        heading_tip[1] += 0.18 * np.sin(yaw)
                        if scn.ngeom >= scn.maxgeom:
                            break
                        geom = scn.geoms[scn.ngeom]
                        mujoco.mjv_initGeom(
                            geom,
                            int(mujoco.mjtGeom.mjGEOM_SPHERE),
                            np.array([0.022, 0.022, 0.022], dtype=np.float64),
                            heading_tip,
                            mat,
                            rgba,
                        )
                        geom.category = int(mujoco.mjtCatBit.mjCAT_DECOR)
                        geom.emission = 1.0
                        scn.ngeom += 1
                        drew_overlay = True

                # Draw point-track overlay when provided.
                if (
                    self._target_track_mode != "none"
                    or self._target_track_target_points
                    or self._target_track_target_qpos is not None
                ):
                    # Use large, bright markers for easy visibility in MuJoCo viewer.
                    target_radius = np.array([0.023, 0.023, 0.023], dtype=np.float64)
                    current_radius = np.array([0.038, 0.038, 0.038], dtype=np.float64)
                    target_head_radius = np.array([0.031, 0.031, 0.031], dtype=np.float64)
                    current_head_radius = np.array([0.050, 0.050, 0.050], dtype=np.float64)
                    mat = np.eye(3, dtype=np.float64).flatten()
                    live_current_points = self._get_track_points_from_data(self.mj_data)
                    if self._target_track_mode == "live_current":
                        target_points = {k: v.copy() for k, v in live_current_points.items()}
                    elif self._target_track_mode == "qpos" and self._target_track_target_qpos is not None:
                        target_points = self._get_track_points_from_qpos(
                            self._target_track_target_qpos,
                            self._target_track_target_point_overrides,
                        )
                    else:
                        target_points = self._target_track_target_points

                    if target_points:
                        errors = self._compute_track_point_errors(target_points, live_current_points)
                        now = time.time()
                        if now - self._target_track_last_err_log_t > 0.5:
                            # print(
                            #     "[TrackErr] "
                            #     f"mean={errors.get('mean', -1.0):.3f}m "
                            #     f"max={errors.get('max', -1.0):.3f}m "
                            #     f"head={errors.get('head', -1.0):.3f} "
                            #     f"lh={errors.get('left_hand', -1.0):.3f} "
                            #     f"rh={errors.get('right_hand', -1.0):.3f} "
                            #     f"lf={errors.get('left_foot', -1.0):.3f} "
                            #     f"rf={errors.get('right_foot', -1.0):.3f}"
                            # )
                            self._target_track_last_err_log_t = now

                    for label, p in target_points.items():
                        if scn.ngeom >= scn.maxgeom:
                            break
                        p_draw = p.copy()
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
                        drew_overlay = True

                    for label, p in live_current_points.items():
                        if scn.ngeom >= scn.maxgeom:
                            break
                        p_draw = p.copy()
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
                        drew_overlay = True

                if (not self._target_track_drawn_once) and drew_overlay:
                        print(
                            f"[GhostOverlay] drew {scn.ngeom} overlay geoms "
                            f"(goal markers / tracking points)"
                        )
                        self._target_track_drawn_once = True
                return
        except Exception:
            return

    def _get_track_points_from_data(self, mj_data) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for label, body_id in self._track_anchor_ids.items():
            p = np.asarray(mj_data.xpos[body_id], dtype=np.float64).copy()
            if label == "head":
                body_name = mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, body_id)
                # If no explicit head body exists, lift torso point to approximate head position.
                if body_name != "head_link":
                    quat_wxyz = np.asarray(mj_data.xquat[body_id], dtype=np.float64)
                    quat_xyzw = np.array(
                        [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]],
                        dtype=np.float64,
                    )
                    p = p + Rotation.from_quat(quat_xyzw).apply(self._track_head_offset_local)
            out[label] = p
        return out

    def _get_track_points_from_qpos(
        self,
        qpos: np.ndarray,
        overrides: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        full_qpos = self.mj_data.qpos.copy()
        n = min(qpos.size, self._primary_robot_nq)
        full_qpos[:n] = qpos[:n]
        self._target_ghost_data.qpos[:] = full_qpos
        self._target_ghost_data.qvel[:] = 0.0
        mujoco.mj_forward(self.mj_model, self._target_ghost_data)
        out = self._get_track_points_from_data(self._target_ghost_data)
        if overrides:
            for label, p in overrides.items():
                out[label] = np.asarray(p, dtype=np.float64).copy()
        return out

    def _compute_track_point_errors(
        self, target_points: dict[str, np.ndarray], current_points: dict[str, np.ndarray]
    ) -> dict[str, float]:
        errors: dict[str, float] = {}
        vals = []
        for label, tp in target_points.items():
            cp = current_points.get(label)
            if cp is None:
                continue
            d = float(np.linalg.norm(tp - cp))
            errors[label] = d
            vals.append(d)
        if vals:
            errors["mean"] = float(np.mean(vals))
            errors["max"] = float(np.max(vals))
        else:
            errors["mean"] = -1.0
            errors["max"] = -1.0
        return errors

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
            self.reset(to_target_position=True)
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

    def reset(self, to_target_position: bool = False):
        mujoco.mj_resetData(self.mj_model, self.mj_data)
        if to_target_position and self._target_ghost_qpos is not None:
            self.mj_data.qpos[:3] = self._target_ghost_qpos[:3]
            if self._target_ghost_qpos.size >= 7:
                self.mj_data.qpos[3:7] = self._target_ghost_qpos[3:7]
        self._apply_target_ref_robot_pose()
        mujoco.mj_forward(self.mj_model, self.mj_data)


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
