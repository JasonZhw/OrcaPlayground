"""执行层：推进仿真、下发夹爪指令、逐帧执行规划好的关节轨迹。

  SortingEnv   OrcaGym 仿真环境（控制步 10 帧、底座固定）
  Grippers     16 个夹爪执行器 ↔ 一个 0~1 的闭合量（含标定曲线）
  Executor     把"规划好的路径"变成逐帧指令，并在每段运动后校验实际位姿
"""

import asyncio
import json
import time

import numpy as np
from orca_gym.environment.euler.orca_gym_euler_env import OrcaGymEulerEnv
from scipy.spatial.transform import Rotation

from .planning import plan_motion, rebase_carried_for_planning, smooth_blend, time_samples

# 夹爪标定：归一化闭合量 → 每条手指两个执行器的目标值（自采集代码内联而来）
SCALAR_GRIPPER_VERSION = "medication_closure_v1"
CLOSURE_KNOTS = np.array([0.0, 0.4, 0.7, 1.0])
AD_KNOTS = np.array([[0.0, -1.0], [0.0, 0.97], [0.28, 0.9], [0.28, 1.45]])


def scalar_to_ad(closure):
    """Decode a normalized closure command; reject invalid values instead of clipping."""
    value = np.asarray(closure, dtype=float)
    if not np.isfinite(value).all() or np.any((value < 0) | (value > 1)):
        raise ValueError("Gripper closure must be finite and in [0, 1]")
    return np.stack([np.interp(value, CLOSURE_KNOTS, AD_KNOTS[:, i]) for i in range(2)], axis=-1)


class Grippers:
    def __init__(self, joint_names):
        self.indices = {}
        self.commands = {}
        self.size = len(joint_names)
        self.closure = {}
        for arm, side in [("left", "l"), ("right", "r")]:
            ids = []
            for part in ["inner", "outer"]:
                for joint in [1, 3, 4, 2]:
                    suffix = f"_gripper_{side}_{part}_joint{joint}"
                    matches = [i for i, n in enumerate(joint_names) if n.endswith(suffix)]
                    if len(matches) != 1:
                        raise ValueError(f"Expected one servo for {suffix}")
                    ids.append(matches[0])
            self.indices[arm] = np.array(ids)
            self.set(arm, 0)

    def set(self, arm, closure):
        """Latch one normalized command; linkage targets are an internal detail."""
        if arm not in self.indices or np.ndim(closure) != 0:
            raise ValueError("Expected a known arm and one closure value")
        a, drive = scalar_to_ad(closure)
        self.closure[arm] = float(closure)
        self.commands[arm] = np.array([0, 0, a, drive, 0, 0, -a, drive], dtype=float)

    def apply(self, requested):
        out = np.asarray(requested, dtype=float).copy()
        if out.shape != (self.size,) or not np.isfinite(out).all():
            raise ValueError("Invalid servo vector")
        for arm, ids in self.indices.items():
            out[ids] = self.commands[arm]
        return out


class SortingEnv(OrcaGymEulerEnv):
    def __init__(self, xml_path, frame_skip=10, timestep=0.002, endpoint="127.0.0.1:50051"):
        super().__init__(
            frame_skip=frame_skip,
            orcagym_addr=endpoint,
            agent_names=["unitree_g1_1"],
            time_step=timestep,
            model_xml_path=str(xml_path),
            skip_grpc_load=True,
            render_mode="none",
            device="cpu",
        )
        self.mj_forward()
        self._sync_view()
        items = [self.model.get_actuator_byid(i) for i in range(self.model.nu)]
        self.joint_names = [item["JointName"] for item in items]
        self.qids = np.array([self.jnt_qposadr(n) for n in self.joint_names])
        self.vids = np.array([self.jnt_dofadr(n) for n in self.joint_names])
        self.gains = np.array([item["GainPrm"][0] for item in items])
        self.limits = np.array([item["CtrlRange"] if item["CtrlLimited"] else [-np.inf, np.inf] for item in items])
        for item in items:
            if not (
                item["TrnType"] == 0
                and item["DynType"] == 0
                and item["GainType"] == 0
                and item["BiasType"] == 1
                and item["GainPrm"][0] > 0
                and np.isclose(item["BiasPrm"][1], -item["GainPrm"][0])
            ):
                raise ValueError("Expected original position servos")
        self.arm_mask = np.array(["_gripper_" not in n for n in self.joint_names])
        self.grippers = Grippers(self.joint_names)
        for arm in ["left", "right"]:
            self.grippers.set(arm, 0.4 / 1.97)  # Same neutral linkage target as a=0,d=0.
        self.command = self.data.qpos.ravel()[self.qids].copy()
        self.last_control = self.command.copy()
        self.fix_base()

    def fix_base(self):
        anchors = [
            n
            for n in self.model.get_body_names()
            if n == "ActorManipulator_Anchor" or (n.startswith("ORCA_MANIPULATOR_") and n.endswith("_Anchor"))
        ]
        if len(anchors) != 1:
            raise ValueError("Expected one manipulator anchor")
        anchor = anchors[0]
        slot = self.equality_find_slot_by_body(anchor)
        if slot < 0:
            raise ValueError("No anchor weld available")
        eq = self.equality_constraint(slot)
        other = eq["obj2_id"] if eq["obj1_id"] == self.model.body_name2id(anchor) else eq["obj1_id"]
        if eq["type"] != 1 or not self.model.body_id2name(other).lower().endswith("_dummy"):
            raise ValueError("Anchor already in use")
        pose = self.get_body_xpos_xmat_xquat(["unitree_g1_1_pelvis"])["unitree_g1_1_pelvis"]
        self.set_mocap_pos_and_quat({anchor: {"pos": pose["xpos"].copy(), "quat": pose["xquat"].copy()}})
        weld = np.zeros(11)
        weld[6] = 1
        weld[10] = 1
        self.equality_update(slot, eq_type=1, obj1_name=anchor, obj2_name="unitree_g1_1_pelvis", data=weld, active=True)
        self.mj_forward()
        self._sync_view()

    def step(self, command):
        self.command = self.grippers.apply(command)
        if np.any(self.command < self.limits[:, 0]) or np.any(self.command > self.limits[:, 1]):
            raise ValueError("Servo target outside control range")
        for _ in range(self.frame_skip):
            # Feed-forward bias compensates the robot, not the gripper mechanisms.
            control = self.command.copy()
            control[self.arm_mask] += 12.0 * (
                self.command[self.arm_mask] - self.data.qpos.ravel()[self.qids][self.arm_mask]
            )
            control[self.arm_mask] += self.data.qfrc_bias.ravel()[self.vids][self.arm_mask] / self.gains[self.arm_mask]
            self.last_control = np.clip(control, self.limits[:, 0], self.limits[:, 1])
            self.do_simulation(self.last_control, 1)
        obs = self.data.qpos.ravel().copy()
        if not np.isfinite(obs).all():
            raise RuntimeError("Non-finite simulation state")
        return obs, 0.0, False, False, {}

    def reset_model(self):
        raise RuntimeError("Create a new run from the current exported layout to reset")


class Executor:
    def __init__(self, env, scene, bridge, loop, out):
        self.env, self.scene, self.bridge, self.loop, self.out = env, scene, bridge, loop, out
        self.index = 0
        self.plans = []
        self.home = env.command.copy()
        self.started = time.monotonic()
        self.carried_guard = None

    def sync(self):
        self.scene.set_qpos(self.env.data.qpos.ravel().copy())

    def tick(self, command, stage):
        tick_started = time.monotonic()
        e, s = self.env, self.scene
        command = e.grippers.apply(command)
        q = e.data.qpos.ravel().copy()
        if self.index % 2 == 0:
            self.loop.run_until_complete(
                asyncio.wait_for(
                    self.bridge.render(q, float(e.data.time), simulate_index=self.index, request_idr=False),
                    15,
                )
            )
        e.step(command)
        self.sync()
        self.index += 1
        if self.carried_guard is not None:
            arm, key, local = self.carried_guard
            hp, hr = s.end_pose(arm)
            op, _ = s.body_pose(key)
            drift = float(np.linalg.norm(hr.T @ (op - hp) - local))
            if drift > 0.04:
                raise RuntimeError(f"{key}: lost grasp during {stage} (relative drift {drift:.3f} m)")
        # Cap at simulation speed; never catch up in a burst after a slow render.
        time.sleep(max(0.0, 0.02 - (time.monotonic() - tick_started)))

    def hold(self, n, stage):
        for _ in range(n):
            self.tick(self.env.command, stage)

    def align_initial_command(self):
        """起步前先把伺服预紧缓出来，避免第一条轨迹被残差带偏。"""
        for _ in range(3):
            start = self.env.command.copy()
            goal = start.copy()
            for binding in self.scene.arms.values():
                ids = [self.env.joint_names.index(name) for name in binding.joint_names]
                goal[ids] = self.env.data.qpos.ravel()[binding.qpos_ids]
            for command in time_samples([start, goal], max_velocity=0.2, max_acceleration=0.4):
                self.tick(command, "initial_command_alignment")
            self.hold(25, "initial_command_settle")
            q = self.env.data.qpos.ravel().copy()
            for binding in self.scene.arms.values():
                ids = [self.env.joint_names.index(name) for name in binding.joint_names]
                q[binding.qpos_ids] = self.env.command[ids]
            if all(self.scene.collision_free(q, arm, penetration_tolerance=0.001) for arm in self.scene.arms):
                return
        raise RuntimeError("Initial commanded arm pose remains in collision; reset the robot away from the bins")

    def ramp_gripper(self, arm, closure, seconds, stage):
        """Keep the arm still while easing this hand's command to its new value."""
        if not np.isfinite([closure, seconds]).all() or not 0 <= closure <= 1 or seconds <= 0:
            raise ValueError("Gripper target must be in [0, 1] and duration positive")
        start = self.env.grippers.closure[arm]
        for blend in smooth_blend(np.linspace(0, 1, int(np.ceil(seconds / 0.02)) + 1)):
            self.env.grippers.set(arm, start + (closure - start) * float(blend))
            self.tick(self.env.command, stage)

    def go_home(self, arm, stage, *, released_key=None):
        """无碰撞安全回家：保持张爪竖直拔出筐腔 → 高处收拢空夹爪 → 锁定手腕平移出筐 → 关节空间归位。

        关键顺序：**绝不能在筐腔内部先闭合夹爪**！释放前做过垂直下探后，手指仍处在刚落底物体的两侧，
        若原地先收爪会把筐里的药盒/药瓶重新夹住，随后回撤轨迹规划因碰撞失败回退线性插值，就会夹着盒子乱甩。
        必须先保持张爪状态原路竖直抬升到筐口安全高度之上，完全脱离物体后再收爪横移回家。
        """
        import numpy as np

        from .planning import plan_joint_path, servo_bias_feasible

        e, s = self.env, self.scene
        a = s.arms[arm]
        ids = [e.joint_names.index(n) for n in a.joint_names]
        target = np.asarray(self.home, dtype=float)[ids]

        self.sync()
        q_cur = e.data.qpos.ravel().copy()
        q_cur[a.qpos_ids] = e.command[ids]
        s.set_qpos(q_cur)
        p_now, r_now = s.end_pose(arm)

        q_home_full = q_cur.copy()
        q_home_full[a.qpos_ids] = target
        s.set_qpos(q_home_full)
        home_p, _ = s.end_pose(arm)
        self.sync()

        # 1. 若当前手在筐区外侧（离 home 水平距离 > 6cm），先保持张爪 + 锁定手腕 r_now 竖直拔高出筐，
        #    到达高处完全脱离筐内物体后，再收拢空夹爪并水平平移回桌面中央侧。
        xy_dist = float(np.hypot(p_now[0] - home_p[0], p_now[1] - home_p[1]))
        if xy_dist > 0.06:
            safe_z = max(float(p_now[2]) + 0.05, 4.98)
            safe_x = min(float(home_p[0]), 0.61) if arm == "left" else max(float(home_p[0]), 0.38)
            try:
                if float(p_now[2]) < safe_z - 0.005:
                    self.move(
                        arm, [float(p_now[0]), float(p_now[1]), safe_z], r_now,
                        stage + "_lift",
                        target=released_key,
                        allow=True,
                        max_velocity=0.30,
                        max_acceleration=0.35,
                    )
            except Exception:
                pass
            # 只有确认手确实已经拔高到筐沿(4.867m)上方安全高度，才把空夹爪收拢到中立位（绝不在筐底夹住物体！）
            self.sync()
            p_lifted, r_lifted = s.end_pose(arm)
            if float(p_lifted[2]) >= 4.94 and e.grippers.closure[arm] < 0.18:
                self.ramp_gripper(arm, 0.4 / 1.97, 0.35, stage + "_fold")
            try:
                self.sync()
                p_lifted, r_lifted = s.end_pose(arm)
                self.move(
                    arm, [safe_x, float(home_p[1]), max(float(p_lifted[2]), safe_z)], r_lifted,
                    stage + "_retreat", max_velocity=0.35, max_acceleration=0.4,
                )
            except Exception:
                pass
        else:
            if abs(e.grippers.closure[arm] - 0.4 / 1.97) > 0.05:
                self.ramp_gripper(arm, 0.4 / 1.97, 0.3, stage + "_fold")

        # 2. 退到桌面中央空旷区后，用碰撞检查的关节空间路径精确还原开局 7 关节配置
        self.sync()
        q_base = e.data.qpos.ravel().copy()
        current = np.asarray(e.command, dtype=float)[ids].copy()
        q_base[a.qpos_ids] = current

        def valid_joint(part):
            full = q_base.copy()
            full[a.qpos_ids] = part
            return s.collision_free(full, arm, penetration_tolerance=0.002) and servo_bias_feasible(s, arm)

        try:
            j_path = plan_joint_path(current, target, a.lower, a.upper, valid_joint, seed=self.index)
            samples = time_samples(j_path, dt=0.02, max_velocity=0.35, max_acceleration=0.5)
        except Exception:
            samples = time_samples([current, target], dt=0.02, max_velocity=0.25, max_acceleration=0.35)

        for part in samples:
            command = e.command.copy()
            command[ids] = part
            self.tick(command, stage)

        if abs(e.grippers.closure[arm] - 0.4 / 1.97) > 0.02:
            self.ramp_gripper(arm, 0.4 / 1.97, 0.25, stage + "_neutral")
        self.hold(30, stage + "_settle")
        self.sync()
        measured = np.asarray(e.data.qpos.ravel(), dtype=float)[a.qpos_ids]
        error = float(np.max(np.abs(measured - target)))
        print(f"  [工具] {stage} 回到初始关节配置（误差 {error:.3f} rad）", flush=True)
        if error > 0.05:
            raise RuntimeError(f"{stage}: home joints off by {error:.3f} rad")

    def move(
        self,
        arm,
        position,
        rotation,
        stage,
        target=None,
        carried=None,
        allow=False,
        max_velocity=0.4,
        max_acceleration=0.8,
    ):
        self.sync()
        s, e = self.scene, self.env
        a = s.arms[arm]
        measured_q = e.data.qpos.ravel().copy()
        q = measured_q.copy()
        ids = [e.joint_names.index(n) for n in a.joint_names]
        # Preserve the last commanded position at phase boundaries. Starting at
        # measured qpos would turn tracking error into a sudden command jump.
        q[a.qpos_ids] = e.command[ids]

        context = {
            "stage": stage, "arm": arm, "seed": self.index, "qpos": q.tolist(),
            "measured_qpos": measured_q.tolist(),
            "position": np.asarray(position).tolist(), "rotation": np.asarray(rotation).tolist(),
            "target": target, "allow": allow,
            "carried": None if carried is None else {
                "arm": carried.arm, "body_id": int(carried.body_id),
                "local_position": carried.local_position.tolist(),
                "local_rotation": carried.local_rotation.tolist(),
            },
        }
        # Retain the last query even when IK fails before a path is produced.
        (self.out / "motion_context.json").write_text(json.dumps(context, indent=2))
        planning_carried = carried
        if carried is not None:
            planning_carried = rebase_carried_for_planning(s, arm, measured_q, q, carried)
            context["planning_carried"] = {
                "arm": planning_carried.arm, "body_id": int(planning_carried.body_id),
                "local_position": planning_carried.local_position.tolist(),
                "local_rotation": planning_carried.local_rotation.tolist(),
            }
            (self.out / "motion_context.json").write_text(json.dumps(context, indent=2))
        path = plan_motion(s, arm, position, rotation, q, target=target, carried=planning_carried, allow=allow, seed=self.index)
        self.plans.append(
            {
                "stage": stage,
                "arm": arm,
                "position": list(position),
                "rotation": np.asarray(rotation).tolist(),
                "path": path.tolist(),
                "max_velocity": max_velocity,
                "max_acceleration": max_acceleration,
            }
        )
        (self.out / "plans.json").write_text(json.dumps(self.plans, indent=2))
        print(f"  [工具] move({stage})", flush=True)
        for part in time_samples(path, dt=0.02, max_velocity=max_velocity, max_acceleration=max_acceleration):
            command = e.command.copy()
            command[ids] = part
            self.tick(command, stage)
        self.hold(30, stage + "_settle")
        self.sync()
        p, r = s.end_pose(arm)
        error = float(np.linalg.norm(p - position))
        angle = float(np.linalg.norm(Rotation.from_matrix(np.asarray(rotation) @ r.T).as_rotvec()))
        # 高位置/末端伸展时伺服有重力残差，多保持一会儿让它收敛，再测一次
        if error > 0.005 or angle > 0.12:
            self.hold(60, stage + "_settle2")
            self.sync()
            p, r = s.end_pose(arm)
            error = float(np.linalg.norm(p - position))
            angle = float(np.linalg.norm(Rotation.from_matrix(np.asarray(rotation) @ r.T).as_rotvec()))
        # 正常不刷屏；只有误差明显时才提示（阈值内直接静默）
        if error > 0.005 or angle > 0.05:
            print(f"        → 到位 误差 {error*1000:.1f}mm 角度 {angle*180/3.14159:.1f}°", flush=True)
        if error > 0.015 or angle > 0.15:
            raise RuntimeError(f"{stage}: actual end pose missed target ({error:.4f} m, {angle:.3f} rad)")
