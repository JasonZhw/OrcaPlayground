"""细粒度工具集：agent 用这些动作逐步控制机械臂。

每个工具只做一小步、且返回 `SkillResult`，由 agent 决定下一步调哪个：
  - 看画面、指物体（observe / point / judge）
  - 移动（move_to / step_move_to / micro_adjust）
  - 夹爪开合（grasp / release / grasp_preset）
  - 决策（decide_grasp_action / decide_place_action / plan_placement）

坐标怎么来：模型只报像素，`grounding` 用单应矩阵换成桌面坐标；
运动求解（IK / 轨迹）交给 `planning`，本模块只负责"调什么、传什么参数"。
"""

from __future__ import annotations

import time

from examples.euler.medication_sorting.failures import SkillResult, classify


class ArmTools:
    """机械臂细粒度工具。内部复用 `Executor` 的运动/夹爪原语，只暴露语义化接口。"""

    def __init__(self, trial, scene, env, bridge, loop, grabber, grounder, backend):
        self.trial = trial
        self.scene = scene
        self.env = env
        self.bridge = bridge
        self.loop = loop
        self.grabber = grabber
        self.grounder = grounder  # 单应矩阵 H 或 None
        self.backend = backend  # 用于 judge 的视觉模型
        self.observation_index = 1_000_000 + int(time.monotonic() * 1000) % 1_000_000_000

    # ------------------------------------------------------------------
    # 感知
    # ------------------------------------------------------------------
    def observe(self) -> dict:
        """拍三路相机，返回 {view_id: ndarray}。"""
        if self.grabber is None:
            return {}
        self.observation_index += 1
        for _i in range(2):
            try:
                self.loop.run_until_complete(
                    self.bridge.render(
                        self.env.data.qpos.ravel(),
                        float(self.env.data.time),
                        simulate_index=self.observation_index,
                        request_idr=True,
                    )
                )
            except Exception:
                return {}  # A failed render must not make old frames look current.
            time.sleep(0.08)
        # 不要求帧索引精确匹配（OrcaLab GUI 的帧计数偶尔对不上会导致取不到帧）；
        # 直接取最新帧，渲染刚刷新过，画面足够新。
        return self.grabber.grab(max_wait=8.0, required_simulate_index=None)


    def point(self, images, object_desc: str, *, hint: str | None = None, lesson: str | None = None):
        """让模型看图报出物体中心像素 → 单应矩阵 → 世界坐标 (x, y)。

        object_desc：自然语言描述，如 "白色药瓶" / "左侧紫色筐"。
        hint / lesson：上一轮点偏反馈与历史跨轮定位经验。
        返回 (x, y) 或 None（模型没报出）。
        """
        import math

        if self.grounder is None or not images or not hasattr(self.backend, "ask"):
            return None
        from examples.euler.medication_sorting.grounding import pixel_to_world

        head = images.get("head_cam")
        if head is None:
            return None
        # 单点：报物体中心（比包围盒更稳）；误差主要来自物体混淆，靠描述与复盘提示区分
        ph, pw = head.shape[:2]
        extra = ""
        if lesson:
            extra += f"\n【历史定位经验】{lesson}"
        if hint:
            extra += f"\n【上次定位纠偏】{hint}"
        prompt = (
            f"这是机器人头部相机俯视桌面（宽 {pw} x 高 {ph}，机器人在画面下方，左紫筐在画面左侧，右蓝筐在画面右侧）。"
            f"请找出「{object_desc}」的几何正中心像素（点在物体本体中心，不要点边缘、阴影或相邻其它物体）。"
            f"{extra}\n"
            f"只能用 0~{pw-1} 的 u 和 0~{ph-1} 的 v。"
            '只输出一行 JSON，不要代码块：{"u":整数,"v":整数}'
        )
        try:
            raw = self.backend.ask([_to_jpg(head)], prompt)
        except Exception:
            return None
        # 兼容代码块 / 前后说明文字 / 浮点数
        u = v = None
        obj = self._extract_json(raw)
        if isinstance(obj, dict):
            try:
                ru, rv = obj.get("u"), obj.get("v")
                if ru is not None and rv is not None:
                    u, v = int(round(float(ru))), int(round(float(rv)))
            except (TypeError, ValueError):
                u = v = None
        if u is None or v is None:
            return None
        h, w = head.shape[:2]
        if not 0 <= u < w or not 0 <= v < h:
            return None
        x, y = pixel_to_world(self.grounder, u, v)
        self.last_point_uv = (u, v)
        self.last_point_3d = None
        try:
            import numpy as np

            from examples.euler.medication_sorting.grounding import TABLE_Z, pixel_depth_to_world

            depth = self.grabber.grab_depth() if self.grabber is not None else None
            if depth is not None and 0 <= v < depth.shape[0] and 0 <= u < depth.shape[1]:
                r0, r1 = max(0, v - 1), min(depth.shape[0], v + 2)
                c0, c1 = max(0, u - 1), min(depth.shape[1], u + 2)
                d_val = float(np.median(depth[r0:r1, c0:c1]))
                self.last_point_3d = pixel_depth_to_world(self.grounder, u, v, d_val)
                # 融合深度相机反投影的 3D 坐标消除高药瓶（11cm）斜视视差（实测平均 xy 残差 ~5.5mm）
                if self.last_point_3d is not None:
                    px, py, pz = (float(self.last_point_3d[0]), float(self.last_point_3d[1]), float(self.last_point_3d[2]))
                    if (TABLE_Z - 0.03 <= pz <= TABLE_Z + 0.16) and math.hypot(px - x, py - y) <= 0.06:
                        x, y = px, py
        except Exception:
            self.last_point_3d = None
        if not math.isfinite(x) or not math.isfinite(y):
            return None
        return (float(x), float(y))

    # ------------------------------------------------------------------
    # 状态
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # 运动
    # ------------------------------------------------------------------
    def move_to(
        self,
        arm,
        x,
        y,
        z,
        rotation=None,
        stage="move",
        target=None,
        allow=False,
        carried=None,
        max_velocity=0.3,
        max_acceleration=0.25,
    ) -> SkillResult:
        """手臂运动到世界坐标 (x,y,z)。rotation 缺省用当前手朝向。

        target：要抓/接触的物体 key，规划时允许接近它；allow：是否允许接触 target。
        carried：已抓持的物体（抬升/搬运时传入，碰撞检查会忽略它与手臂的接触）。
        返回结构化结果；调用者必须检查 ok，不可将失败当成到位。
        """
        import numpy as np

        self.trial.sync()
        if rotation is None:
            _, rotation = self.scene.end_pose(arm)
        try:
            self.trial.move(
                arm,
                np.array([x, y, z]),
                rotation,
                stage,
                target=target,
                allow=allow,
                carried=carried,
                max_velocity=max_velocity,
                max_acceleration=max_acceleration,
            )
            return SkillResult(True, "ok")
        except Exception as exc:  # noqa: BLE001
            return SkillResult(False, classify(exc), f"{type(exc).__name__}: {exc}")


    def step_move_to(
        self,
        arm,
        target,
        stage="move",
        target_key=None,
        carried=None,
        step=0.04,
        max_steps=40,
        rotation=None,
        allow=None,
    ) -> SkillResult:
        """小步移动到 target：每步只走 step（默认 4cm），每步重新解一次 IK。

        保留目标朝向和接触约束；分段并不保证可达或无碰撞。
        """
        import numpy as np

        target = np.asarray(target, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all() or not np.isfinite(step) or step <= 0:
            return SkillResult(False, "unknown", "Invalid step target or step size")
        if allow is None:
            allow = target_key is not None or carried is not None
        self.trial.sync()
        if rotation is None:
            _, rotation = self.scene.end_pose(arm)
        rotation = np.array(rotation, copy=True)
        for _ in range(max_steps):
            self.trial.sync()
            p, _ = self.scene.end_pose(arm)
            d = target - p
            dist = float(np.linalg.norm(d))
            if dist <= step * 1.01:
                m = self.move_to(
                    arm,
                    target[0],
                    target[1],
                    target[2],
                    rotation,
                    stage,
                    target=target_key,
                    allow=allow,
                    carried=carried,
                )
                if m.ok:
                    return m
                # 精确到目标的最后一步 IK 失败，但已经离目标很近 → 接受当前位形，
                # 后续前伸/微调会补上这点偏差，不需要因为最后一小步就整个失败。
                if dist <= 0.03:
                    return SkillResult(True, "ok", detail={"approx": True, "dist": float(dist)})
                return m
            nxt = p + d / dist * step
            m = self.move_to(
                arm, nxt[0], nxt[1], nxt[2], rotation, stage + "_mid", target=target_key, allow=allow, carried=carried
            )
            if not m.ok:
                return m
        return SkillResult(False, "unknown", "step_move_to: step budget exhausted")

    @staticmethod
    def _extract_json(raw: str) -> dict | None:
        """从模型回复中稳健提取最后一个合法 JSON 对象。"""
        import json
        import re

        if not raw:
            return None
        text = str(raw).strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:].strip()
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return obj
        except (TypeError, ValueError):
            pass
        for block in reversed(re.findall(r"\{[^{}]*\}", text)):
            try:
                obj = json.loads(block)
                if isinstance(obj, dict):
                    return obj
            except (TypeError, ValueError):
                continue
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict):
                    return obj
            except (TypeError, ValueError):
                pass
        return None

    def micro_adjust(self, arm, dx=0.0, dy=0.0, dz=0.0, target=None, carried=None) -> SkillResult:
        """微调当前手位置。先同步场景到当前实际状态，再读当前手位置。

        当完整步长（如 forward 6cm）因触及臂展边界或底座轻微碰撞报 ik_no_solution / plan_collision 时，
        自动按 65% → 40% 比例折半回退（不低于 1.2cm），尽量走到可达的最深抓取点而非原地放弃。
        """
        import math

        self.trial.sync()
        p, r = self.scene.end_pose(arm)
        allow = target is not None or carried is not None
        step_norm = math.sqrt(float(dx) ** 2 + float(dy) ** 2 + float(dz) ** 2)
        scales = (1.0, 0.65, 0.40) if step_norm > 0.022 else (1.0,)
        last_res = None
        for sc in scales:
            if sc < 1.0 and step_norm * sc < 0.012:
                continue
            sdx, sdy, sdz = float(dx) * sc, float(dy) * sc, float(dz) * sc
            res = self.move_to(
                arm,
                p[0] + sdx,
                p[1] + sdy,
                p[2] + sdz,
                r,
                "micro_adjust",
                target=target,
                allow=allow,
                carried=carried,
            )
            if res.ok:
                if sc < 1.0:
                    return SkillResult(
                        True,
                        "ok",
                        detail={"scaled": sc, "actual_delta": [sdx, sdy, sdz]},
                    )
                return res
            last_res = res
            if res.code not in ("ik_no_solution", "plan_collision"):
                return res
            self.trial.sync()
            p, r = self.scene.end_pose(arm)
        return last_res or SkillResult(False, "unknown", "micro_adjust failed")

    # ------------------------------------------------------------------
    # 夹爪
    # ------------------------------------------------------------------
    def validate_pick_point(self, key, xy, *, placed=None) -> SkillResult:
        """身份校验：模型指的点是不是落在目标物体上（而不是旁边另一个物体）。

        最近邻 + 容差判定（50mm，兼容桌面边缘轻微单应外推误差），同时跳过已入筐物体。
        校验不通过时在 detail["hint"] 中给出明确的方向偏移与误点物体提示，供下一轮重定位纠偏。
        """
        import numpy as np

        self.trial.sync()
        xy = np.asarray(xy, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            return SkillResult(False, "target_mismatch", "Visual point is not a finite 2D point")
        p, _ = self.scene.body_pose(key)
        distance = float(np.linalg.norm(xy - p[:2]))
        nearest_other = None
        nearest_name = None
        placed_map = placed if isinstance(placed, dict) else {}
        for other in ("calcium", "melatonin", "herbbox", "pharyngitis"):
            if other == key or other not in self.scene.bodies or placed_map.get(other):
                continue
            q, _ = self.scene.body_pose(other)
            gap = float(np.linalg.norm(xy - q[:2]))
            if nearest_other is None or gap < nearest_other:
                nearest_other = gap
                nearest_name = other
        if distance > 0.050 or (nearest_other is not None and distance > nearest_other + 0.005):
            # 俯视图坐标语义：+x 为画面左（机器人左侧），-x 为画面右；-y 为画面上（远离机器人）
            err_x = float(xy[0] - p[0])
            err_y = float(xy[1] - p[1])
            dirs = []
            if abs(err_x) > 0.02:
                dirs.append(f"偏{'左' if err_x > 0 else '右'} {abs(err_x)*100:.1f}cm")
            if abs(err_y) > 0.02:
                dirs.append(f"偏{'下(近)' if err_y > 0 else '上(远)'} {abs(err_y)*100:.1f}cm")
            dir_text = "、".join(dirs) if dirs else f"偏离 {distance*100:.1f}cm"
            near_text = f"（靠近其它物体 {nearest_name}）" if (nearest_other is not None and nearest_other < distance) else ""
            corr = f"上次点击位置相对目标中心{dir_text}{near_text}，请重新找准目标本体正中心。"
            return SkillResult(
                False,
                "target_mismatch",
                f"Visual point is {distance*100:.1f} cm from the target (nearest other object "
                f"{'-' if nearest_other is None else f'{nearest_name}:{nearest_other*100:.1f} cm'})",
                detail={"hint": corr},
            )
        return SkillResult(True, "ok")


    def grasp(self, arm, closure=1.0, seconds=1.2) -> SkillResult:
        """闭合夹爪到 closure（0-1）。"""
        try:
            self.trial.ramp_gripper(arm, closure, seconds, "grasp")
            return SkillResult(True, "ok")
        except Exception as exc:  # noqa: BLE001
            return SkillResult(False, classify(exc), f"{type(exc).__name__}: {exc}")

    def release(self, arm, seconds=1.2) -> SkillResult:
        """张开夹爪。"""
        return self.grasp(arm, 0.0, seconds)

    def check_grasp(self, key, initial_z, rise=0.02) -> bool:
        """物体是否跟着试抬上升；接触判定之后仍需通过此检查。

        2cm 是保守阈值——只要物体被稳定带动就认为夹持成立，
        不要求抬升幅度很大（避免把「能夹住」误判成「没夹住」）。
        """
        self.trial.sync()
        p, _ = self.scene.body_pose(key)
        return p[2] - initial_z >= rise

    def check_contact(self, arm, key) -> bool:
        """接触确认：夹爪手指是否与物体有实际接触（基于接触对）。

        返回 True 只表示手指碰到物体，不代表夹稳或能够搬运。
        """
        import mujoco

        self.trial.sync()
        mujoco.mj_forward(self.scene.m, self.scene.d)  # 刷新接触数据
        binding = self.scene.arms[arm]
        obj_geoms = self.scene.body_geoms(key, descendants=True)
        finger_geoms = binding.finger_geom_ids
        for contact in self.scene.d.contact:
            if contact.dist >= 0:  # dist<0 才是穿透接触
                continue
            a, b = int(contact.geom1), int(contact.geom2)
            if (a in finger_geoms and b in obj_geoms) or (b in finger_geoms and a in obj_geoms):
                return True
        return False

    def release_ready(self, key, bin_key) -> bool:
        """释放前几何放行判据：物体质心在筐口安全区内，且主体轮廓未跨出真实筐口上沿。

        放宽原版对"全部顶点必须严格小于底板 -3mm"的苛刻限制（真实筐口四壁比底板外扩约 1.1cm，
        且第二件物体可能需要悬在第一件直立药瓶上方释放、允许落下后碰撞或叠压在已有物体上）。
        """
        import numpy as np

        from examples.euler.medication_sorting.scene import vertices

        self.trial.sync()
        s = self.scene
        bin_geoms = s.body_geoms(bin_key)
        floors = [g for g in bin_geoms if int(s.m.geom_type[g]) == 6 and s.m.geom_size[g, 2] < 0.015]
        floor = min(floors, key=lambda g: s.m.geom_pos[g, 2])
        origin = s.d.geom_xpos[floor]
        rotation = s.d.geom_xmat[floor].reshape(3, 3)
        item = (vertices(s, key) - origin) @ rotation
        center = (s.d.xipos[s.body_id(key)] - origin) @ rotation
        bin_verts = (vertices(s, bin_key) - origin) @ rotation
        rim = float(bin_verts[:, 2].max())
        bottom = float(item[:, 2].min())
        half_floor = s.m.geom_size[floor, :2]
        # 真实筐口内沿比窄底板更宽：质心在底板内侧，且外轮廓在筐口内壁（容忍最多 5mm 顺壁滑入）即可安全松手
        rim_half_xy = np.maximum(half_floor, bin_verts[:, :2].max(axis=0) - 0.003) if len(bin_geoms) > 1 else (half_floor - 0.003)
        if not (
            np.isfinite(item).all()
            and np.all(np.abs(center[:2]) <= half_floor - 0.005)
            and np.all(np.abs(item[:, :2]) <= rim_half_xy + 0.005)
            and s.m.geom_size[floor, 2] - 0.004 <= bottom <= rim + 0.16
        ):
            return False
        return True

    def lower_for_release(self, arm, key, bin_key, carried, rotation) -> SkillResult:
        """释放前贴近下放：物体已在筐口正上方后，在不碰筐沿与筐内已有物体的前提下竖直下探到最低安全释放点。

        采用快速 mink 单种子探针筛选可达且无碰撞的最大下探深度（耗时 <80ms），
        再以低速平稳下降（0.07 m/s），大幅减小自由落体高度，防止药瓶弹跳翻倒或砸歪已有物体。
        """
        import mink
        import mujoco
        import numpy as np

        from examples.euler.medication_sorting.planning import rebase_carried_for_planning, servo_bias_feasible
        from examples.euler.medication_sorting.scene import vertices

        self.trial.sync()
        s, e = self.scene, self.env
        binding = s.arms[arm]
        p_now, _ = s.end_pose(arm)
        rot = np.asarray(rotation, dtype=float)

        try:
            floor_z = float(vertices(s, bin_key)[:, 2].min()) + 0.014
            obj_min_z = float(vertices(s, key)[:, 2].min())
        except Exception:
            return SkillResult(True, "ok", detail={"lowered_m": 0.0})

        # 目标：物体底面离筐底约 4.5cm（既消除高处抛落弹跳，又保证松爪后物体能彻底脱离两指之间落入筐底，
        # 避免下探过深贴底导致手指仍包在盒子两侧、抬手或收爪时把盒子重新夹带出来）。
        max_drop = min(0.085, max(0.0, obj_min_z - (floor_z + 0.045)))
        if max_drop < 0.015:
            return SkillResult(True, "ok", detail={"lowered_m": 0.0})

        measured_q = e.data.qpos.ravel().copy()
        q_seed = measured_q.copy()
        ids = [e.joint_names.index(n) for n in binding.joint_names]
        q_seed[binding.qpos_ids] = e.command[ids]
        try:
            plan_carried = rebase_carried_for_planning(s, arm, measured_q, q_seed, carried)
        except Exception:
            plan_carried = carried

        frame_name = s.m.body(binding.end_body_id).name
        arm_dofs = set(int(i) for i in binding.dof_ids)
        non_arm = [i for i in range(s.m.nv) if i not in arm_dofs]

        chosen_dz = 0.0
        for dz in np.linspace(max_drop, 0.018, 6):
            cand_pos = np.array([float(p_now[0]), float(p_now[1]), float(p_now[2]) - float(dz)], dtype=float)
            target_se3 = mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(rot), cand_pos)
            cfg = mink.Configuration(s.m, q_seed.copy())
            task = mink.FrameTask(frame_name, "body", position_cost=1.0, orientation_cost=5.0)
            task.set_target(target_se3)
            tasks = [task] + ([mink.DofFreezingTask(s.m, non_arm)] if non_arm else [])
            ok_ik = True
            for _ in range(45):
                try:
                    v = mink.solve_ik(cfg, tasks, dt=0.1, solver="daqp", damping=1e-6)
                    cfg.integrate_inplace(v, dt=0.1)
                except mink.NoSolutionFound:
                    ok_ik = False
                    break
            if not ok_ik:
                continue
            q_cand = q_seed.copy()
            q_cand[binding.qpos_ids] = cfg.q[binding.qpos_ids]
            if np.any(q_cand[binding.qpos_ids] < binding.lower) or np.any(q_cand[binding.qpos_ids] > binding.upper):
                continue
            d_tmp = mujoco.MjData(s.m)
            d_tmp.qpos[:] = q_cand
            mujoco.mj_forward(s.m, d_tmp)
            pos_err = float(np.linalg.norm(d_tmp.xpos[binding.end_body_id] - cand_pos))
            if pos_err > 0.006:
                continue
            if s.collision_free(q_cand, arm, carried=plan_carried, penetration_tolerance=0.001) and servo_bias_feasible(s, arm):
                chosen_dz = float(dz)
                break

        self.trial.sync()
        if chosen_dz < 0.015:
            return SkillResult(True, "ok", detail={"lowered_m": 0.0})

        res = self.move_to(
            arm,
            float(p_now[0]),
            float(p_now[1]),
            float(p_now[2]) - chosen_dz,
            rotation=rot,
            stage=f"{key}_lower_release",
            carried=carried,
            max_velocity=0.07,
            max_acceleration=0.04,
        )
        if res.ok:
            return SkillResult(True, "ok", detail={"lowered_m": chosen_dz})
        # 下探属于锦上添花的平稳优化：若中途受阻，保持在当前筐口内安全位置直接释放，不因此判败
        return SkillResult(True, "ok", detail={"lowered_m": 0.0, "skipped_reason": res.code})


    def grasp_staged(self, arm) -> SkillResult:
        """三段式闭合 + 握持：0.4→0.7→1.0，给物体时间被夹稳（对齐 pick_place）。"""
        try:
            for closure, seconds in [(0.4, 1.2), (0.7, 1.5), (1.0, 2.0)]:
                self.trial.ramp_gripper(arm, closure, seconds, "grasp_staged")
            self.trial.hold(30, "grip_hold")
            return SkillResult(True, "ok")
        except Exception as exc:  # noqa: BLE001
            return SkillResult(False, classify(exc), f"{type(exc).__name__}: {exc}")

    def grasp_preset(self, arm, key):
        """夹爪闭合预设：三段式闭合 + 接触确认。

        成功结果中 carried 仅供试抬；必须验证物体跟随之后才允许搬运。
        """
        try:
            closed = self.grasp_staged(arm)
            if not closed.ok:
                return closed
            if not self.check_contact(arm, key):
                return SkillResult(False, "lost_grasp", "No finger contact after closure")
            # 建立抓持关系：之后抬升/搬运时碰撞检查会忽略「手-物体」接触
            carried = self.scene.attach_object(arm, key, self.env.data.qpos.ravel().copy())
            return SkillResult(True, "ok", detail={"carried": carried})
        except Exception as exc:  # noqa: BLE001
            return SkillResult(False, classify(exc), f"{type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------
    # 判断
    # ------------------------------------------------------------------
    def judge(self, images, question: str):
        """视觉判断：让模型回答一个 yes/no 问题。

        返回 (bool|None, raw)。None 表示无法判断。
        """
        import re

        if not images or not hasattr(self.backend, "ask"):
            return None, "无图/无模型"
        head = images.get("head_cam")
        if head is None:
            return None, "无 head_cam"
        prompt = question + ' 只输出 JSON：{"answer": true} 或 {"answer": false}'
        try:
            raw = self.backend.ask([_to_jpg(head)], prompt)
        except Exception as exc:  # noqa: BLE001
            return None, f"{type(exc).__name__}: {exc}"
        m = re.search(r'"answer"\s*:\s*(true|false)', raw, re.IGNORECASE)
        if not m:
            return None, raw[:60]
        return m.group(1).lower() == "true", raw[:60]



    def lateral_offset(self, arm, key):
        """夹爪到物体中心的水平偏移 (dx, dy)（米）；取不到返回 None。

        优先采用头部深度相机反投影的目标 3D 点 + 机械臂正运动学末端位姿做对齐辅助（具备真机可迁移性）；
        当深度流不可用或重抓时物体已被碰移超过 3cm 时，退回仿真几何真值兜底。
        """
        import numpy as np

        try:
            self.trial.sync()
            from examples.euler.medication_sorting.geometry import lateral_offset as _lo

            sim_off = _lo(self.scene, arm, key)
            if getattr(self, "last_point_3d", None) is not None:
                hp, _ = self.scene.end_pose(arm)
                obj = np.asarray(self.last_point_3d, dtype=float)
                depth_off = (float(obj[0] - hp[0]), float(obj[1] - hp[1]))
                if sim_off is None or np.hypot(depth_off[0] - sim_off[0], depth_off[1] - sim_off[1]) <= 0.03:
                    return depth_off
            return sim_off
        except Exception:
            return None

    def fingertip_gap(self, arm, key):
        """沿接近方向到有效夹取区的净空（米）；取不到返回 None。

        优先采用头部深度相机反投影的物体 3D 表面点沿实际接近轴（左臂 -y 水平前伸 / 右臂 -z 竖直下压）测算，
        避免欧氏距离混入两指张开宽度；深度不可用或物体发生较大位移时退回几何模型兜底。
        """
        import numpy as np

        try:
            self.trial.sync()
            from examples.euler.medication_sorting.geometry import fingertip_clearance

            sim_gap = fingertip_clearance(self.scene, arm, key)
            if getattr(self, "last_point_3d", None) is not None:
                prefix = "l" if arm == "left" else "r"
                tips = [
                    np.asarray(self.scene.body_pose(f"unitree_g1_1_gripper_{prefix}_{part}_link4")[0], dtype=float)
                    for part in ("inner", "outer")
                ]
                surface = np.asarray(self.last_point_3d, dtype=float)
                if arm == "right":
                    depth_gap = float(min(t[2] for t in tips) - (surface[2] - 0.012))
                else:
                    depth_gap = float(min(t[1] for t in tips) - (surface[1] + 0.012))
                if sim_gap is None or abs(depth_gap - sim_gap) <= 0.03:
                    return depth_gap
            return sim_gap
        except Exception:
            return None

    def decide_approach(self, arm, object_desc, object_xyz, images, hint=None, lesson=None):
        """让模型看图决定从哪个方向/高度接近抓取：返回 (dx, dy, dz) 偏移（米）或 None。"""
        if not images or not hasattr(self.backend, "ask") or object_xyz is None:
            return None
        head = images.get("head_cam")
        if head is None:
            return None
        hint_line = f"\n【上一轮结果】{hint}\n" if hint else ""
        lesson_line = f"\n【跨轮复盘经验】{lesson}\n" if lesson else ""
        prompt = (
            "你是机器人抓取规划器。只输出一行 JSON 指令，不要解释。\n"
            f"你要抓「{object_desc}」，它的三维位置约：x={object_xyz[0]:.3f} m，"
            f"y={object_xyz[1]:.3f} m，表面高 z={object_xyz[2]:.3f} m。\n"
            "默认抓取点已经按握法算好。这是头部俯视图：\n"
            "  ① 物体周围有没有别的东西挡着默认的接近方向？\n"
            "  ② 如果有，夹爪起始位置该往哪偏移多少（dx 左右、dy 前后、dz 高低，单位厘米）；\n"
            "  ③ 没有特别情况就都填 0（不要无故偏移）。\n"
            f"{hint_line}{lesson_line}"
            '只输出 JSON：{"dx_cm":0,"dy_cm":0,"dz_cm":0,"reason":"..."}'
        )
        try:
            raw = self.backend.ask([_to_jpg(head)], prompt)
        except Exception:
            return None
        obj = self._extract_json(raw)
        if not isinstance(obj, dict):
            return None
        try:
            dx = min(max(float(obj.get("dx_cm", 0)), -2.0), 2.0) / 100.0
            dy = min(max(float(obj.get("dy_cm", 0)), -2.0), 2.0) / 100.0
            dz = min(max(float(obj.get("dz_cm", 0)), -3.0), 3.0) / 100.0
        except (TypeError, ValueError):
            return None
        return (dx, dy, dz), str(obj.get("reason", "") or "")[:60]

    def decide_grasp_action(
        self,
        arm,
        object_desc,
        images,
        hint=None,
        lesson=None,
        *,
        history: list[str] | None = None,
        sensor_hint: str | None = None,
    ):
        """到抓取点后，让大模型结合画面、本轮已执行轨迹、辅助测距与历史经验给出下一步动作。

        返回 (action, reason, seen, dist_m)：
          action ∈ {"grasp","left","right","forward","backward","retreat","skip"}
          dist_m 是模型估算的偏移/还差多少（米，0 表示没给）
        """
        if not images or not hasattr(self.backend, "ask"):
            return "unknown", "无法判断", "（无图）", 0.0
        wrist = images.get("camera_left" if arm == "left" else "camera_right")
        head = images.get("head_cam")
        views = [v for v in (head, wrist) if v is not None]
        if not views:
            return "unknown", "无相机", "（无相机）", 0.0
        if arm == "left":
            fwd_desc = "forward=夹爪还没伸到物体两侧，需要水平前伸（往物体方向）"
            back_desc = "backward=伸过头了，需要后退"
        else:
            fwd_desc = "forward=夹爪还在物体上方、没降到能夹住的高度，需要竖直下降"
            back_desc = "backward=降得太低/插进物体，需要抬高"
        hist_line = f"\n【本轮已执行步骤】{' → '.join(history[-5:])}\n" if history else ""
        sensor_line = f"【实时对准读数】{sensor_hint}\n" if sensor_hint else ""
        hint_line = f"【上一轮反馈】{hint}\n" if hint else ""
        lesson_line = f"【历史经验复盘】{lesson}\n" if lesson else ""
        prompt = (
            "你是机器人抓取控制器。只输出一行 JSON 指令，不要解释、不要分析过程、不要代码块。\n"
            f"夹爪正在对准「{object_desc}」。下面两张图："
            f"第一张是头部俯视图（能看到整张桌面、两个筐、夹爪和物体），"
            f"第二张是{arm}腕部近景（只能看到两指和很近的一小块区域）。"
            f"{hist_line}{sensor_line}{hint_line}{lesson_line}"
            "【决策准则】\n"
            "  ① 先看横向是否居中：若物体在两指连线偏左选 left，偏右选 right；若横向已基本居中，绝不要再选 left/right 来回微调！\n"
            "  ② 横向居中后看接近深度：若指尖离物体夹持区还有明显距离（未进入指缝/未降到盒体上沿），选 forward；\n"
            "  ③ 当物体已处于两指之间且深度已到位（或实时读数显示已进入可夹取范围 / forward 已达极限），立即果断选 grasp！\n"
            "  ④ 左右方向只以第一张头部俯视图为准（图里机器人在下方：物体偏左->left，偏右->right）。\n"
            f"① action：能夹住=grasp；物体偏左=left；偏右=right；{fwd_desc}=forward；"
            f"{back_desc}=backward；需退后=retreat；抓不了=skip；\n"
            f"② dist_cm：估算还需要移动多少厘米（数字，例如 3.5；已对齐/grasp 则填 0）；\n"
            f"③ seen：一句话（≤25字）描述物体相对夹爪的位置；\n"
            f"④ reason：一句话（≤20字）说明为什么。\n"
            "只输出 JSON（action 放第一个），不要代码块："
            '{"action":"grasp","dist_cm":0,"seen":"...","reason":"..."}'
        )
        raw = ""
        for combo in (views, [wrist] if wrist is not None else None, [head] if head is not None else None):
            if not combo:
                continue
            try:
                raw = self.backend.ask([_to_jpg(v) for v in combo], prompt)
            except Exception:
                raw = ""
            if raw.strip():
                break
        if not raw.strip():
            return "unknown", "模型无响应", "（模型未返回内容）", 0.0
        return parse_action(raw, {"grasp", "left", "right", "forward", "backward", "retreat", "skip"})

    def decide_place_action(self, arm, object_desc, bin_desc, images, hint=None):
        """放置阶段：大模型看画面判断物体是否在筐口正上方，决定微调方向。

        返回 (action, reason, seen, dist_m)：action ∈ {"aligned","left","right","forward","backward"}。
        hint：上一轮失败码的中文提示，喂回给大模型做恢复决策。
        """

        if not images or not hasattr(self.backend, "ask"):
            return "unknown", "无法判断", "（无图）", 0.0
        # 放置判断只用头部俯视图：它同时看得到物体和筐口，能直接判断「在不在筐口范围内」
        head = images.get("head_cam")
        views = [head] if head is not None else []
        if not views:
            return "unknown", "无头部相机", "（无 head_cam）", 0.0
        hint_line = f"\n【上一轮结果】{hint}\n" if hint else ""
        prompt = (
            "你是机器人放置控制器。只输出一行 JSON 指令，不要解释、不要分析过程。\n"
            f"机器人正抓着「{object_desc}」，准备放进「{bin_desc}」。"
            f"这是头部俯视图，能看到夹爪抓着的物体、筐口，以及筐里**已经放好的其它物体**。"
            f"{hint_line}"
            "请依次判断：\n"
            "① 筐里现在有什么：已放了哪些物体？占在哪一侧？哪一侧还空着？\n"
            "② 这个物体是否已经在筐口正上方（松手就能掉进筐里）？\n"
            "③ 还没到的话，往哪个方向挪多少厘米能进筐口；到了就选 aligned。\n"
            "   （允许落在已有物体旁边、甚至压在上面——不必要求互不接触。）\n"
            "【方向怎么定】以前视俯视图为准（图里机器人在下方、远处在上方）：\n"
            "  物体在画面偏左 → left；偏右 → right；\n"
            "  物体更靠上（离机器人更远）→ forward；更靠下（离机器人更近）→ backward。\n"
            "action：aligned（可以下放）/ left / right / forward / backward（往哪挪）；\n"
            "dist_cm：还要挪多少厘米（aligned 填 0）；\n"
            "seen：一句话（≤40字）写清「筐内已有什么 + 本次落点在哪一侧」。\n"
            "只输出 JSON（action 放第一个），不要代码块："
            '{"action":"aligned","dist_cm":0,"seen":"..."}'
        )
        raw = ""
        for combo in (views,):
            try:
                raw = self.backend.ask([_to_jpg(v) for v in combo], prompt)
            except Exception:
                raw = ""
            if raw.strip():
                break
        if not raw.strip():
            return "unknown", "模型无响应", "（无响应）", 0.0
        return parse_action(raw, {"aligned", "left", "right", "forward", "backward"})


    def decide_carry_recovery(self, arm, object_desc, bin_desc, images, hint=None):
        """搬运被下方物体挡住时，让大模型看画面决定怎么绕过去。

        可选项不止"抬高"：如果筐口某一侧空着，横着偏过去往往更省事；
        但最常见的答案是"其实现在就能松手"——所以先问"能不能直接放"。
        返回 (raise_cm, lateral_cm, reason, can_release)。
        """
        import json
        import re

        if not images or not hasattr(self.backend, "ask"):
            return 6.0, 0.0, "模型无响应，默认抬高", False
        head = images.get("head_cam")
        if head is None:
            return 6.0, 0.0, "无头部相机，默认抬高", False
        hint_line = f"\n【上一轮结果】{hint}\n" if hint else ""
        prompt = (
            f"机器人抓着「{object_desc}」，目标是「{bin_desc}」。水平搬运时被挡住了。"
            f"这是头部俯视图，能看到筐口、筐里已有的物体、以及周围哪些方向是空的。{hint_line}"
            "请先回答最重要的一件事：**物体现在是不是已经在筐口正上方、松手就能掉进去？**\n"
            "  如果已经在了 → can_release=true，不要再绕，raise_cm 和 lateral_cm 都填 0；\n"
            "  如果还没到   → can_release=false，再决定怎么过去：\n"
            "      · 左右哪边空就从哪边横向绕（优先，成本低）\n"
            "      · 实在没空位才抬高\n"
            "只输出 JSON，不要代码块："
            '{"can_release":false,"raise_cm":0,"lateral_cm":6,"reason":"右边空，横向绕过去"}'
        )
        try:
            raw = self.backend.ask([_to_jpg(head)], prompt)
        except Exception:
            return 6.0, 0.0, "模型无响应，默认抬高", False
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            return 6.0, 0.0, "输出无法解析，默认抬高", False
        try:
            obj = json.loads(m.group(0))
        except (TypeError, ValueError):
            return 6.0, 0.0, "输出无法解析，默认抬高", False
        reason = str(obj.get("reason", "") or "").strip()[:40]
        if bool(obj.get("can_release", False)):
            return 0.0, 0.0, reason or "已在筐口上方，直接下放", True
        try:
            raise_cm = float(min(max(float(obj.get("raise_cm", 0)), 0.0), 12.0))
            lateral_cm = float(min(max(float(obj.get("lateral_cm", 0)), -12.0), 12.0))
        except (TypeError, ValueError):
            return 6.0, 0.0, "数值非法，默认抬高", False
        return raise_cm, lateral_cm, reason, False

    def plan_placement(self, arm, object_desc, bin_desc, images):
        """放置规划：大模型看筐内情况，决定放筐里的哪个位置（相对筐中心的偏移）。

        返回 (ready, dx_m, dy_m, seen)：ready=能否下放，dx/dy=相对筐中心的偏移（米）。
        """
        import json
        import re

        if not images or not hasattr(self.backend, "ask"):
            return True, 0.0, 0.0, "（无图，放筐中心）"
        head = images.get("head_cam")
        if head is None:
            return True, 0.0, 0.0, "（无 head_cam，放筐中心）"
        prompt = (
            f"机器人抓着「{object_desc}」，准备放进「{bin_desc}」。"
            f"这是头部俯视图，能同时看到：被抓的物体、目标筐口、以及筐里已经放进去的其他物体。"
            f"请像人一样决定这一件该放在筐里的哪个位置：\n"
            f"① ready：现在能不能下放（物体是否已大致在筐口上方）；\n"
            f"② dx_cm / dy_cm：相对筐中心往哪偏（厘米，正数=画面右/远，负数=画面左/近）；\n"
            f"③ seen：一句话描述筐内已有什么、物体在哪。\n"
            f"重要：筐里后面还要放同类物体，所以【不要放正中间】，应偏向一侧（如 -4~-2cm），"
            f"给下一件留出空位；如果筐里已有物体，就挑空的那一侧放，避免叠在一起。\n"
            "只输出 JSON：{\"ready\":true,\"dx_cm\":0,\"dy_cm\":0,\"seen\":\"...\"}"
        )
        try:
            raw = self.backend.ask([_to_jpg(head)], prompt)
        except Exception:
            return True, 0.0, 0.0, "（模型无响应，放筐中心）"
        obj = {}
        try:
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                obj = json.loads(m.group(0))
        except Exception:
            obj = {}

        def num(name):
            try:
                return float(obj.get(name, 0) or 0)
            except (TypeError, ValueError):
                return 0.0

        ready = bool(obj.get("ready", True)) if isinstance(obj, dict) else True
        # 注意世界坐标符号：俯视图里画面向右对应世界 -x，画面向上（远）对应世界 -y！
        dx = max(-0.06, min(0.06, -num("dx_cm") / 100.0))
        dy = max(-0.06, min(0.06, -num("dy_cm") / 100.0))
        return ready, dx, dy, str(obj.get("seen", "") or "")

    def survey_scene(self, images, goal=None, keys=None, *, lesson=None):
        """开局：让大模型观察场景，说出看到什么、打算怎么做、按什么顺序处理。

        goal：任务目标（自然语言）；keys：候选物体 key，用来让模型给出处理顺序。
        返回 (seen, plan, order)：order 是模型建议的顺序（可能是 None 或非法排列）。
        顺序只作建议：调用方必须校验它是 keys 的合法排列，否则回退原顺序。
        """
        import json
        import re

        if not images or not hasattr(self.backend, "ask"):
            return "无法观察场景", "按固定顺序处理", None
        head = images.get("head_cam")
        if head is None:
            return "无法观察场景", "按固定顺序处理", None
        task_line = f"任务目标：{goal}。\n" if goal else ""
        lesson_line = f"【上次运行复盘】{lesson}\n" if lesson else ""
        order_line = ""
        if keys:
            order_line = (
                f"③ 按什么顺序处理最省事（同一条手臂必须先抓近处物体、再抓远处物体，避免近处挡路）。"
                f"候选物体固定为这些 key：{list(keys)}，每个都要处理一次、不重复不遗漏。\n"
            )
        prompt = (
            "这是机器人工作台的头部俯视图。"
            f"{task_line}{lesson_line}"
            "请只根据画面里真正看到的东西，用简洁自然的中文说出："
            "① 桌面上有哪些物体（形状 + 大致方位）；"
            "② 吸取上次经验，你打算怎么处理。"
            f"{order_line}"
            '输出 JSON：{"seen":"...","plan":"...","order":["key1","key2"]}'
        )
        try:
            raw = self.backend.ask([_to_jpg(head)], prompt)
        except Exception:
            return "无法观察场景", "按固定顺序处理", None
        seen = re.search(r'"seen"\s*:\s*"([^"]*)"', raw)
        plan = re.search(r'"plan"\s*:\s*"([^"]*)"', raw)
        order = None
        m = re.search(r'"order"\s*:\s*\[([^\]]*)\]', raw)
        if m:
            try:
                parsed = json.loads("[" + m.group(1) + "]")
                if all(isinstance(item, str) for item in parsed):
                    order = parsed
            except (TypeError, ValueError):
                order = None
        return (
            seen.group(1) if seen else "（模型未描述）",
            plan.group(1) if plan else "按固定顺序处理",
            order,
        )


def parse_action(raw, allowed):
    """把模型回复解析成动作。弱模型常带说明文字、写中文键值、距离写负数，
    严格 JSON 解析会把这些判成 unknown、白烧预算（DeepSeek 每轮都会出现一两次）。"""
    import json
    import math
    import re

    text = str(raw or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]

    key_aliases = {
        "action": "action", "动作": "action", "行为": "action", "决定": "action",
        "dist_cm": "dist_cm", "distance": "dist_cm", "dist": "dist_cm", "距离": "dist_cm", "厘米": "dist_cm",
        "reason": "reason", "理由": "reason", "原因": "reason", "依据": "reason",
        "seen": "seen", "看到": "seen", "观察": "seen", "描述": "seen", "画面": "seen",
    }

    def _normalize(obj):
        if not isinstance(obj, dict):
            return None
        canon = {}
        for k, v in obj.items():
            canon.setdefault(key_aliases.get(str(k).strip().lower(), str(k).strip().lower()), v)
        action = str(canon.get("action", "")).strip().lower()
        if action not in allowed:
            synonyms = (
                (("aligned", "对齐", "已对齐", "可以下放", "下放"), "aligned"),
                (("grasp", "夹取", "抓取", "夹住", "夹紧", "闭合", "抓"), "grasp"),
                (("forward", "前进", "向前", "前伸", "往前", "向下", "下降", "下压"), "forward"),
                (("backward", "后退", "向后", "往回", "向上", "抬高"), "backward"),
                (("retreat", "退后", "退开"), "retreat"),
                (("skip", "跳过", "放弃", "不抓"), "skip"),
                (("right", "右", "向右", "右移"), "right"),
                (("left", "左", "向左", "左移"), "left"),
            )
            for words, english in synonyms:
                if english in allowed and any(word in action for word in words):
                    action = english
                    break
        if action not in allowed:
            return None
        dist = canon.get("dist_cm", 0)
        if isinstance(dist, bool) or not isinstance(dist, (int, float)) or not math.isfinite(dist):
            dist = 0.0
        dist = min(max(float(dist), 0.0), 12.0)
        return action, str(canon.get("reason", "")), str(canon.get("seen", "")), dist / 100

    try:
        parsed = _normalize(json.loads(text))
    except (TypeError, ValueError):
        parsed = None
    if parsed is not None:
        return parsed
    for block in reversed(re.findall(r"\{[^{}]*\}", text)):
        try:
            parsed = _normalize(json.loads(block))
        except (TypeError, ValueError):
            parsed = None
        if parsed is not None:
            return parsed
    meta_words = ("用户", "希望我", "我需要", "让我", "分析", "根据头部", "下一步动作")
    if len(text) <= 30 and not any(word in text for word in meta_words):
        for words, english in (
            (("夹取", "抓取", "夹住", "闭合", "直接抓", "抓"), "grasp"),
            (("向右", "右移", "偏右"), "right"),
            (("向左", "左移", "偏左"), "left"),
            (("后退", "往回"), "backward"),
            (("前伸", "向前", "前进", "往前"), "forward"),
        ):
            if english in allowed and any(word in text for word in words):
                return english, "（从文字中识别）", text.strip()[:40], 0.03
    return "unknown", "模型响应不完整或不合法", "", 0.0


_TMP_DIR = None


def _to_jpg(arr):
    """ndarray → jpg 路径（模型后端需要文件路径）。

    文件名按图像内容哈希生成：一次请求里会有多张图，用固定文件名会让它们互相覆盖，
    后端读到的全是最后写入的那张（实测导致"两张图完全一致"、模型只能盲猜）。
    内容相同的帧复用同一个文件。
    """
    import hashlib
    import pathlib
    import tempfile
    import time

    import numpy as np
    from PIL import Image

    global _TMP_DIR
    if _TMP_DIR is None:
        _TMP_DIR = pathlib.Path(tempfile.mkdtemp(prefix="med_agent_"))
    digest = hashlib.sha1(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]
    p = _TMP_DIR / f"view_{digest}.jpg"
    if not p.exists():
        Image.fromarray(arr).save(p, "JPEG", quality=85)
        try:
            files = list(_TMP_DIR.glob("view_*.jpg"))
            if len(files) > 500:
                cutoff = time.time() - 60
                for old_file in files:
                    if old_file != p and old_file.stat().st_mtime < cutoff:
                        old_file.unlink(missing_ok=True)
        except OSError:
            pass
    return str(p)
