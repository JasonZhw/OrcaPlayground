"""Agent-as-Policy 执行框架：感知 → 决策 → 执行 → 校验 的闭环。

设计思路
--------
大模型是决策大脑，不直接碰底层运动。每个动作都返回结构化的输出，
失败码翻译成中文提示喂回模型，让它据此选择下一步的动作。

每个物体走四个阶段（`execute_tasks` 内有分节横幅）：

  阶段 1  定位与接近
    locate_object    模型看俯视图定位物体（单应矩阵接地）
    approach/descend 先水平对齐、再垂直下探到预抓取点，避免斜向扫碰物体

  阶段 2  抓取
    align_grasp      模型看腕部 + 俯视图，逐轮决策 left/right/forward/backward/grasp
                     （侧握时 forward 是水平前伸，顶握时是竖直下压，同一套循环）
    close            三段式闭合 + 接触确认 → 建立抓持关系
    test_lift        抬 3cm，物体跟着起来且仍有接触，才算夹稳

  阶段 3  搬运
    plan_placement   模型看筐内已有几件，决定这一件放筐里哪个位置
    lift_safe/carry  先抬到筐口上方，再水平搬运（补偿物体相对手腕的偏移）；
                     被挡时让模型看画面决定绕行（优先横向走空位，其次抬高）

  阶段 4  入框
    align_place      几何是唯一放行条件：物体在筐口范围内才允许下放；
                     模型说对齐但几何没过时，按几何误差朝筐心微调
    release          当前位置直接释放（向下的 Z 下放会被筐壁挡住，是多余动作）
    verify_placement 释放后等物体落底，再做视觉 + 几何双重校验

经验库 lessons（不训练模型）
  `agent_out/lessons.json` 累积「失败码 → 成功恢复动作」，
  下次遇到同类失败时把历史上奏效的动作喂进 prompt。

模型裁剪
  `model_trim` 只保留双臂与夹爪，腿/腰/躯干（含其碰撞体）被删除，降低物理开销。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np

from examples.euler.medication_sorting import lessons as lesson_store
from examples.euler.medication_sorting.task import TaskSpec
from examples.euler.medication_sorting.failures import CODE_HINT, SkillResult, classify

class StageFailure(RuntimeError):
    def __init__(self, result):
        super().__init__(result.message)
        self.result = result


def execute_tasks(tools, spec, home_poses, out, *, grasp_builder=None, placement_builder=None, verify=None):
    """跑完整个任务：对每件物体依次执行 定位 → 抓取 → 搬运 → 入框，最后复位。

    这是一条线性的状态机，四个阶段在函数内用横幅标出：

        阶段 1  定位与接近   模型报像素 → 抓取点几何 → 分步靠近
        阶段 2  抓取         对齐 → 闭合 → 接触确认 → 试抬校验
        阶段 3  搬运         计算释放点 → 抬安全高度 → 水平移动
        阶段 4  入框         对齐 → 几何放行 → 释放 → 落地校验

    设计约束：
    - 每次运动都在 `Executor.move` 内校验实际到位姿态，不通过就返回失败，不会"假装到了"；
    - 只有 IK / 路径类失败允许一次分段重试，其余失败直接反馈给模型重新决策；
    - 一旦判定 epblocked，本回合不再发送任何指令（包括释放与复位）；
    - `grasp_builder / placement_builder / verify` 可注入，便于无仿真单元测试。
    """
    if grasp_builder is None or placement_builder is None or verify is None:
        from examples.euler.medication_sorting.geometry import (
            grasp_target, placement_satisfied, placement_targets,
        )
        # placement_satisfied 既作默认 verify，也用作「是否已入筐」的几何判据

        grasp_builder = grasp_builder or grasp_target
        placement_builder = placement_builder or placement_targets
        verify = verify or placement_satisfied

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    keys = spec.keys
    scene = tools.scene
    placed = dict.fromkeys(keys, False)
    backend = getattr(tools, "backend", None)
    report = {
        "status": "running",
        "placed": placed,
        "object": None,
        "stage": "start",
        "events": [],
        # 评测用：记录本轮用的是哪个后端 / 哪个模型，便于事后对比
        "backend": getattr(backend, "name", "unknown"),
        "model": getattr(backend, "model", ""),
        "task": spec.name,
    }

    def record(stage, result=None, **detail):
        report["stage"] = stage
        event = {"object": report["object"], "stage": stage, "time": datetime.now(timezone.utc).isoformat(), **detail}
        if result is not None:
            event.update(ok=result.ok, code=result.code, message=result.message)
        report["events"].append(event)
        temporary = out / "episode_result.json.tmp"
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        temporary.replace(out / "episode_result.json")

    def require(result):
        if not isinstance(result, SkillResult):
            raise StageFailure(SkillResult(False, "unknown", "Tool returned an invalid result"))
        record(report["stage"], result)
        if not result.ok:
            raise StageFailure(result)
        return result

    def check(condition, code, message):
        require(SkillResult(bool(condition), "ok" if condition else code, message))

    def move(arm, position, rotation, stage, *, target=None, allow=False, carried=None):
        position, rotation = np.asarray(position), np.asarray(rotation)
        record(stage, position=position.tolist(), rotation=rotation.tolist())
        # 搬运（carried 非空）用更慢的加减速，避免物体因惯性从夹爪滑落。
        # 0.12/0.06 实测仍会在横移时脱手（药瓶侧握接触面窄），再降一档。
        mv = 0.08 if carried is not None else 0.3
        ma = 0.04 if carried is not None else 0.25
        result = tools.move_to(
            arm,
            *position,
            rotation=rotation,
            stage=stage,
            target=target,
            allow=allow,
            carried=carried,
            max_velocity=mv,
            max_acceleration=ma,
        )
        if result.code in ("ik_no_solution", "plan_collision") and not result.ok:
            record(stage, result)
            # Explicit rotation AND contact permission survive the retry.
            record(stage + "_retry", position=position.tolist(), rotation=rotation.tolist())
            result = tools.step_move_to(
                arm,
                position,
                rotation=rotation,
                stage=stage + "_retry",
                target_key=target,
                allow=allow,
                carried=carried,
                step=0.03,
                max_steps=12,
            )
        require(result)

    def move_home(arm, stage):
        """回家：整条臂回到开局时的关节配置（关节空间插值，不走 IK）。

        Cartesian home 只约束手腕位姿，IK 有多个解（肘部可翻上翻下），
        回去时常常是"手腕对了但肘子朝外"的怪姿态；关节空间则精确还原初始配置。
        """
        tools.trial.go_home(arm, stage)

    def locate(description, stage, *, hint=None, lesson=None):
        record(stage)
        for attempt in range(3):
            obs = tools.observe()
            try:
                xy = tools.point(obs, description, hint=hint, lesson=lesson)
            except TypeError:
                xy = tools.point(obs, description)
            if xy is not None and np.shape(xy) == (2,) and np.isfinite(xy).all():
                record(stage, SkillResult(True, "ok"), xy=list(xy), attempt=attempt + 1)
                print("  [工具] 视觉定位完成", flush=True)
                return np.asarray(xy)
        raise StageFailure(SkillResult(False, "unknown", "No valid visual location after 3 observations"))

    def safe_approach_and_descend(arm, key, gt):
        """先以收拢态水平移到目标上方 -> 张开夹爪 -> 预抓取点 -> 下探抓取点；遇阻做一次安全退让恢复。"""
        tools.trial.sync()
        cur_p, cur_r = scene.end_pose(arm)
        pos_goal = np.asarray(gt["position"], dtype=float).copy()
        app_goal = np.asarray(gt["approach"], dtype=float).copy()
        rot_goal = np.asarray(gt["rotation"], dtype=float)
        opened = False

        for try_idx in range(2):
            suffix = "" if try_idx == 0 else "_backoff"
            try:
                tools.trial.sync()
                cur_p, cur_r = scene.end_pose(arm)
                move(
                    arm,
                    [app_goal[0], app_goal[1], max(float(cur_p[2]), float(app_goal[2]))],
                    cur_r,
                    key + "_approach_xy" + suffix,
                    target=key,
                )
                if not opened:
                    record("open")
                    require(tools.release(arm))
                    opened = True
                move(arm, app_goal, rot_goal, key + "_approach" + suffix, target=key)
                try:
                    move(arm, pos_goal, rot_goal, key + "_descend" + suffix, target=key, allow=True)
                except StageFailure as desc_exc:
                    # 下探末端因提前轻触目标导致 tracking_error 时，若实际高度已接近抓取层且无危险碰撞，
                    # 同步伺服指令到当前实测位姿后直接进入 align_grasp 视觉微调，避免误杀整轮任务。
                    if desc_exc.result.code == "tracking_error":
                        tools.trial.sync()
                        p_now, _ = scene.end_pose(arm)
                        z_gap = abs(float(p_now[2]) - float(pos_goal[2]))
                        q_meas = tools.env.data.qpos.ravel().copy()
                        if z_gap <= 0.065 and scene.collision_free(
                            q_meas, arm, target=key, allow_target_contact=True, penetration_tolerance=0.004
                        ):
                            binding = scene.arms[arm]
                            cmd_ids = [tools.env.joint_names.index(n) for n in binding.joint_names]
                            tools.env.command[cmd_ids] = q_meas[binding.qpos_ids]
                            print(
                                f"  [执行] descend 提前轻触（高度差 {z_gap*100:.1f}cm）→ 同步当前位姿进入微调",
                                flush=True,
                            )
                            record("descend_contact_recover", z_gap=round(z_gap, 4))
                            return pos_goal
                    raise
                return pos_goal
            except StageFailure as exc:
                if try_idx > 0 or exc.result.code not in ("ik_no_solution", "plan_collision", "tracking_error"):
                    raise
                # 第一次接近/下探被邻近物体或筐壁卡住：向安全空旷方向微退 3cm 再试一次
                if arm == "left":
                    # 左臂侧握：向 +y（机器人方向）退 3cm，同时若 x 过于靠近紫筐(>0.64)或右区(<0.52)向中间收敛
                    shift_x = -0.025 if pos_goal[0] > 0.64 else (0.025 if pos_goal[0] < 0.52 else 0.0)
                    backoff = np.array([shift_x, 0.03, 0.01], dtype=float)
                else:
                    # 右臂顶握：略抬高 2cm 并向目标真值附近收敛 2cm，避开邻盒擦碰
                    op, _ = scene.body_pose(key)
                    corr_xy = np.clip(op[:2] - pos_goal[:2], -0.025, 0.025)
                    backoff = np.array([corr_xy[0], corr_xy[1], 0.02], dtype=float)
                pos_goal = pos_goal + backoff
                app_goal = app_goal + backoff
                print(
                    f"  [执行] 接近受阻（{exc.result.code}）→ 安全退让 "
                    f"({backoff[0]*100:+.1f}, {backoff[1]*100:+.1f}, {backoff[2]*100:+.1f})cm 重试",
                    flush=True,
                )
                record("approach_backoff_retry", code=exc.result.code, backoff=backoff.tolist())
        return pos_goal

    def build_sensor_hint(arm, key):
        """生成给大模型看的简明实时几何辅助读数（不替代决策，避免盲猜与左右震荡）。"""
        parts = []
        off = tools.lateral_offset(arm, key)
        if off is not None:
            dx = float(off[0])
            dy = float(off[1]) if arm == "right" else 0.0
            lat = float(np.hypot(dx, dy))
            if lat <= 0.012:
                parts.append("横向已对准居中（无需 left/right）")
            else:
                side = "偏左(建议 left)" if dx > 0 else "偏右(建议 right)"
                parts.append(f"横向偏差约 {lat*100:.1f}cm（目标{side}）")
        gap = tools.fingertip_gap(arm, key)
        if gap is not None:
            if gap <= 0.015:
                parts.append(f"接近深度已到位（余量 {gap*100:.1f}cm，横向居中即可 grasp）")
            else:
                parts.append(f"沿接近方向还差约 {gap*100:.1f}cm（需 forward）")
        return "；".join(parts) if parts else None

    lessons_path = out.parent / "lessons.json"
    lessons_data = {}
    try:
        lessons_data = lesson_store.sync_from_runs(out.parent, exclude_run=out.name, lessons_path=lessons_path)
    except Exception:
        lessons_data = {}

    try:
        record("start")
        if not keys or len(set(keys)) != len(keys) or any(k not in spec.objects for k in keys):
            raise StageFailure(SkillResult(False, "unknown", "Expected a nonempty set of known task objects"))
        pm_banner = lesson_store.format_postmortem_banner(lessons_data)
        if pm_banner:
            print(f"\n  📚 [跨轮复盘] {pm_banner}", flush=True)
            record("postmortem_loaded", summary=pm_banner)
        # 开局：大模型观察场景，说出看到什么、打算怎么做
        print("\n  🔭 观察场景 → 决定任务", flush=True)
        try:
            try:
                observed = tools.survey_scene(tools.observe(), keys=keys, lesson=pm_banner or None)
            except TypeError:
                observed = tools.survey_scene(tools.observe(), keys=keys)
            _seen, _plan = observed[0], observed[1]
            _order = observed[2] if len(observed) > 2 else None
            print(f"  [推理] {_seen}", flush=True)
            print(f"  [执行] {_plan}", flush=True)
            # 顺序只作建议：必须是合法排列，且同一条手臂上"先近后远"，才采纳。
            if _order and len(_order) == len(keys) and set(_order) == set(keys):
                if _order_feasible(spec, scene, _order):
                    keys = tuple(_order)
                    placed.clear()
                    placed.update({k: False for k in keys})
                    print(f"  [执行] 按模型建议排序：{' → '.join(keys)}", flush=True)
                else:
                    print("  [执行] 模型建议的顺序会让远处物体先抓（近处还挡着），按配置顺序处理", flush=True)
            elif _order:
                print(f"  [警告] 模型给的顺序不是合法排列，按配置顺序处理：{_order}", flush=True)
        except Exception as _exc:  # noqa: BLE001
            print(f"  ⚠️  开局观察失败：{_exc}", flush=True)

        # ==================================================================
        # 阶段 1  定位与接近：模型报像素 → 身份校验 → 抓取点几何 → 分步靠近
        # ==================================================================
        for key in keys:
            report["object"] = key
            arm = spec.objects[key].arm
            bin_key = spec.objects[key].dest
            print(
                f"\n  🎯 {spec.objects[key].desc} → {spec.bins[bin_key]}（{arm}臂{'侧握' if arm == 'left' else '顶握'}）",
                flush=True,
            )
            loc_lesson = lesson_store.get_stage_lesson(key, "locate", data=lessons_data)
            xy = locate(spec.objects[key].desc, "locate_object", lesson=loc_lesson or None)
            # 双臂统一身份校验：左臂药瓶过去无校验，有 35% 概率指偏到相邻药瓶或右侧药盒引发连锁碰撞。
            try:
                verdict = tools.validate_pick_point(key, xy, placed=placed)
            except TypeError:
                verdict = tools.validate_pick_point(key, xy)
            for retry in range(3):
                if verdict.ok:
                    break
                corr_hint = verdict.detail.get("hint") if isinstance(verdict.detail, dict) else verdict.message
                print(f"  [执行] 指点偏离目标（第 {retry + 1}/3 次：{verdict.message}）→ 带纠偏重新定位", flush=True)
                record("relocate", message=f"pick point missed target; retry {retry + 1}", hint=corr_hint)
                xy = locate(
                    spec.objects[key].desc,
                    "locate_object",
                    hint=corr_hint,
                    lesson=loc_lesson or None,
                )
                try:
                    verdict = tools.validate_pick_point(key, xy, placed=placed)
                except TypeError:
                    verdict = tools.validate_pick_point(key, xy)
            require(verdict)

            tools.trial.sync()
            record("build_grasp")
            gt = grasp_builder(scene, arm, key, center_xy=xy)
            app_lesson = lesson_store.get_stage_lesson(key, "approach", data=lessons_data)
            try:
                obj_xyz = getattr(tools, "last_point_3d", None)
                if obj_xyz is None:
                    obj_p, _ = scene.body_pose(key)
                    obj_xyz = np.asarray(obj_p, dtype=float)
                try:
                    decision = tools.decide_approach(
                        arm, spec.objects[key].desc, obj_xyz, tools.observe(), lesson=app_lesson or None
                    )
                except TypeError:
                    decision = tools.decide_approach(arm, spec.objects[key].desc, obj_xyz, tools.observe())
                if decision is not None:
                    (dxx, dyy, dzz), why = decision
                    if abs(dxx) + abs(dyy) + abs(dzz) > 0.005:
                        offset = np.array([dxx, dyy, dzz], dtype=float)
                        gt["position"] = np.asarray(gt["position"], dtype=float) + offset
                        gt["approach"] = np.asarray(gt["approach"], dtype=float) + offset
                        print(
                            f"  [推理] 模型调整抓取起始点：偏移 ({dxx*100:+.0f}, {dyy*100:+.0f}, {dzz*100:+.0f})cm — {why}",
                            flush=True,
                        )
                        record("approach_offset", offset=offset.tolist(), reason=why)
            except Exception:
                pass
            obj_xy = np.asarray(xy, dtype=float)
            grip_xy = np.asarray(gt["position"][:2], dtype=float)
            gap_cm = float(np.linalg.norm(grip_xy - obj_xy)) * 100.0
            lift_cm = (float(gt["approach"][2]) - float(gt["position"][2])) * 100.0
            grip_mode = "侧握（水平前伸）" if arm == "left" else "顶握（竖直下压）"
            offset_dir = "正后方" if arm == "left" else "正上方"
            print(
                f"  [推理] {grip_mode}，抓取点取{offset_dir} "
                f"{gap_cm:.0f}cm，预备点比抓取点再高 {lift_cm:.0f}cm；接近方式=先张爪、水平对齐、再垂直下压",
                flush=True,
            )
            gt["position"] = safe_approach_and_descend(arm, key, gt)

            carried = None
            skipped = False
            direction = {
                "left": (1, 0, 0),
                "right": (-1, 0, 0),
                "forward": (0, -1, 0) if arm == "left" else (0, 0, -1),
                "backward": (0, 1, 0) if arm == "left" else (0, 0, 1),
                "retreat": (0, 1, 0) if arm == "left" else (0, 0, 1),
            }
            grasp_hint = None
            failure_code = None  # 最近一次失败码：用于经验库「失败->成功恢复动作」

        # ==================================================================
        # 阶段 2  抓取：对齐 → 闭合 → 接触确认 → 试抬校验（含三轮有界重抓）
        # ==================================================================
            for regrasp in range(3):
                grasp_history: list[str] = []
                unknown_retries = 0
                attempt = 0
                while attempt < 6:
                    record("align_grasp", regrasp=regrasp + 1, attempt=attempt + 1)
                    cur_lesson = lesson_store.suggest(
                        failure_code, arm=arm, object_key=key, stage="align_grasp", path=lessons_path
                    )
                    s_hint = build_sensor_hint(arm, key)
                    try:
                        action, reason, seen, distance = tools.decide_grasp_action(
                            arm,
                            spec.objects[key].desc,
                            tools.observe(),
                            hint=grasp_hint,
                            lesson=cur_lesson or None,
                            history=grasp_history,
                            sensor_hint=s_hint,
                        )
                    except TypeError:
                        action, reason, seen, distance = tools.decide_grasp_action(
                            arm,
                            spec.objects[key].desc,
                            tools.observe(),
                            hint=grasp_hint,
                            lesson=cur_lesson or None,
                        )
                    record("align_grasp", action=action, reason=reason, seen=seen)
                    print(f"  [推理] {seen or '（模型未描述）'}", flush=True)
                    print(f"  [执行] {action}{(' — ' + reason) if reason else ''}", flush=True)
                    if action == "skip":
                        skipped = True
                        break
                    if action not in (*direction, "grasp"):
                        # 模型输出被截断或格式非法时，给最多 2 次不扣步数的格式重试机会，避免白烧对齐预算
                        grasp_hint = (
                            "上一次输出无法解析。请不要长篇推理，直接只输出一行 JSON，"
                            "action 必须是 grasp/left/right/forward/backward 之一。"
                        )
                        print(f"  [执行] 输出无法解析（{action}）→ 重新判断", flush=True)
                        unknown_retries += 1
                        if unknown_retries > 2:
                            attempt += 1
                        continue

                    attempt += 1
                    if action in direction:
                        check(np.isfinite(distance) and distance >= 0, "unknown", "Invalid adjustment distance")
                        if action in ("left", "right"):
                            off = tools.lateral_offset(arm, key)
                            if off is not None:
                                dx = float(off[0])
                                dy = float(off[1]) if arm == "right" else 0.0
                                if float(np.hypot(dx, dy)) > 0.010:
                                    step_x = float(min(max(dx, -0.04), 0.04))
                                    step_y = float(min(max(dy, -0.04), 0.04))
                                    print(
                                        f"  [执行] 实测横向偏移 ({dx*100:+.1f}, {dy*100:+.1f})cm -> 精确对齐",
                                        flush=True,
                                    )
                                    record("lateral_snap", delta=[step_x, step_y, 0.0])
                                    tools.trial.sync()
                                    moved = tools.micro_adjust(arm, dx=step_x, dy=step_y, dz=0.0, target=key)
                                    record("adjust_grasp", moved)
                                    if moved.ok:
                                        if failure_code:
                                            lesson_store.record(
                                                failure_code, action, worked=True,
                                                arm=arm, object_key=key, stage="align_grasp", path=lessons_path,
                                            )
                                            failure_code = None
                                        grasp_hint = None
                                        grasp_history.append(f"横向对齐({dx*100:+.1f}cm)✓")
                                        continue
                                    # 横向移动本身碰撞/无解：绝不盲目覆盖为 forward 往前硬怼，而是明确反馈模型
                                    if failure_code:
                                        lesson_store.record(
                                            failure_code, action, worked=False,
                                            arm=arm, object_key=key, stage="align_grasp", path=lessons_path,
                                        )
                                    failure_code = moved.code
                                    grasp_hint = (
                                        f"横向微调受限（{moved.code}），请改试 forward 靠近物体或直接 grasp。"
                                    )
                                    grasp_history.append(f"{action}✗({moved.code})")
                                    continue
                                # 横向其实已经在 1cm 内居中：若深度也已到位直接转 grasp，否则推进 forward
                                gap_now = tools.fingertip_gap(arm, key)
                                if gap_now is not None and gap_now <= 0.015:
                                    print("  [执行] 横向与深度均已到位 → 直接切换 grasp", flush=True)
                                    action = "grasp"
                                else:
                                    print("  [执行] 横向已居中 → 自动转为 forward 推进深度", flush=True)
                                    action = "forward"
                                    distance = 0.03

                    if action in direction:
                        if action == "forward":
                            gap = tools.fingertip_gap(arm, key)
                            if gap is not None:
                                if gap <= 0.008 and tools.check_contact(arm, key):
                                    # 指尖已贴住物体且深度足够，不再继续往前硬顶引发碰撞，直接转为 grasp
                                    action = "grasp"
                                else:
                                    step = float(min(max(gap, 0.015), 0.06))
                            elif arm == "left":
                                step = 0.05
                            else:
                                step = min(max(distance if distance > 0 else 0.05, 0.02), 0.06)
                            delta = np.asarray(direction["forward"]) * step if action == "forward" else None
                        else:
                            step = min(max(distance, 0.02), 0.04) if distance > 0 else 0.03
                            delta = np.asarray(direction[action]) * step

                        if action in direction and delta is not None:
                            record("adjust_grasp", delta=delta.tolist())
                            tools.trial.sync()
                            print(f"  [工具] micro_adjust({action} {step * 100:.1f}cm)", flush=True)
                            moved = tools.micro_adjust(arm, dx=delta[0], dy=delta[1], dz=delta[2], target=key)
                            record(report["stage"], moved)
                            if not moved.ok:
                                if failure_code:
                                    lesson_store.record(
                                        failure_code, action, worked=False,
                                        arm=arm, object_key=key, stage="align_grasp", path=lessons_path,
                                    )
                                failure_code = moved.code
                                grasp_history.append(f"{action}✗({moved.code})")
                                if action == "forward" and arm == "right":
                                    grasp_hint = (
                                        "已经降到能到达的最深位置（再下降超出关节极限），"
                                        "不要再选 forward，请直接选 grasp 闭合夹取。"
                                    )
                                elif action == "forward":
                                    grasp_hint = (
                                        f"forward 前伸已达极限（{moved.code}），若物体已在两指之间请直接选 grasp；"
                                        "若偏在一侧请先微调或后退。"
                                    )
                                else:
                                    grasp_hint = (
                                        f"{action} 微调失败（{moved.code}: 到手臂极限或碰到邻物），"
                                        "不要再沿该方向硬走，请改判 grasp 或换方向。"
                                    )
                                print(f"  [工具] micro_adjust({action}) ✗ {moved.code} → 反馈大模型重新规划", flush=True)
                                continue
                            if failure_code:
                                lesson_store.record(
                                    failure_code, action, worked=True,
                                    arm=arm, object_key=key, stage="align_grasp", path=lessons_path,
                                )
                                failure_code = None
                            grasp_hint = None
                            sc = moved.detail.get("scaled", 1.0) if isinstance(moved.detail, dict) else 1.0
                            grasp_history.append(f"{action}({step * sc * 100:.1f}cm)✓")
                            continue

                    check(action == "grasp", "unknown", "Grasp perception is unknown; no closure authorized")
                    record("close")
                    result = tools.grasp_preset(arm, key)
                    record(report["stage"], result)
                    if not result.ok:
                        if failure_code:
                            lesson_store.record(
                                failure_code, "grasp", worked=False,
                                arm=arm, object_key=key, stage="align_grasp", path=lessons_path,
                            )
                        failure_code = result.code
                        grasp_history.append("grasp✗(未接触)")
                        grasp_hint = "上次闭合夹爪没有碰到物体（距离还不够或偏离），请先 forward 靠近或横向对准后再抓。"
                        print(f"  [工具] grasp_preset ✗ {result.message} → 张开重试", flush=True)
                        record("reopen")
                        require(tools.release(arm))
                        continue
                    if failure_code:
                        lesson_store.record(
                            failure_code, "grasp", worked=True,
                            arm=arm, object_key=key, stage="align_grasp", path=lessons_path,
                        )
                        failure_code = None
                    carried = result.detail.get("carried")
                    break

                if skipped:
                    break
                if carried is None:
                    # 本轮 6 步微调结束尚未主动闭合 → 先在当前最深位置强制尝试闭合一次（并通过后续试抬校验）
                    print("  [执行] 本轮对齐步数用完但尚未闭合 -> 尝试闭合夹取", flush=True)
                    record("close_forced")
                    forced = tools.grasp_preset(arm, key)
                    record("close_forced", forced)
                    if forced.ok:
                        carried = forced.detail.get("carried")
                    else:
                        require(tools.release(arm))
                        failure_code = forced.code
                        grasp_hint = "上一轮微调后仍未夹到物体，已回到预抓取点重来：请先确认横向居中，再果断 forward 靠近抓取。"
                        if regrasp < 2:
                            print(f"  [执行] 第 {regrasp + 1}/3 轮未夹到 → 退回预抓取点进入下一轮重抓", flush=True)
                            move(arm, gt["position"], gt["rotation"], key + f"_regrasp_{regrasp + 1}", target=key, allow=True)
                        continue

                # 试抬验证：接触到物体不代表夹稳，抬一下看物体是否跟着。
                tools.trial.sync()
                initial_z = float(scene.body_pose(key)[0][2])
                p, rotation = scene.end_pose(arm)
                move(arm, p + [0, 0, 0.03], rotation, key + "_test_lift", carried=carried)
                record("verify_grasp")
                if tools.check_grasp(key, initial_z, rise=0.02) and tools.check_contact(arm, key):
                    break
                # 试抬失败：张开、反馈、回预抓取点重抓
                record("verify_grasp", SkillResult(False, "lost_grasp", "Object did not follow the test lift"))
                require(tools.release(arm))
                failure_code = "lost_grasp"
                grasp_hint = CODE_HINT["lost_grasp"] + "，说明夹得太浅或偏边，请再 forward 深入一点再闭合。"
                carried = None
                if regrasp < 2:
                    move(arm, gt["position"], gt["rotation"], key + "_regrasp", target=key, allow=True)
            if skipped:
                move_home(arm, key + "_home")
                record("skipped")
                continue
            check(carried is not None, "lost_grasp", "Grasp budget exhausted after regrasp attempts")

            # 已夹住 → 切换到入框状态
            print("  [执行] 夹持确认通过 → 切换入框状态", flush=True)
            # 确认模型此刻还能看见筐（找不到会抛 StageFailure）；落点坐标用仿真真值更准
            locate(spec.bins[bin_key], "locate_bin")
            tools.trial.sync()

        # ==================================================================
        # 阶段 3  搬运：计算释放点 → 抬安全高度 → 水平移动（被挡则由模型决定绕行）
        # ==================================================================
            record("build_placement")
            p, rotation = scene.end_pose(arm)
            # 夹住物品后手腕朝向锁定 = 抓取时的朝向，搬运全程不转（否则手腕晃动很别扭）
            rotation = np.asarray(gt["rotation"], dtype=float)
            targets = placement_builder(scene, key, carried, rotation, bin_key)
            # XY 目标 = 筐中心 减去「物体相对手腕的偏移」，让【物体】而不是手腕对准筐口。
            # 侧握时物体挂在手腕旁 20cm，直接用手腕对准会让物体偏出筐口。
            bin_p = scene.body_pose(bin_key)[0]
            obj_offset = np.asarray(rotation) @ np.asarray(carried.local_position)
            # 投放位置交给大模型决定：看筐里已经有什么、这件该放哪
            plan_ok, pdx, pdy, pseen = tools.plan_placement(
                arm, spec.objects[key].desc, spec.bins[bin_key], tools.observe())
            print(f"  [推理] {pseen or '（模型未描述）'}", flush=True)
            # 大模型的投放偏移限制在筐内靠机械臂内侧的可达安全区：
            # 实测右筐中心 x=0.173，若再往外偏(-1.5cm -> x=0.156)在安全高度 z>5.0m 时会差 1.5cm 超出右臂展；
            # 限制在内半侧（右筐 +0.5~+5cm，左筐 -5~-0.5cm）既完全在筐口内，又留足机械臂工作空间余量。
            if arm == "right":
                pdx = float(np.clip(pdx, 0.005, 0.050))
                pdy = float(np.clip(pdy, -0.04, 0.04))
            else:
                # 左筐中心 x=0.819，实测 x=0.77~0.87 全域左臂均可达；放开正半侧(+5.5cm)使两只药瓶可左右分槽放置
                pdx = float(np.clip(pdx, -0.045, 0.055))
                pdy = float(np.clip(pdy - 0.015 if abs(pdy) < 0.01 else pdy, -0.045, 0.025))
            object_xy = np.array([bin_p[0] + pdx, bin_p[1] + pdy])
            # 若同一筐内已有放好的物体，检查落点间距：不足 6.5cm 时自动挪向筐内空着的一侧，避免直接砸在直立瓶盖上
            same_bin_placed = [
                other_k for other_k, done_flag in placed.items()
                if done_flag and other_k != key and spec.objects[other_k].dest == bin_key
            ]
            for other_k in same_bin_placed:
                try:
                    other_xy = np.asarray(scene.body_pose(other_k)[0][:2], dtype=float)
                    if float(np.linalg.norm(object_xy - other_xy)) < 0.055:
                        if arm == "left":
                            # 左筐沿 x 宽 25cm：另一件偏右(<=bin_x)则本件放左半侧(+0.045)，反之放右半侧(-0.035)
                            alt_dx = 0.045 if other_xy[0] <= float(bin_p[0]) else -0.035
                            object_xy[0] = float(bin_p[0]) + alt_dx
                        else:
                            # 右筐长轴在 x（25cm）、窄轴在 y（16cm，与药盒 15cm 长边同向，y 必须居中不能偏）：
                            # 两只薄药盒沿 x 在右臂可达带 [bin_x+0.005, bin_x+0.060] 内左右并排错开！
                            alt_dx = 0.058 if other_xy[0] <= float(bin_p[0]) + 0.030 else 0.005
                            object_xy[0] = float(bin_p[0]) + alt_dx
                            object_xy[1] = float(bin_p[1])
                        print(
                            f"  [执行] 避让筐内已有 {other_k} → 落点自动错开至空侧 ({object_xy[0]:.3f}, {object_xy[1]:.3f})",
                            flush=True,
                        )
                except Exception:
                    pass
            hand_xy = object_xy - obj_offset[:2]
            # 安全搬运高度：仅抬到物体底面高出筐沿 2.2cm 即可（去掉原先 targets["above"] 叠加的 +9cm 过高悬停）。
            rim_safe_z = float(targets["release"][2] + 0.08)
            try:
                from examples.euler.medication_sorting.scene import vertices as _scene_vertices

                tools.trial.sync()
                rim_z = float(_scene_vertices(scene, bin_key)[:, 2].max())
                obj_min_z = float(_scene_vertices(scene, key)[:, 2].min())
                need_rise = max(0.0, (rim_z + 0.022) - obj_min_z)
                rim_safe_z = float(p[2]) + need_rise
            except Exception:
                pass
            above = np.array([hand_xy[0], hand_xy[1], rim_safe_z])
            safe = max(float(p[2]), float(above[2]))
            # 只在开始时抬一次安全高度；之后的重试都是"从当前位置再抬高"，不回原位
            move(arm, [p[0], p[1], safe], rotation, key + "_lift_safe", carried=carried)
            check(tools.check_contact(arm, key), "lost_grasp", "Contact lost after lift")
            carry_hint = None
            landed_on_drop = False  # 搬运途中脱手、但正好掉进筐里
            for carry_try in range(6):
                carry_stage = key + ("_carry" if carry_try == 0 else f"_carry_{carry_try}")
                try:
                    move(arm, [above[0], above[1], safe], rotation, carry_stage, carried=carried)
                    if not tools.check_contact(arm, key):
                        # 途中脱手：任务目标是"物体进筐"，不是"物体一直没脱手"。
                        # 先让它落稳，再按几何判断——正好掉进筐里就算完成，掉在外面才算失败。
                        tools.trial.hold(200, "settle_after_drop")
                        tools.trial.sync()
                        if verify(scene, key, bin_key):
                            print("  [执行] 途中脱手，但物体落进筐内 -> 视为已放置", flush=True)
                            record("dropped_into_bin", message="lost grip during transport but landed in bin")
                            landed_on_drop = True
                            break
                        raise StageFailure(SkillResult(False, "lost_grasp", "Contact lost during transport"))
                    break
                except StageFailure as exc:
                    # 搬不进去时先问一个更基本的问题：现在其实已经能放了吗？
                    if tools.check_contact(arm, key) and tools.release_ready(key, bin_key):
                        print("  [执行] 物体已在筐口范围内 -> 跳过绕行，直接进入放置", flush=True)
                        record("carry_ready", message="already releasable; skip detour")
                        break
                    blocked = exc.result.code in ("ik_no_solution", "plan_collision")
                    if not blocked or carry_try >= 5:
                        raise
                    # 交给大模型看画面决定怎么绕：优先从空着的一侧横移，其次才抬高
                    carry_lesson = lesson_store.get_stage_lesson(key, "carry", data=lessons_data)
                    merged_carry_hint = "；".join(
                        p_str for p_str in (carry_hint or exc.result.code, carry_lesson) if p_str
                    )
                    recovery = tools.decide_carry_recovery(
                        arm,
                        spec.objects[key].desc,
                        spec.bins[bin_key],
                        tools.observe(),
                        hint=merged_carry_hint,
                    )
                    raise_cm, lateral_cm, why = recovery[0], recovery[1], recovery[2]
                    can_release = bool(recovery[3]) if len(recovery) > 3 else False
                    print(f"  [推理] 搬运被挡，模型决定：{why or '（模型未说明）'}", flush=True)
                    if can_release:
                        if tools.release_ready(key, bin_key):
                            print("  [执行] 模型与几何均确认已在筐口上方 -> 跳过绕行，直接进入放置", flush=True)
                            record("carry_ready", message="model and geometry confirm above bin; skip detour")
                            break
                        # 俯视图透视常让紧贴筐外壁的物体看起来"已在筐口上方"，此时不能提前跳出，
                        # 自动抬高 4cm 越过筐沿并向筐心收敛再试！
                        print("  [执行] 模型误判已在筐口上方（实际仍在筐沿外侧）→ 自动抬高 4cm 越过筐壁继续搬运", flush=True)
                        raise_cm = max(raise_cm, 4.0)
                    if abs(lateral_cm) > 0.1:
                        above = above + np.array([lateral_cm / 100.0, 0.0, 0.0])
                    if raise_cm > 0.1:
                        tools.trial.sync()
                        p_now, r_now = scene.end_pose(arm)
                        new_z = float(p_now[2]) + raise_cm / 100.0
                        move(arm, [p_now[0], p_now[1], new_z], r_now, key + f"_raise_{carry_try}", carried=carried)
                        safe = new_z
                    print(
                        f"  [工具] carry ✗ → 抬高 {raise_cm:.0f}cm、横移 {lateral_cm:+.0f}cm 后重试",
                        flush=True,
                    )
                    carry_hint = (
                        f"上一轮已尝试：抬高 {raise_cm:.0f}cm、横移 {lateral_cm:+.0f}cm，仍然过不去。"
                        "这次请换一个不同的绕法（更大的横移、换另一侧、或抬更高），不要重复同样的参数。"
                    )
                    record(
                        "carry_recovery",
                        message=f"Carry blocked; raise {raise_cm:.0f}cm lateral {lateral_cm:+.0f}cm",
                        raise_cm=raise_cm,
                        lateral_cm=lateral_cm,
                    )

            if landed_on_drop:
                placed[key] = True
                if hasattr(scene, "binned_body_ids"):
                    scene.binned_body_ids.add(scene.body_id(key))
                try:
                    move_home(arm, key + "_home")
                except (StageFailure, RuntimeError):
                    print("  [工具] 回家被挡（已记录），继续下一件", flush=True)
                continue

            place_hint = None
            for attempt in range(6):
                record("align_place", attempt=attempt + 1)
                if tools.release_ready(key, bin_key):
                    print("  [执行] 几何检查通过（物体已在筐口范围）→ 可以下放", flush=True)
                    break
                default_place_hint = "几何检查显示物体还不在筐口范围内（可能偏在一侧），请据此给出该往哪移。" if attempt > 0 else None
                action, reason, seen, distance = tools.decide_place_action(
                    arm,
                    spec.objects[key].desc,
                    spec.bins[bin_key],
                    tools.observe(),
                    hint=place_hint or default_place_hint,
                )
                record("align_place", action=action, reason=reason, seen=seen)
                print(f"  [推理] {seen or '（模型未描述）'}", flush=True)
                print(f"  [执行] {action}{(' — ' + reason) if reason else ''}", flush=True)
                if action == "aligned":
                    tools.trial.sync()
                    obj_now, _ = scene.body_pose(key)
                    err = np.asarray(bin_p[:2], dtype=float) - np.asarray(obj_now[:2], dtype=float)
                    step = np.clip(err, -0.02, 0.02)
                    if float(np.linalg.norm(step)) < 0.003:
                        step = np.array([0.0, 0.0])
                    print("  [执行] 模型认为已对齐，但几何未通过 → 朝筐心微调", flush=True)
                    nudged = tools.micro_adjust(arm, dx=step[0], dy=step[1], dz=0.0, carried=carried)
                    record("align_place_nudge", nudged)
                    if not nudged.ok:
                        print(f"  [执行] 微调无解（{nudged.code}）→ 尝试抬高 3cm 越过筐沿再朝筐心微调", flush=True)
                        lifted = tools.micro_adjust(arm, dx=step[0], dy=step[1], dz=0.03, carried=carried)
                        record("align_place_lift_nudge", lifted)
                        if not lifted.ok:
                            break
                    continue
                directions = {"left": (1, 0, 0), "right": (-1, 0, 0), "forward": (0, -1, 0), "backward": (0, 1, 0)}
                if action not in directions:
                    place_hint = "上一次输出无法解析，请只输出 JSON，action 必须是 aligned/left/right/forward/backward 之一。"
                    continue
                check(np.isfinite(distance) and distance >= 0, "unknown", "Invalid adjustment distance")
                delta = np.asarray(directions[action]) * min(0.025, distance if distance > 0 else 0.02)
                record("adjust_place", delta=delta.tolist())
                print(f"  [工具] micro_adjust({action} {np.linalg.norm(delta) * 100:.1f}cm)", flush=True)
                moved_place = tools.micro_adjust(arm, dx=delta[0], dy=delta[1], dz=delta[2], carried=carried)
                record("adjust_place", moved_place)
                if not moved_place.ok:
                    # 放置微调若擦碰筐沿，不直接终止整轮：自动边抬高 3cm 边平推越过筐壁，或反馈下一轮重试
                    print(f"  [工具] adjust_place({action}) ✗ {moved_place.code} → 尝试抬高 3cm 越过筐壁推进", flush=True)
                    lifted_place = tools.micro_adjust(arm, dx=delta[0], dy=delta[1], dz=0.03, carried=carried)
                    record("adjust_place_lift", lifted_place)
                    if not lifted_place.ok:
                        place_hint = f"往 {action} 方向直接平移受阻（{moved_place.code}），请换方向或检查是否被筐沿挡住。"
                        continue
                place_hint = None
            else:
                raise StageFailure(SkillResult(False, "missed_bin", "Alignment budget exhausted; release blocked"))

            # 接触检查放在【下放之前】：下放到筐底后物体被地面托住，手指接触自然松开，
            # 那不是掉，是正常落底。所以先确认「下放前还抓着」。
            check(tools.check_contact(arm, key), "lost_grasp", "Contact lost before lowering")
            tools.trial.sync()
            check(
                tools.release_ready(key, bin_key), "missed_bin", "Actual object geometry is outside the release region"
            )
            # 确认物体已在筐口正上方后，执行贴近筐底的平稳垂直下探（消除高空抛落翻倒/弹跳）
            if hasattr(tools, "lower_for_release"):
                lowered = tools.lower_for_release(arm, key, bin_key, carried, rotation)
                dz_m = float(lowered.detail.get("lowered_m", 0.0)) if isinstance(lowered.detail, dict) else 0.0
                if dz_m >= 0.01:
                    print(f"  [执行] 释放前平稳下探 {dz_m * 100:.1f}cm → 贴近筐底轻放", flush=True)
                    record("lower_for_release", lowered_m=round(dz_m, 4))
            tools.trial.sync()
            p, rotation = scene.end_pose(arm)
            obj_p, _ = scene.body_pose(key)
            ready = tools.release_ready(key, bin_key)
            print(f"  [执行] 释放前几何检查：{'通过' if ready else '未通过'}", flush=True)
            record("verify_release", object_position=obj_p.tolist(), hand_position=p.tolist())
            check(
                ready, "missed_bin", "Actual object geometry is outside the release region"
            )

        # ==================================================================
        # 阶段 4  入框：对齐 → 几何放行 → 释放 → 落地校验
        # ==================================================================
            record("release")
            require(tools.release(arm))
            # 释放后让物体自由落进筐里再检查：不 step 的话它会停在释放高度，
            # 几何检查会误判成"还在筐口上方、没进筐"（实际只是还没掉下去）。
            tools.trial.hold(200, "settle_after_release")
            tools.trial.sync()
            record("verify_placement")
            visual, description = tools.judge(tools.observe(), f"{spec.objects[key].desc}是否已放进{spec.bins[bin_key]}？")
            tools.trial.sync()
            # 几何是唯一硬判据：物体的真实位姿在仿真里，不会被筐壁挡住视线。
            # 视觉只作参考——筐壁常常正好挡住刚落进去的物体，模型只能答"没看到"。
            geo_ok = bool(verify(scene, key, bin_key))
            if not geo_ok:
                raise StageFailure(
                    SkillResult(
                        False,
                        "missed_bin",
                        f"Placement not confirmed by geometry (vision={visual}); {description}",
                    )
                )
            if visual is not True:
                print("  [执行] 视觉没确认（框内可能被筐壁挡住），几何判定已在框内 -> 记为成功", flush=True)
                record("verify_vision_unclear", message=str(description)[:160])
            placed[key] = True
            if hasattr(scene, "binned_body_ids"):
                scene.binned_body_ids.add(scene.body_id(key))
            # 回家：整条臂回开局关节配置。关节空间直接回如果被挡（手臂在筐上方，
            # 回家路径可能擦到筐），先原地抬高到安全高度，再回，不因此终止整个任务。
            try:
                move_home(arm, key + "_home")
            except (StageFailure, RuntimeError):
                tools.trial.sync()
                p_now, r_now = scene.end_pose(arm)
                record("home_raise", message="Direct home blocked; raise then retry")
                print("  [工具] home ✗ 被挡 → 先抬高再回家", flush=True)
                move(
                    arm,
                    [p_now[0], p_now[1], float(p_now[2]) + 0.10],
                    r_now,
                    key + "_home_lift",
                )
                move_home(arm, key + "_home_retry")

        record("verify_all")
        tools.trial.sync()
        for key in keys:
            placed[key] = bool(placed[key] and verify(scene, key, spec.objects[key].dest))
        report["status"] = "complete" if all(placed.values()) else "incomplete"
        record("finished")
        try:
            lesson_store.ingest_run(out)
        except Exception:
            pass
        return report["status"] == "complete"
    except Exception as exc:
        result = exc.result if isinstance(exc, StageFailure) else SkillResult(False, classify(exc), str(exc))
        report["status"] = "blocked"
        record(report["stage"], result)
        try:
            lesson_store.ingest_run(out)
        except Exception:
            pass
        print(f"停止于 {report['object']}/{report['stage']}: [{result.code}] {result.message}", flush=True)
        return False


def _order_feasible(spec, scene, order):
    """校验处理顺序是否"同一条手臂上先近后远"。

    远处物体先抓时，近处物体还挡在路上，IK 常常只能找到碰撞解，
    表现为 `ik_no_solution ... best position error 0`（位置够了但解被拒）。
    这个规则比模型看图判断更可靠，所以模型的顺序必须过这一关。
    """
    for arm in ("left", "right"):
        on_arm = [k for k in order if spec.objects[k].arm == arm]
        if len(on_arm) < 2:
            continue
        hand, _ = scene.end_pose(arm)
        dist = {}
        for k in on_arm:
            obj, _ = scene.body_pose(k)
            dist[k] = float(((obj[0] - hand[0]) ** 2 + (obj[1] - hand[1]) ** 2) ** 0.5)
        for near, far in zip(on_arm, on_arm[1:], strict=False):
            if dist[near] > dist[far] + 0.02:  # 2cm 容差
                return False
    return True


def _open_scene(args):
    """打开仿真、加载场景模型，返回 (loop, channel, bridge, env, scene, work)。调用方负责关闭。"""
    import asyncio
    import grpc
    from orca_gym.core.euler.orca_studio_bridge import OrcaStudioBridge
    from orca_gym.protos.mjc_message_pb2_grpc import GrpcServiceStub

    from examples.euler.medication_sorting.execution import SortingEnv
    from examples.euler.medication_sorting.scene import Scene, prepare_model

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    channel = grpc.aio.insecure_channel(
        args.endpoint, options=[("grpc.max_receive_message_length", 256 * 1024 * 1024)]
    )
    bridge = OrcaStudioBridge(GrpcServiceStub(channel))
    source = loop.run_until_complete(asyncio.wait_for(bridge.load_model_xml(), 30))
    work = Path(args.output) / "calibration"
    work.mkdir(parents=True, exist_ok=True)
    scene_xml = prepare_model(source, work / "scene.xml")
    env = SortingEnv(str(scene_xml), endpoint=args.endpoint)
    scene = Scene(str(scene_xml))
    loop.run_until_complete(bridge.pause_simulation())
    return loop, channel, bridge, env, scene, work


def _close_scene(loop, channel, env):

    try:
        env.close()
    finally:
        loop.run_until_complete(channel.close())
        loop.close()


def print_movable_bodies(args) -> bool:
    """列出场景里可移动 body 的名字、位置、包围盒尺寸，方便写 YAML / 选标定参考物体。"""
    import numpy as np

    from examples.euler.medication_sorting.scene import vertices

    loop, channel, bridge, env, scene, _ = _open_scene(args)
    try:
        print(f"场景可移动 body（共 {len(scene.movable_bodies())} 个）：", flush=True)
        for name in scene.movable_bodies():
            try:
                p, _ = scene.body_pose(name)
                v = vertices(scene, name)
            except (ValueError, KeyError):
                print(f"  {name}  （无碰撞几何）", flush=True)
                continue
            ext = (v.max(axis=0) - v.min(axis=0)) * 100
            vol = float(np.prod(ext))
            print(f"  {name}", flush=True)
            print(f"      pos=({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f})  {ext[0]:.1f}x{ext[1]:.1f}x{ext[2]:.1f} cm  体积 {vol:.0f} cm³", flush=True)
    finally:
        _close_scene(loop, channel, env)
    return True


def run_calibration(args, backend) -> bool:
    """为当前场景标定单应矩阵，写到 --homography。"""
    import numpy as np

    from examples.euler.medication_sorting.grounding import calibrate

    if not args.ref_body:
        print("缺少 --ref-body（参考物体的 body 名）；先用 --list-bodies 查看可选名字", flush=True)
        return False
    loop, channel, bridge, env, scene, _ = _open_scene(args)
    try:
        env.set_joint_qvel(np.zeros(env.model.nv))
        env.mj_forward()
        from examples.euler.medication_sorting.scene import vertices

        p, _ = scene.body_pose(args.ref_body)
        v = vertices(scene, args.ref_body)
        ext = (v.max(axis=0) - v.min(axis=0))
        span = float(min(ext[0], ext[1]))
        # 网格半宽按参考物尺寸定：小物体 3cm，大物体到 10cm。
        # 大物体网格太小的话，像素几乎不动，拟合条件很差。
        rng = min(0.10, max(0.03, span * 0.3))
        print(f"  参考物 {args.ref_body} 尺寸 {span*100:.1f} cm → 标定网格 ±{rng*100:.1f} cm", flush=True)
        res = calibrate(
            bridge, scene, env, getattr(args, "ref_arm", "left"), backend,
            object_key=args.ref_body,
            ref_desc=args.ref_desc or args.ref_body,
            x_range=(float(p[0]) - rng, float(p[0]) + rng),
            y_range=(float(p[1]) - rng, float(p[1]) + rng),
            table_z=float(p[2]),
            out_path=str(args.homography),
            loop=loop,
        )
        print(f"\n标定完成：残差 {res['residual'] * 1000:.1f} mm → {args.homography}", flush=True)
    finally:
        _close_scene(loop, channel, env)
    return True


def run_agentic_episode(args, backend) -> bool:
    """Create an isolated run directory and close resources on every exit path."""
    import asyncio
    import time
    from contextlib import ExitStack

    import grpc
    from orca_gym.core.euler.orca_studio_bridge import OrcaStudioBridge
    from orca_gym.protos.mjc_message_pb2_grpc import GrpcServiceStub

    from examples.euler.medication_sorting.main import FrameGrabber
    from examples.euler.medication_sorting.execution import Executor, SortingEnv
    from examples.euler.medication_sorting.tools import ArmTools
    from examples.euler.medication_sorting.grounding import load_homography
    from examples.euler.medication_sorting.scene import Scene, prepare_model

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    out = Path(args.output) / run_id
    out.mkdir(parents=True, exist_ok=False)
    print(f"本轮记录：{out}", flush=True)
    with ExitStack() as cleanup:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        cleanup.callback(loop.close)
        channel = grpc.aio.insecure_channel(
            args.endpoint, options=[("grpc.max_receive_message_length", 256 * 1024 * 1024)]
        )
        cleanup.callback(lambda: loop.run_until_complete(channel.close()))
        bridge = OrcaStudioBridge(GrpcServiceStub(channel))
        source = loop.run_until_complete(asyncio.wait_for(bridge.load_model_xml(), 30))
        if getattr(args, "arm_only", True):
            from examples.euler.medication_sorting import model_trim

            prepared = prepare_model(source, out / "prepared.xml")
            ao = model_trim.build(prepared)
            scene_xml = str(ao.out_path)
            env = model_trim.make_arm_only_env(ao, args.endpoint)
            original_render = bridge.render

            def render_padded(qpos, *a, **kw):
                return original_render(ao.pad(qpos), *a, **kw)

            bridge.render = render_padded
        else:
            scene_xml = prepare_model(source, out / "scene.xml")
            env = SortingEnv(scene_xml, endpoint=args.endpoint)
        cleanup.callback(env.close)
        scene = Scene(scene_xml)
        loop.run_until_complete(bridge.pause_simulation())
        env.set_joint_qvel(np.zeros(env.model.nv))
        env.mj_forward()
        env.step(env.command)
        trial = Executor(env, scene, bridge, loop, out)
        trial.hold(75, "initial_settle")
        trial.align_initial_command()
        trial.home = env.command.copy()
        trial.sync()
        home_poses = {a: scene.end_pose(a) for a in ("left", "right")}
        grabber = FrameGrabber(bridge=bridge, loop=loop) if args.capture_images else None
        if grabber:
            cleanup.callback(grabber.close)
        path = Path(getattr(args, "homography", None) or "layouts/homography.json")
        grounder = load_homography(path) if path.exists() else None
        if grounder is None:
            print(f"  [警告] 找不到单应矩阵 {path}，视觉定位会失败；先跑 --calibrate 生成", flush=True)
        tools = ArmTools(trial, scene, env, bridge, loop, grabber, grounder, backend)
        # 相机暖机：刚开流时前几帧可能没就绪，先空拍几张让三路相机稳定，
        # 避免第一次 observe 取不到帧导致视觉定位直接失败。
        if grabber is not None:
            for _ in range(4):
                tools.observe()
                time.sleep(0.2)
        spec = TaskSpec.load(getattr(args, "task", None) or "tasks/medication_sorting.yaml")
        return execute_tasks(tools, spec, home_poses, out)
