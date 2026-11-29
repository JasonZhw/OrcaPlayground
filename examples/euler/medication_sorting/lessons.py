"""经验库与跨轮失败复盘（Episodic Post-mortem & Contextual Lessons）。

包含两层互补的经验机制（不训练模型、不改权重，读写 `agent_out/`）：
  1. 动作恢复统计：按「上下文（物体/臂/阶段） + 失败码 → 恢复动作」统计成功/失败次数与胜率，
     过滤低胜率噪声，避免把偶发成功但高失败率的动作当成优先经验喂给模型。
  2. 跨轮失败复盘（从 `agent_out/<run>/episode_result.json` 与 `motion_context.json` 提炼）：
     每次新运行启动时自动复盘上一轮及近期失败运行——停在哪个物体、哪个阶段、因何失败
     （如视觉定位偏到邻物、下探碰阻、过早闭空、微调震荡耗尽预算、搬运碰撞等），
     转化为分阶段（定位 / 接近 / 抓取微调 / 搬运放置）的可执行经验注入本轮 prompt。
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

_PATH = Path("agent_out/lessons.json")
_RESERVED_KEYS = {"paths", "context_stats", "ingested_runs", "last_postmortem", "object_notes"}


def _load(path: Path | None = None) -> dict[str, Any]:
    target = path or _PATH
    if not target.exists():
        return {}
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(data: dict[str, Any], path: Path | None = None) -> None:
    target = path or _PATH
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(target)
    except OSError:
        pass


def _bump(bucket: dict[str, Any], action: str, worked: bool) -> None:
    stat = bucket.setdefault(str(action), {"worked": 0, "failed": 0})
    key = "worked" if worked else "failed"
    stat[key] = int(stat.get(key, 0)) + 1


def record(
    failure_code: str,
    action: str,
    *,
    worked: bool,
    arm: str | None = None,
    object_key: str | None = None,
    stage: str | None = None,
    path: Path | None = None,
) -> None:
    """记录一次「遇到 failure_code 后采取 action」的结果（同时维护全局与上下文桶）。"""
    if not failure_code or not action or failure_code in _RESERVED_KEYS:
        return
    data = _load(path)
    # 1. 保持原有顶层结构兼容
    _bump(data.setdefault(str(failure_code), {}), action, worked)
    # 2. 按上下文细分统计（物体级 / 手臂级），避免左臂侧握经验污染右臂顶握
    ctx = data.setdefault("context_stats", {})
    if arm:
        _bump(ctx.setdefault(f"arm:{arm}:{failure_code}", {}), action, worked)
    if object_key:
        _bump(ctx.setdefault(f"obj:{object_key}:{failure_code}", {}), action, worked)
    if object_key and stage:
        _bump(ctx.setdefault(f"obj_stage:{object_key}:{stage}:{failure_code}", {}), action, worked)
    _save(data, path)


def _rank_actions(entry: dict[str, Any], *, min_rate: float = 0.35, limit: int = 2) -> list[tuple[str, int, int, float]]:
    if not isinstance(entry, dict) or not entry:
        return []
    candidates = []
    for action, s in entry.items():
        if not isinstance(s, dict):
            continue
        w = int(s.get("worked", 0))
        f = int(s.get("failed", 0))
        if w <= 0:
            continue
        total = w + f
        # 拉普拉斯平滑胜率，抑制「成功1次失败8次」或「成功19次失败21次却排第一」的误导
        smoothed = (w + 1.0) / (total + 2.0)
        raw_rate = w / total if total > 0 else 0.0
        if raw_rate < min_rate:
            continue
        candidates.append((action, w, total, smoothed))
    candidates.sort(key=lambda item: (-item[3], -item[1]))
    return candidates[:limit]


def suggest(
    failure_code: str | None,
    limit: int = 2,
    *,
    arm: str | None = None,
    object_key: str | None = None,
    stage: str | None = None,
    path: Path | None = None,
) -> str:
    """返回该失败码与当前物体上下文下的高胜率恢复建议 + 跨轮复盘教训。"""
    data = _load(path)
    parts: list[str] = []

    if failure_code:
        ctx = data.get("context_stats", {}) if isinstance(data.get("context_stats"), dict) else {}
        ranked: list[tuple[str, int, int, float]] = []
        for scope_key in (
            f"obj_stage:{object_key}:{stage}:{failure_code}" if (object_key and stage) else None,
            f"obj:{object_key}:{failure_code}" if object_key else None,
            f"arm:{arm}:{failure_code}" if arm else None,
        ):
            if scope_key and scope_key in ctx:
                ranked = _rank_actions(ctx[scope_key], min_rate=0.4, limit=limit)
                if ranked:
                    break
        if not ranked:
            ranked = _rank_actions(data.get(str(failure_code), {}), min_rate=0.4, limit=limit)
        if ranked:
            stat_text = "；".join(
                f"「{act}」成功 {w}/{tot} 次" for act, w, tot, _ in ranked
            )
            parts.append(f"同类失败({failure_code})高胜率恢复：{stat_text}")

    if object_key:
        note = get_stage_lesson(object_key, "grasp", data=data)
        if note:
            parts.append(note)

    return "；".join(parts)


# ---------------------------------------------------------------------------
# 从 agent_out/<run>/ 自动复盘失败原因并沉淀分阶段经验
# ---------------------------------------------------------------------------


def _analyze_run(run_dir: Path) -> dict[str, Any] | None:
    """解析单个运行目录，提炼终止原因与分阶段失败特征。"""
    ep_file = run_dir / "episode_result.json"
    if not ep_file.is_file():
        return None
    try:
        ep = json.loads(ep_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(ep, dict):
        return None
    status = str(ep.get("status", ""))
    events = ep.get("events", [])
    if not isinstance(events, list) or not events:
        return None
    # 跳过尚未产生任何实质事件或仍在运行中的不完整空目录（除非已经有明确失败事件）
    failed_events = [
        e for e in events
        if isinstance(e, dict) and (e.get("ok") is False or (e.get("code") and e.get("code") != "ok"))
    ]
    if status == "running" and not failed_events:
        return None

    placed = ep.get("placed") or {}
    done_count = sum(1 for v in placed.values() if v) if isinstance(placed, dict) else 0
    last_fail = failed_events[-1] if failed_events else None

    # 分析每个物体在本轮中的具体卡点
    per_object: dict[str, dict[str, Any]] = {}
    for e in events:
        if not isinstance(e, dict):
            continue
        obj = e.get("object")
        if not obj:
            continue
        info = per_object.setdefault(
            str(obj),
            {
                "locate_xy": None,
                "relocates": 0,
                "align_actions": [],
                "unknown_replies": 0,
                "early_empty_close": 0,
                "forward_ik_fails": 0,
                "lateral_flips": 0,
                "budget_exhausted": False,
                "descend_fail": None,
                "approach_fail": None,
                "carry_fail": None,
                "place_fail": None,
                "placed": bool(placed.get(obj, False)) if isinstance(placed, dict) else False,
            },
        )
        stg = str(e.get("stage", ""))
        code = e.get("code")
        ok = e.get("ok")
        msg = str(e.get("message", "") or "")

        if stg == "locate_object" and "xy" in e:
            info["locate_xy"] = e["xy"]
        elif stg == "relocate" or code == "target_mismatch":
            info["relocates"] += 1
        elif stg == "align_grasp" and "action" in e:
            act = str(e["action"])
            prev = info["align_actions"][-1] if info["align_actions"] else None
            if prev in ("left", "right") and act in ("left", "right") and act != prev:
                info["lateral_flips"] += 1
            if act == "unknown":
                info["unknown_replies"] += 1
            info["align_actions"].append(act)
        elif stg == "close" and ok is False and "No finger contact" in msg:
            info["early_empty_close"] += 1
        elif stg == "adjust_grasp" and ok is False and code in ("ik_no_solution", "plan_collision"):
            if info["align_actions"] and info["align_actions"][-1] == "forward":
                info["forward_ik_fails"] += 1
        elif stg == "close_forced" and ok is False and "exhausted" in msg:
            info["budget_exhausted"] = True
        elif ("_descend" in stg) and ok is False:
            info["descend_fail"] = f"{code}:{msg[:80]}"
        elif ("_approach" in stg) and ok is False:
            info["approach_fail"] = f"{code}:{msg[:80]}"
        elif ("_carry" in stg or "_lift_safe" in stg) and ok is False:
            info["carry_fail"] = f"{code}:{msg[:80]}"
        elif stg in ("align_place", "verify_release", "verify_placement") and ok is False:
            info["place_fail"] = f"{code}:{msg[:80]}"

    # 检查 motion_context.json 中最后一次运动查询的碰撞体/偏移线索
    collision_hint = None
    mc_file = run_dir / "motion_context.json"
    if mc_file.is_file() and last_fail is not None:
        try:
            mc = json.loads(mc_file.read_text(encoding="utf-8"))
            pos = mc.get("position")
            if isinstance(pos, list) and len(pos) == 3:
                collision_hint = {
                    "stage": mc.get("stage"),
                    "arm": mc.get("arm"),
                    "target_pos": [round(float(x), 3) for x in pos],
                }
        except (OSError, ValueError, TypeError):
            collision_hint = None

    return {
        "run": run_dir.name,
        "status": status,
        "done": f"{done_count}/{len(placed) if isinstance(placed, dict) else 4}",
        "stop_object": last_fail.get("object") if last_fail else ep.get("object"),
        "stop_stage": last_fail.get("stage") if last_fail else ep.get("stage"),
        "stop_code": last_fail.get("code") if last_fail else "ok",
        "stop_message": str(last_fail.get("message", ""))[:120] if last_fail else "",
        "motion_hint": collision_hint,
        "per_object": per_object,
    }


def _synthesize_notes(analyses: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, dict[str, dict[str, str]]]:
    """把最近若干轮运行分析合成为「上一轮失败摘要 + 分物体分阶段经验提示」。"""
    if not analyses:
        return None, {}

    # 找最近一次失败的运行作为重点复盘对象
    failed_runs = [a for a in analyses if a["status"] != "complete"]
    last_failed = failed_runs[-1] if failed_runs else None

    obj_notes: dict[str, dict[str, str]] = {}
    all_objs = {obj for a in analyses for obj in a.get("per_object", {})}

    for obj in sorted(all_objs):
        records = [a["per_object"][obj] for a in analyses if obj in a.get("per_object", {})]
        if not records:
            continue
        notes: dict[str, str] = {}

        # 1. 定位经验（仅在实际发生指点身份偏离 relocate 时生成，避免把起点被筐阻挡误归因为定位错）
        reloc_cnt = sum(1 for r in records if r["relocates"] > 0)
        last_rec = records[-1]
        if reloc_cnt > 0:
            xy_str = ""
            if last_rec.get("locate_xy") and last_rec["relocates"] > 0:
                xy = last_rec["locate_xy"]
                xy_str = f"（上次偏差点约 x={xy[0]:.2f}, y={xy[1]:.2f}）"
            notes["locate"] = (
                f"历史教训：{obj} 近期有 {reloc_cnt} 次定位偏到相邻物体导致校验重指{xy_str}；"
                "请仔细核对标签颜色与长宽形状，点在物体正中心，切勿点到旁边物体。"
            )

        # 2. 接近/下探经验（仅统计下探擦碰，避免无遮挡时诱导模型乱加起始偏移）
        descend_cnt = sum(1 for r in records if r["descend_fail"])
        if descend_cnt > 0:
            notes["approach"] = (
                f"历史教训：{obj} 下探阶段曾受阻 {descend_cnt} 次；"
                "仅当默认接近方向确实紧贴其它物体遮挡时才微调 1cm，无明显遮挡请保持 0 偏移。"
            )

        # 3. 抓取微调经验（最核心！）
        grasp_tips: list[str] = []
        empty_cnt = sum(1 for r in records if r["early_empty_close"] > 0)
        flip_cnt = sum(1 for r in records if r["lateral_flips"] > 0)
        fwd_ik_cnt = sum(1 for r in records if r["forward_ik_fails"] > 0)
        exhaust_cnt = sum(1 for r in records if r["budget_exhausted"])

        if empty_cnt > 0:
            grasp_tips.append("上次存在未到位过早 grasp 闭空，指尖仍有明显距离时必须先 forward 靠近再抓")
        if flip_cnt > 0 or exhaust_cnt > 0:
            grasp_tips.append("切忌 left/right 来回反复微调耗尽步数，横向居中后立即改做 forward 推进")
        if fwd_ik_cnt > 0:
            grasp_tips.append("若 forward 提示已达关节/深度极限且物体已在两指间，不要再硬选 forward，直接选 grasp")
        if grasp_tips:
            notes["grasp"] = "；".join(grasp_tips) + "。"

        # 4. 搬运/放置经验
        carry_cnt = sum(1 for r in records if r["carry_fail"] or r["place_fail"])
        if carry_cnt > 0:
            notes["carry"] = (
                f"历史教训：{obj} 在搬运/入框阶段曾受阻 {carry_cnt} 次；"
                "若物体已在筐口正上方优先直接释放，被挡时优先往空旷侧横向绕行而非盲目抬太高。"
            )

        if notes:
            obj_notes[obj] = notes

    last_summary = None
    if last_failed is not None:
        stop_obj = last_failed.get("stop_object") or "未知物体"
        stop_stg = last_failed.get("stop_stage") or "未知阶段"
        stop_code = last_failed.get("stop_code") or "unknown"
        stop_msg = last_failed.get("stop_message") or ""
        # 统计近期最高频失败点
        stop_counter = Counter(
            f"{a.get('stop_object')}/{a.get('stop_stage')}:{a.get('stop_code')}"
            for a in failed_runs
        )
        top_pattern, top_n = stop_counter.most_common(1)[0]
        last_summary = {
            "run": last_failed["run"],
            "done": last_failed["done"],
            "stop_object": stop_obj,
            "stop_stage": stop_stg,
            "stop_code": stop_code,
            "stop_message": stop_msg,
            "top_failure_pattern": f"{top_pattern} (近 {len(failed_runs)} 轮出现 {top_n} 次)",
        }

    return last_summary, obj_notes


def sync_from_runs(
    out_root: Path | str = "agent_out",
    *,
    exclude_run: str | None = None,
    lookback: int = 12,
    lessons_path: Path | None = None,
) -> dict[str, Any]:
    """扫描 `agent_out/` 最近运行目录，提炼跨轮失败复盘并更新 `lessons.json`。

    返回复盘摘要字典（含 `last_postmortem` 与 `object_notes`），供新一轮开局与各阶段使用。
    """
    root = Path(out_root)
    target_lessons = lessons_path or (root / "lessons.json")
    data = _load(target_lessons)
    if not root.is_dir():
        return data

    run_dirs = [
        d for d in sorted(root.iterdir())
        if d.is_dir() and d.name.startswith("2") and d.name != exclude_run
    ]
    recent_dirs = run_dirs[-max(lookback * 2, 20):]
    analyses: list[dict[str, Any]] = []
    for d in recent_dirs:
        parsed = _analyze_run(d)
        if parsed is not None:
            analyses.append(parsed)
    analyses = analyses[-lookback:]

    # 同时把历史运行里明确「失败事件 -> 紧接着下一动作成功/失败」补录进统计（防遗漏未入库的 run）
    ingested: list[str] = list(data.get("ingested_runs", [])) if isinstance(data.get("ingested_runs"), list) else []
    ingested_set = set(ingested)
    for d in recent_dirs:
        if d.name in ingested_set:
            continue
        ep_file = d / "episode_result.json"
        try:
            ep = json.loads(ep_file.read_text(encoding="utf-8")) if ep_file.is_file() else None
        except (OSError, ValueError):
            ep = None
        if not isinstance(ep, dict) or ep.get("status") == "running":
            continue
        _ingest_events_into_data(data, ep.get("events", []))
        ingested.append(d.name)
        ingested_set.add(d.name)
    last_pm, obj_notes = _synthesize_notes(analyses)
    if last_pm is not None:
        data["last_postmortem"] = last_pm
    if obj_notes:
        data["object_notes"] = obj_notes
    if ingested:
        data["ingested_runs"] = ingested[-200:]
    if data:
        _save(data, target_lessons)
    return data


def ingest_run(run_dir: Path | str, *, lessons_path: Path | None = None) -> None:
    """单轮结束时立刻把该轮结果沉淀进 `lessons.json`。"""
    run_path = Path(run_dir)
    if not run_path.is_dir():
        return
    sync_from_runs(run_path.parent, exclude_run=None, lessons_path=lessons_path)


def _ingest_events_into_data(data: dict[str, Any], events: list[Any]) -> None:
    """从单轮事件序列提取「失败发生 -> 新一轮决策选出恢复动作 -> 该动作执行结果」，补充到 context_stats。"""
    pending_code: str | None = None
    pending_obj: str | None = None
    recovery_action: str | None = None
    ctx = data.setdefault("context_stats", {})
    for e in events:
        if not isinstance(e, dict):
            continue
        stg = str(e.get("stage", ""))
        obj = e.get("object")
        ok = e.get("ok")
        code = e.get("code")
        if stg == "align_grasp" and "action" in e:
            act = str(e["action"])
            if pending_code and obj == pending_obj and act != "unknown":
                recovery_action = act
            else:
                recovery_action = None
        elif stg in ("adjust_grasp", "close") and isinstance(ok, bool):
            # 忽略 close 失败后紧跟的旧版 release(ok=True) 同名事件（其间没有新的 align_grasp 决策）
            if pending_code and recovery_action and obj == pending_obj:
                _bump(ctx.setdefault(f"obj:{obj}:{pending_code}", {}), recovery_action, ok)
                recovery_action = None
                if ok:
                    pending_code = None
                    pending_obj = None
            if not ok and code and code != "ok":
                pending_code = str(code)
                pending_obj = str(obj) if obj else None
                recovery_action = None


def get_stage_lesson(
    object_key: str | None,
    stage_group: str,
    *,
    path: Path | None = None,
    data: dict[str, Any] | None = None,
) -> str:
    """按物体与阶段组（'locate' / 'approach' / 'grasp' / 'carry'）读取跨轮经验提示。"""
    if not object_key:
        return ""
    store = data if isinstance(data, dict) else _load(path)
    notes = store.get("object_notes", {})
    if not isinstance(notes, dict):
        return ""
    per_obj = notes.get(str(object_key), {})
    if not isinstance(per_obj, dict):
        return ""
    return str(per_obj.get(stage_group, "") or "")


def format_postmortem_banner(data: dict[str, Any] | None = None, *, path: Path | None = None) -> str:
    """生成一段简明中文复盘摘要，既用于开局日志打印，也喂给开局场景规划。"""
    store = data if isinstance(data, dict) else _load(path)
    pm = store.get("last_postmortem")
    if not isinstance(pm, dict):
        return ""
    return (
        f"上一轮({pm.get('run', '?')})完成 {pm.get('done', '0/4')}，"
        f"终止于 {pm.get('stop_object')}/{pm.get('stop_stage')} [{pm.get('stop_code')}]；"
        f"近期高频卡点：{pm.get('top_failure_pattern', '-')}"
    )
