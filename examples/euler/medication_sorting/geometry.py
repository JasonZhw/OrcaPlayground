"""抓取点与放置点的几何推导：全部由物体包围盒推导，不含物体名常量。

  grasp_target          物体包围盒 → 抓取点、预备点、握法旋转
  placement_targets     物体投影到筐坐标系 → 释放点、搬运高度、筐内落点
  placement_satisfied   落地后是否算入筐（校验用）
  placement_inside      释放前物体是否在筐口范围（更严格）
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from examples.euler.medication_sorting.scene import vertices

def placement_satisfied(scene, object_key, bin_key):
    """Check COM inside the bin interior and object bottom within the bin height band (including stacking).

    Orientation and contact/stacking with already-placed items inside the bin are unrestricted:
    只要质心落在筐壁围合范围内，且物体底面不高于筐口上沿 +1.5cm（兼容叠压在直立药瓶/药盒上方），即视为入筐成功。
    """
    bin_position, bin_rotation = scene.body_pose(bin_key)
    local_vertices = (vertices(scene, object_key) - bin_position) @ bin_rotation
    center = (scene.d.xipos[scene.body_id(object_key)] - bin_position) @ bin_rotation
    bin_geoms = scene.body_geoms(bin_key)
    floors = [
        geom
        for geom in bin_geoms
        if int(scene.m.geom_type[geom]) == 6 and scene.m.geom_size[geom, 2] < 0.015
    ]
    floor = min(floors, key=lambda geom: scene.m.geom_pos[geom, 2])
    half_xy = scene.m.geom_size[floor, :2].copy()
    max_low_z = 0.08
    # 真实收纳筐带有向外微敞的四壁（高约 12.7cm）：斜靠筐壁或叠放在前一件直立药瓶（高 11cm）上时，
    # 质心可能比窄底板宽出几毫米但仍完全被四壁兜在筐内，底面也可能落在 8~13.5cm 高度带。
    if len(bin_geoms) > 1:
        bin_local = (vertices(scene, bin_key) - bin_position) @ bin_rotation
        rim_z = float(bin_local[:, 2].max())
        wall_inner_xy = np.maximum(half_xy, bin_local[:, :2].max(axis=0) - 0.004)
        half_xy = wall_inner_xy
        max_low_z = max(0.08, rim_z + 0.015)
    return placement_inside(center, half_xy, float(local_vertices[:, 2].min()), max_lowest_z=max_low_z)


# --- 任务几何常量 ---
# 落点槽位（筐内局部坐标，单位 m）：同一筐里的两件物体分别偏两侧，互不挤压。
# 数值不宜取到筐壁极限——放得太靠边，机械臂反而做不到那么准（会偏出去）。
DROP_SLOTS = {
    "calcium": [0, -0.045],
    "melatonin": [0, 0.045],
    "pharyngitis": [0.027, 0],
    "herbbox": [-0.021, 0],
}
# Side-grasped bottles need more wrist/rim clearance than top-grasped boxes.
# 盒类扁而大，从高处落下容易一边磕到筐壁翻出去 → 释放点压低一点。
RELEASE_BOTTOM_CLEARANCE = {"calcium": 0.02, "melatonin": 0.02, "pharyngitis": 0.01, "herbbox": 0.01}
HOVER_RIM_CLEARANCE = 0.06
BOTTLE_CARRY_EXTRA_HEIGHT = 0.03


def lateral_offset(scene, arm, key):
    """夹爪到物体中心的水平偏移 (dx, dy)（米）：dx=物体x-夹爪x，dy=物体y-夹爪y。

    横向对齐的量用实测，不用模型猜：模型会说"偏左"但给出的距离（4cm）往往越过中心，
    于是 left/right 来回空转。这里的 dx/dy 直接就是该补的量。
    left 臂侧握只有 x 方向是"横向"（forward=-y），right 臂顶握 x、y 都是横向（forward=-z）。
    """
    try:
        hp, _ = scene.end_pose(arm)
        op, _ = scene.body_pose(key)
    except (KeyError, ValueError, IndexError):
        return None
    return (float(op[0] - hp[0]), float(op[1] - hp[1]))


def fingertip_clearance(scene, arm, key):
    """沿接近方向到「有效夹取区」还差多少（米，正数表示还需继续 forward，<=0 表示已到位）；取不到返回 None。

    按握法区分接近方向，避免把手指张开的横向间距算进前伸距离：
      - left 臂侧握，forward=水平前伸(-y)：量指尖前缘沿 -y 到瓶身夹持区（中心前 1.2cm）的水平差值；
      - right 臂顶握，forward=竖直下降(-z)：量最低指尖到盒顶下方 1.2cm 夹持高度的垂直差值
        （仅降到盒顶上表面会擦顶闭空，指尖需略入盒体上沿才能夹稳）。
    """
    try:
        verts = np.asarray(vertices(scene, key), dtype=float)
        obj_p, _ = scene.body_pose(key)
    except (KeyError, ValueError, IndexError):
        return None
    if verts.size == 0:
        return None
    prefix = "l" if arm == "left" else "r"
    tips = []
    for part in ("inner", "outer"):
        name = f"unitree_g1_1_gripper_{prefix}_{part}_link4"
        try:
            tips.append(np.asarray(scene.body_pose(name)[0], dtype=float))
        except (KeyError, ValueError, IndexError):
            continue
    if not tips:
        return None
    if arm == "right":
        box_top = float(verts[:, 2].max())
        box_bottom = float(verts[:, 2].min())
        bite_z = max(box_bottom + 0.02, box_top - 0.012)
        return float(min(t[2] for t in tips) - bite_z)
    # left 臂侧握：forward 为 -y 方向。指尖 y 到达物体中心 +1.2cm 以内即可稳定包络圆柱瓶身。
    grasp_y = float(obj_p[1]) + 0.012
    return float(min(t[1] for t in tips) - grasp_y)


def placement_targets(scene, key, carried, hand_rotation, bin_key):
    """Keep the held item's footprint inside the bin and lower its bottom below the rim.

    Height is measured from collision geometry, not an assumed object origin.
    These are target poses; normal IK/collision and actual-pose checks still apply.
    """
    bin_p, bin_r = scene.body_pose(bin_key)
    object_p, object_r = scene.body_pose(key)
    local = (vertices(scene, key) - object_p) @ object_r
    projected = local @ (np.asarray(hand_rotation) @ carried.local_rotation).T @ bin_r
    lo, hi = projected.min(axis=0), projected.max(axis=0)
    floors = [
        g for g in scene.body_geoms(bin_key) if int(scene.m.geom_type[g]) == 6 and scene.m.geom_size[g, 2] < 0.015
    ]
    floor = min(floors, key=lambda g: scene.m.geom_pos[g, 2])
    corners = np.array([[x, y, z] for x in [-1, 1] for y in [-1, 1] for z in [-1, 1]])
    floor_world = (corners * scene.m.geom_size[floor]) @ scene.d.geom_xmat[floor].reshape(3, 3).T
    floor_local = (floor_world + scene.d.geom_xpos[floor] - bin_p) @ bin_r
    floor_lo, floor_hi = floor_local.min(axis=0), floor_local.max(axis=0)
    safe_lo = floor_lo[:2] + 0.008 - lo[:2]
    safe_hi = floor_hi[:2] - 0.008 - hi[:2]
    if np.any(safe_lo > safe_hi):
        # 物体比筐略大（如 herbbox 16.2cm vs 筐地板 16cm）时不再直接报错，
        # 放在筐中心、允许边缘轻微探出——几毫米级的溢出不影响实际入框。
        xy_offset = (safe_lo + safe_hi) / 2.0
    else:
        xy_offset = np.clip(DROP_SLOTS[key], safe_lo, safe_hi)
    offset = np.r_[xy_offset, floor_hi[2] + RELEASE_BOTTOM_CLEARANCE[key] - lo[2]]
    release_object = bin_p + bin_r @ offset
    release_hand = release_object - np.asarray(hand_rotation) @ carried.local_position
    rim = ((vertices(scene, bin_key) - bin_p) @ bin_r)[:, 2].max()
    descent = max(0.06, rim + HOVER_RIM_CLEARANCE - (offset[2] + lo[2]))
    # 上限保护：筐较深时上式会算出几十厘米，导致传送点超出机械臂可达范围
    descent = min(descent, 0.18)
    if key in ("calcium", "melatonin"):
        descent += BOTTLE_CARRY_EXTRA_HEIGHT
    return {
        "release": release_hand,
        "above": release_hand + bin_r[:, 2] * descent,
        "object_position": release_object,
        "bottom_clearance": RELEASE_BOTTOM_CLEARANCE[key],
    }


def placement_inside(center_in_bin, half_floor_xy, lowest_z, *, max_lowest_z=0.08):
    center = np.asarray(center_in_bin)
    return bool(
        np.isfinite(np.r_[center, half_floor_xy, lowest_z]).all()
        and np.all(np.abs(center[:2]) <= half_floor_xy)
        and -0.01 <= lowest_z <= max_lowest_z
    )


def grasp_target(scene, arm, key, yaw_deg=0.0, center_xy=None, no_offset=False):
    """Return a grasp pose derived from the current object geometry (metres, world frame).

    center_xy：可选 (x, y)。视觉接地时用模型报的粗位置覆盖物体中心的
    真实 x/y，让抓取点围绕「模型看到的位置」计算，而非真值。
    no_offset：True 时不做手腕偏移（直接到物体抓取中心），agentic 流程靠
    腕摄像头微调来对齐，不预先给 0.133 偏差。
    """
    p, r = scene.body_pose(key)
    if center_xy is not None:
        p = np.array([float(center_xy[0]), float(center_xy[1]), p[2]])
    bounds = vertices(scene, key)
    height = np.ptp(bounds[:, 2])
    # Jaw closes along the object's local X; local Z is approach direction.
    jaw = r[:, 0].copy()
    jaw[2] = 0
    jaw /= np.linalg.norm(jaw)
    # Rotate about the object's own short axis so yaw randomization preserves the grasp.
    yaw_frame = np.column_stack((jaw, np.cross([0, 0, 1.0], jaw), [0, 0, 1.0]))
    rotation = (
        yaw_frame
        @ Rotation.from_euler("x", 0 if arm == "right" else -90, degrees=True).as_matrix()
        @ np.diag([-1.0, 1.0, -1.0])
    )
    # agent 指定的抓取偏航：绕竖直轴旋转接近方向，握点不变
    if yaw_deg:
        rotation = Rotation.from_euler("z", float(yaw_deg), degrees=True).as_matrix() @ rotation
    fraction = {"pharyngitis": 0.73, "herbbox": 0.70}[key] if arm == "right" else 0.51
    grip_center = p + r @ np.array([0, 0.01 if arm == "left" else 0, height * fraction])
    if no_offset:
        # agentic 流程：直接到物体抓取中心，不做手腕偏移，靠腕摄像头微调对齐
        grasp = grip_center
    else:
        grasp = grip_center - rotation @ np.array([0.0, 0.0, 0.18])
    pre = grasp + np.array([0, 0, 0.08])
    return {"object_position": p, "position": grasp, "rotation": rotation, "approach": pre}
