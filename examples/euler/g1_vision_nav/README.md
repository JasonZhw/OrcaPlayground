# ORCA Lab 实训教案：从 Layout 搭建到 G1 视觉巡检

> 当前改动：factory 控制 Layout 中的 `g1`，读取 UI 内置 RGB 做导航、拍照和网页第一视角；网页不自动弹窗，本 Demo 不连接深度流。原 AddActor 版左线已在线验证；右线仍为后续扩展。

## 一、实训目标与两个阶段

### 1.1 两阶段任务

本实训不会一开始就把 G1 放进复杂工厂并要求它完成全部巡检，而是通过两个由简到繁的
场景逐步验证系统能力：

1. **绿色桌子最小验证**：先验证 G1 运控、实时定位、RGB 取流、颜色检测、局部绕障和
   避障后的目标重跟随；
2. **工厂电气柜巡检**：在最小闭环成立后，再加入多个 waypoint、复杂环境和柜前拍照。

目前绿色桌子和工厂左侧路线已经完成在线验证；工厂右侧路线保留为后续扩展。

这门实训不从“重新训练一套步态”开始，而是复用已经能够稳定行走的 G1 运控模型，
在它上面开发视觉导航。课程最终完成一条清晰的分层链路：

```text
ORCA Lab Layout
环境、灯光、桌子、货架、电气柜
               │
               ▼
Layout 手动放置 g1
UI 开启头部相机视频流
               │
        ┌──────┴──────┐
        ▼             ▼
camera_head RGB    G1 实时位姿
WebSocket 7070     gRPC 50051
        └──────┬──────┘
               ▼
视觉导航上层：目标跟随 + RGB 近场避障
               │
               ▼
(vx, vy, yaw_rate, walk_enabled)
               │
               ▼
冻结的 G1 locomotion ONNX
               │
               ▼
29 个本体关节目标 + 混合执行器适配
               │
               ▼
G1 行走、到达巡检点并保存 RGB 照片
```

课程重点不是让视觉网络直接控制关节，而是理解机器人系统如何分层：

- ORCA Lab 负责场景编辑、渲染与物理仿真；
- OrcaGym 负责 Python 与仿真服务之间的通信；
- OrcaPlayground 中的任务代码负责相机、导航、运控和验收逻辑；
- 上层导航只给速度指令，底层模型负责把速度变成稳定步态。

### 1.2 学习目标

完成实训后，学员应能够：

1. 在 ORCA Lab 中新建并保存一个可运行的 Layout；
2. 理解 UI 相机配置、全局采集与 Python 接收图像的区别；
3. 理解 gRPC 控制端口和 RGB WebSocket 端口的不同职责；
4. 复用官方 Lesson 7 的 G1 ONNX 运控模型；
5. 理解 29 个策略关节如何适配到 G1 Pick 的混合执行器；
6. 实现世界坐标目标、实时位姿和机体系速度指令之间的转换；
7. 让 RGB 颜色占比真正改变导航指令；
8. 依次完成绿色桌子验证和工厂左线巡检；
9. 区分“已在线验证的能力”和“后续计划”。

### 1.3 运行准备

#### 软件与仓库

```bash
conda activate orca
cd /home/jason77/SY/OrcaPlayground
```

需要准备：

- ORCA Lab 26.10.2 和 OrcaGym 26.10.2；
- OrcaPlayground；
- `orca` Conda 环境（Python 3.12，`pip install -r examples/euler/g1_vision_nav/requirements.txt`）；
- 可用的 `localhost:50051` 仿真服务。

#### 本 Demo 固定参数

本课程固定使用：

```text
assets/cae3c6559556dd4f/default_project/prefabs/g1_pick_usda
```

在 Layout 中手动放置机器人，将 Actor 命名为：

```text
g1
```

Asset、Actor 和 Layout 的基础概念已在入门文档中讲解，本篇只记录当前 Demo 使用的
固定资产路径和运行时 Actor 名称。

## 二、准备 Layout

### 2.1 新建场景

1. 启动 ORCA Lab；
2. 新建空 Layout；
3. 从资产中心拖入地面、桌子、货架、控制柜等环境资产；
4. 在 Outline 中给关键环境 Actor 使用容易辨认的名称；
5. 调整位置、旋转和碰撞关系；
6. 从多个视角确认路线中没有肉眼不可见的碰撞体；
7. 保存或导出 Layout JSON。

设计导航场景时，建议先从简单布局开始：

- 地面保持平整；
- 起点附近不要放太多物体；
- 路线宽度明显大于 G1 的身体宽度；
- 避免两个障碍物之间的缝隙过窄；
- 使用颜色明显的障碍物验证 RGB 检测；
- 在最终目标附近预留足够的停止空间。

本课程使用两个 Layout（OrcaLab 26.10.2 Layout v4.0）：

```text
docs/stage2/layouts/green_table.json   # 绿色桌子最小闭环
docs/stage2/layouts/factory_navi.json  # 工厂巡检场景
```

### 2.2 在 Layout 中放置 G1

环境和机器人都由用户在 UI 中放置。机器人使用上面的固定 G1 资产，Actor 名称为 `g1`。
本轮以用户指定的导航平面起点 `(8.0, 0.0)`、yaw `0°` 规划。
保存的 JSON 曾包含旧起点 `(6.86, 0.10)`，请在 UI 确认已改为 `(8, 0)`；程序不重置出生位置。

代码不再通过 AddActor 生成、删除或移动机器人，也不重新发布 Layout。
`--layout` 仅用于显示场景路径，实际运行的是 UI 当前打开的场景。
修改 Actor 名后请保存并重新加载 Layout，确保运行时关节前缀同步。

## 三、内置视频流与网页预览

在 UI 中选中 G1 **头部**相机，启用 RGB/彩色传感器并确认相机已注册（新版不再依赖旧 `IsRecording` 开关），
ColorPort 设为 `7070`，确保没有其他相机使用同一输出端口。
本 Demo 不需要开启 DepthCamera，也不连接 `7071` 深度端口。
建议分辨率 640×480。代码不调用 `SetCameraSensorInfo`，
也不调用 `MakeCameraViewportActive`，不会覆盖 UI 参数或切换你的视角。

“UI 能看到第一视角”和“Python 能收到视频”是两件事：
前者是本地渲染；后者需要已注册相机开启 WebSocket 推流并按新版 12 字节帧头（`timestamp + simulate_index`）解码 H.264。

OrcaGym 26.10.2 起，引擎侧旧版全局录制与帧号 RPC（`begin_save_video` / `get_current_frame`）已废弃。
本 Demo 启动时通过 `get_recorder_manager()` 按 `ColorPort` 查找唯一已注册相机并调用 `set_streaming_enabled(name, True)` 开启推流；
若该相机原本已在推流则直接复用并在退出时保持开启，仅关闭本程序启动的推流。
实际收到新鲜 RGB 图像后，导航才会开始行走；断流时自动暂停。

只接收一份 RGB（7070），同时供颜色避障、巡检拍照和网页第一视角使用。
网页叠加位置、路径点、指令和安全状态；保存的巡检照片仍为不带文字的原始 RGB。
OrcaLab 内仍可同时查看相机第一视角。深度不参与本 Demo 的显示或运动指令计算。

默认开启网页服务，但不自动打开浏览器。启动后手动访问终端打印的地址，
通常是 `http://127.0.0.1:8765`。端口被占用时会换用空闲端口。
`--no-camera-window` 仅关闭网页，不关闭导航所需 RGB，也不改 UI 相机开关。
网页关闭或刷新不会停止导航；无新鲜 RGB 时机器人暂停行走，恢复后继续。
RGB 断流时网页显示等待提示，不把旧帧伪装为实时视频。

这里使用绿色桌子分支已验证的 UI 接流方案，不再依赖 AddActor 注册相机。
本目录只保留工厂正式入口 `run_factory_navi.py` 和本 README。
路线与启动参数以入口为准，导航和相机参数以 `envs/euler/g1_vision_nav/config.py` 为准，
不再单独维护一份场景 YAML 配置。

## 四、正确启动 ORCA Lab

打开 Layout 后点击运行，选择：

```text
No simulation program (manual launch)
```

不要同时启动 Empty Loop Simulation。否则两个程序可能同时推进同一仿真，造成画面在
正常站立与摔倒状态之间跳动。

正确工作流是：

```text
ORCA Lab 打开对应 Layout
        ↓
点击运行
        ↓
选择 No simulation program (manual launch)
        ↓
保持 ORCA Lab 运行
        ↓
在终端启动 Python Demo
```

## 五、通信链路

| 地址 | 用途 | 通俗理解 |
| --- | --- | --- |
| `localhost:50051` | OrcaGym 与 ORCA Lab 的 gRPC 控制 | Python 与仿真平台之间的“控制电话” |
| `localhost:7070` | `camera_head` RGB WebSocket | 相机持续发送图像的“视频频道” |
| `localhost:8765` | 可选浏览器调试页面 | 把 7070 RGB 第一视角和导航状态转给浏览器查看 |

ORCA Lab 与网页可以同时显示第一视角。8765 服务默认开启但不弹窗；关闭浏览器不会影响导航，
而 7070 图像流中断会让视觉导航进入等待或安全停止逻辑。

## 六、我们直接复用的底层运控

### 6.1 模型与配置

本课程不重新训练底层步态，直接复用官方 Euler Lesson 7 所使用的文件：

```text
assets/g1/models/dec_loco/model_6600.onnx
assets/g1/config/g1_29dof_hist.yaml
assets/g1/g1_29dof_camera.xml
```

官方 Lesson 7 将控制链路描述为：

```text
速度指令 + 本体状态 + 关节状态 + 历史观测
                    ↓
             ONNX 策略推理
                    ↓
       12 维 lower-body policy action
                    ↓
与 17 维 upper-body reference 合并
                    ↓
           29 维 q_target
                    ↓
tau = Kp × (q_target - q) + Kd × (0 - qd)
                    ↓
              关节执行器
```

官方依据：

- [OrcaPlayground Euler Lesson 7](https://github.com/openverse-orca/OrcaPlayground/blob/main/examples/euler/07_locomotion/07_locomotion.md)
- 本地对应文件：`examples/euler/07_locomotion/07_locomotion.md`

### 6.2 上层与下层的接口

导航层只输出：

```python
VelocityCommand(
    forward_mps=...,
    lateral_mps=...,
    yaw_rate_rps=...,
    walk_enabled=True,
)
```

`command_bridge.py` 把它送入 `G1Locomotion.set_commands()`。上层不直接修改 29 个关节，
因此调 waypoint 或 RGB 阈值时不需要重新训练步态。

### 6.3 如果想重新训练

官方 `examples/legged_gym` 提供足式机器人训练入口，支持 G1，并提供 SB3 PPO 与
RLlib APPO 两条链路。官方当前说明中，SB3 PPO 更适合先获得可用步态，RLlib APPO
仍属于需要继续调参的实验链路。

官方入口：

- [OrcaPlayground Legged Gym 使用指南](https://github.com/openverse-orca/OrcaPlayground/blob/main/examples/legged_gym/README.md)
- 本地 G1 配置：`envs/legged_gym/robot_config/g1_config.py`
- 统一入口：`examples/legged_gym/run_legged_rl.py`

训练命令结构为：

```bash
python examples/legged_gym/run_legged_rl.py \
  --config examples/legged_gym/configs/sb3_ppo_config.yaml \
  --train
```

训练前应按官方 README 把配置中的 `agent_name` 和场景机器人改成 G1，并核对观测、
动作、关节顺序和执行器类型。新训练出来的策略不保证能直接替换本课程的
`model_6600.onnx`：只有输入布局、动作含义、关节顺序、缩放和控制频率全部一致时，
才是可直接替换的 checkpoint。

## 七、29 个关节如何对齐 G1 Pick

### 7.1 数量关系

```text
29 个策略本体关节
├── 双腿 12：每条腿 6
├── 腰部 3
└── 双臂 14：每条手臂 7

g1_pick_usda 自身执行器
├── 本体执行器 29
│   ├── 位置执行器 15：双腿 12 + 腰部 3
│   └── 力矩 motor 14：双臂
└── 手部/夹爪辅助执行器 16：本课程保持零控制
```

场景中还可能有其他带执行器的机器人。它们属于整个 MuJoCo 模型的全局 `nu`，不能
误算成 G1 的夹爪数量。代码按 `g1_` Actor 前缀区分 G1 与场景其他执行器。

### 7.2 名称对齐

`g1_pick_locomotion_env.py` 按 29 个关节全名寻找执行器，并要求每个关节恰好匹配一个：

```text
g1_left_hip_pitch_joint
g1_left_hip_roll_joint
...
g1_right_wrist_yaw_joint
```

如果 Actor 名称不同，运行时关节前缀也会不同。因此 Actor 名、`agent_names` 和关节前缀
必须一致。这也是项目把机器人 Actor 统一命名为 `g1` 的原因。

### 7.3 混合执行器转换

策略首先按训练模型计算期望 PD 力矩 `tau`。对于力矩 motor，可以直接发送 `tau`；
对于资产内置的位置执行器，需要反解它的控制目标：

```text
资产位置执行器近似关系：
tau = kp_asset × (ctrl - q) - kd_asset × qd

反解得到：
ctrl = q + (tau + kd_asset × qd) / kp_asset
```

这样同一个 29 关节策略才能同时驱动位置型腿/腰和力矩型双臂。实现位置：

```text
envs/euler/g1_vision_nav/g1_pick_locomotion_env.py
```

## 八、导航架构

### 8.1 世界坐标目标不是固定速度脚本

每次导航更新都会读取 G1 当前世界坐标和 base yaw，把世界坐标 waypoint 转换到机器人
坐标系：

```text
delta_world = waypoint_world - robot_world
delta_body  = body_rotation.T × delta_world
bearing     = atan2(delta_body_y, delta_body_x)
```

然后根据实时距离和 bearing 重新计算 `vx` 与 `yaw_rate`。所以机器人避障偏离主路线后，
控制器仍知道自己的当前位置，并能重新朝当前 waypoint 收敛。

### 8.2 RGB 视觉层做什么

当前 G1 头部相机俯角较大，主要用于近场安全。视觉层从 RGB 中检测当前固定场景内的
目标颜色，统计左、中、右区域占比：

```text
中央占比低：直接执行 waypoint 指令
中央出现障碍：降低前进速度，锁定较空一侧并增加侧移/yaw
画面连续清晰：逐步衰减视觉修正，重新交给 waypoint 跟随
```

RGB 颜色占比不是米制距离，也不是通用物体检测。本课程把它定位为“容易解释、容易
复现的视觉闭环基线”。未来可以替换为深度图、语义分割或学习型占用网络，但仍保留
相同的速度指令接口。

## 九、Demo A：绿色桌子最小闭环

对应分支：

```text
feature/demo1-v1-green-table
```

先切换到对应分支：

```bash
git switch feature/demo1-v1-green-table
```

运行入口：

```bash
python examples/euler/g1_vision_nav/run_green_table_crossing.py
```

固定条件：

```text
Layout: green_table.json
G1 手动起点: (4.7, -7.5)
绿色桌子: 约 (4.7, -5.0)
目标点: (4.7, 0.0)
```

起点到目标点的直线会穿过绿色桌子，因此它适合证明 RGB 是否真的改变了动作。

逻辑：

1. 点目标控制器实时计算前往 `(4.7, 0.0)` 的速度；
2. 7070 RGB 的中央区域出现足够多绿色像素；
3. 控制器选择画面较空的一侧；
4. 以小前进速度配合 yaw 绕开桌子；
5. 连续清晰确认后，逐渐恢复基于当前位置的目标转向；
6. 到达终点附近后调整朝向，再停止。具体参数以绿色桌子分支为准。

这个 Demo 的教学价值是让学员先看懂最小闭环：

```text
目标跟随本来想直走
→ RGB 发现绿色桌子
→ RGB 临时改变速度指令
→ 清空后重新跟随目标
```

## 十、Demo B：工厂电气柜巡检

对应分支：

```text
demo1-v1-factory-navi
```

先切换到对应分支：

```bash
git switch demo1-v1-factory-navi
```

正式入口：

```bash
python examples/euler/g1_vision_nav/run_factory_navi.py
```

固定条件：

```text
Layout: factory_navi.json
G1 导航平面起点: (8.0, 0.0)，yaw=0°，Actor=g1
最终巡检点: (20.0, 3.8)

左线:
(9.0, 3.5) → (10.0, 3.5) → (12.6, 7.5) → (14.5, 7.8) → (20.0, 3.8)
```

逻辑：

1. `WaypointRoute` 选择当前 waypoint；
2. `WaypointRoute.current_goal` 给出当前待到达的路径点，`PointGoalNavigator` 根据实时平面位置和 yaw 直接生成指向它的指令；按顺序到点后切换，不按几何距离跳选其他点，也不追踪线段前视点；
3. `FactoryColorObstacleDetector` 把 7070 RGB 转为 HSV，在画面高度 25%～55% 的区域筛选红/黄/绿/蓝色。OpenCV 的饱和度 S、亮度 V 范围均为 0～255，默认要求 S≥80、V≥50，排除低饱和度灰地板、灰色阴影和接近黑色的噪声。此方案只适合本 Demo 的彩色障碍：黑、灰、白障碍可能漏检，彩色地面标线可能误报，不具备通用距离避障能力；
4. 中央彩色占比达到 8%、未到 20% 时，只限制前进速度，完整保留目标转向和侧移指令，也不启动新的避障方向锁。达到 20% 才优先朝已选定的避障方向转动。避障前进速度不超过当前点目标指令；
5. 强避障后，中央彩色占比降到 4% 或以下开始清晰确认；确认期间允许波动到 6%，超过 6% 中断确认并重新按轻度/强风险处理。新鲜帧确认 0.55 秒后，用 1 秒逐渐恢复实时目标转向。重复帧不增加确认时间，帧间隔超过 0.35 秒或仿真时间回退后重新确认。只有轻度风险时不经历这段等待；
6. 中间 waypoint 进入 `0.40m` 到达圆即可切换；
7. 如果轻微越过中间点，但仍在 `0.40m` 路径走廊内，也允许进入下一段；
8. 最终巡检点不使用越过判定，必须进入 `0.38m` 半径；
9. 路线完成后先站立停稳，再检查画面；有合格蓝色区域就保持静止确认并拍照，没有才慢速旋转，具体规则见下节。

### 10.1 终点蓝色仪表盘拍照

把柜子的蓝色面板朝向停车点，并先在 **G1 头部 RGB 第一视角**确认能够看到蓝色面板。
第三人称看得到，并不意味着俯视较大的头部相机也看得到；本程序不会修改相机俯仰或 FOV。

路线先到 `(20.0, 3.8)` 的 0.38m 范围，再启动取景。此后不再追逐停车点，也不再用
途中的彩色避障来拒绝蓝色仪表盘；前进/侧移请求均为零，保留碰撞、跌倒和断流保护。
第一次进入取景必先发送站立指令，并等待测得的运动速度与平滑后指令均降到停稳阈值。
有合格蓝色候选时不旋转，不要求蓝色居中，也不要求机器人朝向预设角度。
没有蓝色候选时，以 0.30 rad/s 沿选定方向旋转寻找；方向只根据柜子位置选择一次，
不执行反复左右扫描。取景期间距终点超过 0.43m 就停止继续旋转，但仍可检查当前图像并静止拍照。
38 cm 的到点判定只完成一次，之后转向微漂移不会取消已到达状态，也不会触发重新追点。
这些是代码判定阈值，实际停车精度仍需在当前场景实跑确认。

参数位于 `envs/euler/g1_vision_nav/config.py` 的 `BluePanelInspectionConfig`：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `cabinet_xy` | `(21.59, 4.36)` | 柜子大致位置，仅决定首次搜索转向；柜子移动后需同步修改 |
| `blue_min_fraction` | `0.05` | 最大蓝色连通块至少占检测区域 5% |
| `stable_s` | `0.0` | 停稳后当前有效帧合格即拍，不额外等待；可设置正数做连续确认 |
| `timeout_s` | `15` | 到点后最多取景 15 秒仿真时间，超时保持站立并报告未拍照 |
| `station_radius_m` | `0.43` | 超出此距离就停止旋转，不禁止静止拍照 |

检测区域为图宽 10%～90%、图高 5%～85%。RGB 转 HSV 后取 H=95～130、S≥90、V≥45，
再检查最大蓝色连通块占比在 5%～60% 之间，排除零碎小点和几乎填满视野的单色近景；不再额外限制形状或居中。
这是本场景的**颜色标记启发式**，不是真正的仪表盘识别；画面里的其他大块蓝色物体仍可能误判。
终端只用「电气柜」描述任务，不展示颜色占比、水平偏差或取景中间过程；底层仍是颜色检测，并非语义识别。

蓝色在画面左侧或右侧都可以，检测合格就停止旋转。蓝色消失或不合格则重新搜索，
但不重置 15 秒总时限，已因漂移停止旋转时不再启动运动。
实际水平速度 ≤0.08m/s、转速 ≤0.10rad/s，且平滑后的运动指令基本归零，才允许拍照。
只检查新鲜新帧，不能拿上次日志中的比例或旧图补拍。设置正数 `stable_s` 时，重复帧不累计确认时间，
帧间隔超过 0.35s、图像不合格、运动或安全暂停都会中断连续确认。
确认成功立即保存该帧的原始 RGB（不带网页叠加文字），结束时不覆盖：

```text
envs/euler/g1_vision_nav/g1_cabinet_left_rgb.png
```

照片保存成功后立即切换为站立模式，`vx=vy=yaw_rate=0`，不再搜索蓝色或跟随路径。
底层运控继续维持平衡直到运行步数结束；不是冻结机器人关节，也不是强行暂停整个场景。

终端取景阶段只提示到达、照片路径和「电气柜照片已保存，巡检完成」，确实失败时简短提示一次原因。
网页仅保留巡检状态，不显示颜色比例。安全告警仍保留。
超时或总仿真步数耗尽仍未确认时，本次不保存新照片，不报告拍照成功。
旧照片不会被删除，请以本次「照片已保存」提示和文件修改时间判断，而不是只看文件是否存在。
若到点时剩余时间不足，可用 `--num-steps 12000` 延长整段运行；不会重置搜索超时。

这部分已用合成 RGB 和环境集成测试检查，仍需在当前旋转后的柜子场景中验证取景，
再按实际第一视角调整蓝色比例与停车点；不能仅凭颜色占比保证仪表盘可读。

默认空旷巡航上限为 1.2 m/s（入口和 `CommandLimits` 一致）；转弯仍为 0.20～0.25 m/s 上限，
遇障接近为 0.05～0.18 m/s，清晰确认通过速度不超过 0.30 m/s，也不超过当前目标跟随速度。
前进加速度为 0.80 m/s²，减速度保持 1.20 m/s²。速度指令逐渐提升，
并非启动后立即跳到 1.2 m/s；短路段和转弯处不一定达到巡航上限。
1.2 m/s 尚需 OrcaLab 实跑确认步态与避障距离，并非已验证的安全速度；必要时用
`--max-speed 0.6` 降低巡航速度。模型、碰撞保护、近障速度、转弯上限没有放宽。

转向符号统一按机器人正上方俯视解释：正数是左转/逆时针，负数是右转/顺时针。
`rad` 表示目标相对身体的角度差，`rad/s` 表示每秒转多快；1 rad 约为 57.3°。
终端分别显示「路线要求」与「最终指令」，前者可能被避障和平滑限速修改。
网页 `heading` 是世界坐标中的当前身体朝向，`Target error` 是相对目标角度，
`Route request` 是避障前的路线转向要求，`Command` 是最终发送值。
不再用容易误解的 `base_yaw` 标注转向速度；日志频率保持不变。

左侧路径点已恢复为调整前的版本。旧版左线曾完成在线验证，但当前手动 G1 接流与
导航算法仍需结合实际 Layout 重新验证；沿用旧路径点不代表新版本已验证无碰撞。

默认照片目录用 `Path("envs/euler/g1_vision_nav")` 配置，相对项目根目录解析，
不硬编码用户主目录。自定义 `--output` 的相对路径也按项目根目录解析。
生成的默认巡检 PNG 已加入 Git 忽略，不会与源代码一起误提交。

旧的自动生成版本左线已经在线验证并完成视频录制；本次手动 G1 接流版本需重新验证。终点朝向与拍照时机优化留待下一轮。右线命令为：

```bash
python examples/euler/g1_vision_nav/run_factory_navi.py --route right
```

但右线目前属于后续开发，不应在课程中写成“已经验收通过”。可以把它设计成课后作业：
让学员调整 waypoint、障碍阈值和安全恢复参数，并提交路线视频与最终照片。

## 十一、核心代码阅读顺序

建议按数据流阅读，而不是按文件大小阅读：

1. `run_factory_navi.py`：任务入口、路线、已有 Actor 和依赖组装；
2. `config.py`：端口、频率、速度、到达半径；
3. `command_bridge.py`：观测/速度数据类型、限速和平滑，以及向运控发送指令；
4. `point_goal_navigator.py`：`WaypointRoute` 管理路径点，`PointGoalNavigator` 根据实时位姿计算速度；
5. `factory_inspection_navigator.py`：RGB 如何修正主路径；
6. `camera_stream.py`：接收内置流，以及 `CameraPreviewWindow` 网页预览与信息叠加；
7. `g1_camera_stream_env.py`：复用/启动全局采集、取帧、断流等待和最终照片；
8. `g1_vision_nav_env.py`：导航/工厂任务环境、10 Hz 导航与 50 Hz 运控调度，以及 `FactoryReporter` 中文报告；
9. `g1_pick_locomotion_env.py`：29 关节混合执行器适配，以及按仿真时间推进的步态时钟；
10. `safety_monitor.py`：碰撞和摔倒确认、安全停止与恢复。

`envs/euler/g1_vision_nav` 共保留 10 个 Python 文件（包含 `__init__.py`）。
相关类合入同一文件，但保留各自的职责和方法；相机断流、碰撞、摔倒等安全检查未删除。

导航摘要每 100 个控制步输出一次（约 2 秒），相机常规状态每 250 步输出一次（约 5 秒）。成功检查不逐条打印；异常首次出现与恢复及时提示。检查频率和导航/运控频率不因日志节流而降低。

## 十二、验收标准

### 12.1 绿色桌子 Demo

- G1 未跌倒；
- 7070 RGB 帧持续增长；
- 图像中实际观察到绿色桌面；
- 视觉层至少介入一次；
- G1 绕过桌子并进入目标半径。

### 12.2 工厂左线巡检

- G1 依次完成全部左线 waypoint；
- 运行中持续读取实时坐标和 yaw；
- RGB 风险实际改变过导航指令；
- 短暂碰撞可以恢复，连续确认跌倒必须停止；
- 最终距离不超过 `0.20m`；
- `envs/euler/g1_vision_nav/g1_cabinet_left_rgb.png` 存在且不是空白图；
- 保存俯视录屏、第一视角和终端最终结果。

## 十三、常见错误

### 13.1 没有视频或一直等待图像

确认使用 OrcaLab / OrcaGym 26.10.2，头部相机已启用 RGB/彩色传感器并注册，ColorPort 为 7070，
无其他相机占用该端口。使用 manual launch，由 Demo 推进仿真与渲染。
检查终端是否显示复用或开启相机推流；推流开启不等于已收到有效图像，断流时机器人保持站立。
启动前请停止上一份 Demo，避免两个控制程序同时推进仿真。

### 13.2 画面在站立和摔倒之间跳动

检查是否同时启动了 Empty Loop Simulation 和命令行任务。使用 manual launch，只保留
一个仿真推进程序。

### 13.3 关节匹配数量为零

查看报错列出的运行时关节前缀。Actor 名、`agent_names` 和关节前缀必须一致。

### 13.4 RGB 有画面但机器人不避障

先确认 frame index 持续增长，再观察中央颜色占比、阈值和 `latest_mode`。Studio 能显示
画面不等于 Python 一定连接了 7070 WebSocket。

### 13.5 G1 越过 waypoint 后不切换

检查当前点到达半径、过点走廊、路段起点以及实时坐标。最终点必须使用严格到达半径，
不能用中间点的“越过”规则代替。

## 十四、建议授课节奏

| 环节 | 建议时间 | 结果 |
| --- | ---: | --- |
| ORCA 架构与 Layout | 20 分钟 | 学员能解释三个软件层次 |
| 新建并保存 Layout | 25 分钟 | 得到环境 JSON |
| UI 相机与全局采集 | 20 分钟 | 能解释渲染、采集、视频接收的区别 |
| 官方 G1 运控与关节适配 | 30 分钟 | 看懂 29→45 的适配边界 |
| 绿色桌子最小闭环 | 25 分钟 | 理解 RGB 如何改变指令 |
| 工厂左线巡检 | 35 分钟 | 到柜前并保存照片 |
| 日志、视频与复盘 | 15 分钟 | 完成验收记录 |

## 十五、课后扩展

1. 完成并在线验收工厂右线；
2. 把固定颜色检测替换为语义分割；
3. 接入真正的 depth 或点云，实现米制安全距离；
4. 增加多个巡检柜和任务顺序；
5. 为巡检照片增加目标检测或异常识别；
6. 按官方 Legged Gym 流程重新训练 G1 运控，并完成新的关节/观测适配；
7. 将 Layout、配置、视频、照片和 commit 固化为可复现实训发布包。
