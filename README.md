# 松应仿真训练营 · 第二篇：从场景资产搭建到 G1 定点导航

从绿色桌子绕障，到工厂电气柜巡检：用两个循序渐进的 Demo，串起 **场景搭建、相机取流、定点导航、机器人行走与到点拍照**。

本篇复用已有的 G1 ONNX 运控模型，将仿真实时位姿、预设路径点和 RGB 颜色规则组合成导航任务。你将先在简单场景中跑通绕桌闭环，再在工厂场景中完成多路径点的导航到指定位置。

![工厂巡检全景与 G1 头部相机画面](docs/stage2/images/factory-overview.png)

## 资料导航

| 资料 | 入口 |
| --- | --- |
| 第二篇完整技术文档 | [飞书：从场景资产搭建到 G1 定点导航](https://wcnlc0kde55u.feishu.cn/wiki/AnIAwm8ogio7sKkDFQZc1b9Cnef) |
| 第一篇入门教程 | [环境安装、资产与官方示例](https://github.com/Xbotics-Embodied-AI-club/Orcaplayground-G1-routing-inspection/blob/release/26.7.1/docs/tutorial.md) |
| Demo 视频 | [绿色桌子绕障](https://wcnlc0kde55u.feishu.cn/wiki/AnIAwm8ogio7sKkDFQZc1b9Cnef#BZtldaMmwo6pnFxQHhbcHvdpnug) · [工厂电气柜巡检](https://wcnlc0kde55u.feishu.cn/wiki/AnIAwm8ogio7sKkDFQZc1b9Cnef#PW9Rdag28oSvskxsIqtc4eMbnZg) |
| 场景布局文件 | [green_table.json](docs/stage2/layouts/green_table.json) · [factory_navi.json](docs/stage2/layouts/factory_navi.json) |
| 本文操作入口 | [运行准备](#运行准备) · [场景与相机](#场景与相机) · [绕桌前进](#demo-1绿色桌子绕障) · [工厂巡检](#demo-2工厂电气柜巡检) · [FAQ](#常见问题) |
| 官方项目说明 | [OrcaPlayground 官方 README（26.7.1）](https://github.com/openverse-orca/OrcaPlayground/blob/release/26.7.1/README.md) |

视频保留在飞书原文的“仿真视频”章节中；如章节定位未生效，可打开完整文档后定位第四、五章。

## 两个 Demo 与分支

| Demo | 任务 | 最新分支（OrcaLab 26.10.2） | 入口脚本 |
| --- | --- | --- | --- |
| 绿色桌子绕障 | 从桌子南侧出发，识别绿色桌面、绕行并到达北侧目标点 | `feature/demo1-v1-green-table-orcalab-26.10.2` | `examples/euler/g1_vision_nav/run_green_table_crossing.py` |
| 工厂电气柜巡检 | 沿预设路径点前进，结合 RGB 修正运动，到柜前取景拍照 | `feature/demo1-v1-factory-navi-orcalab-26.10.2` | `examples/euler/g1_vision_nav/run_factory_navi.py` |

> 旧版 OrcaLab 26.7.1 代码保留在 `feature/demo1-v1-green-table`（`276dcff`）与 `demo1-v1-factory-navi`（`0142359`）分支。

两个分支共用这份说明，但各自包含不同的任务入口。运行前先切换到对应分支；不需要把两个分支合并，也不需要下载两份仓库。

## 技术路线

上层导航根据机器人位姿和目标点计算运动方向，再利用相机 RGB 中的颜色信息调整速度与转向。底层 ONNX 模型把速度指令转换为 G1 的 29 个本体关节目标，由执行器适配层驱动场景中的 `g1_pick_usda`。

| 层次 | 输入与职责 |
| --- | --- |
| 场景 | OrcaLab 加载 Layout，提供机器人、桌子、货架和电气柜 |
| 感知与状态 | 通过 gRPC 读取实时位姿，通过 RGB 视频流获取头部相机画面 |
| 导航 | 目标点跟随、路径点切换、基于颜色规则的近场避障 |
| 运控 | 复用已训练的 ONNX 模型，执行前进、侧移与转向指令 |
| 任务结果 | 绕过桌子到达目标，或抵达柜前并保存照片 |

<details>
<summary>展开查看分层架构图</summary>

![G1 视觉导航系统架构](docs/stage2/images/navigation-architecture.png)

图中“偏转角”对应的实际控制量是转向角速度 `yaw_rate`。导航层输出速度指令，底层运控模型负责关节动作。

</details>

本案例面向仿真开发入门：位置来自仿真平台，路径点由人工设定，避障和柜前拍照采用颜色规则。它不包含 SLAM、通用目标识别或设备故障诊断；“到点拍照”是模拟巡检流程的一环。

## 运行准备

### 1. 获取课程代码

```bash
mkdir -p ~/SY
cd ~/SY
git clone --branch feature/demo1-v1-green-table-orcalab-26.10.2 \
  https://github.com/Xbotics-Embodied-AI-club/Orcaplayground-G1-routing-inspection.git OrcaPlayground
cd OrcaPlayground
```

这里将本地目录命名为 `OrcaPlayground`，以便与后续命令一致。已有本仓库的用户无需重新克隆。

### 2. 准备开发环境

本分支的 G1 Demo 现按 **Ubuntu / Linux、Python 3.12、OrcaLab 26.10.2 和 OrcaGym 26.10.2** 适配。旧教程和截图基于 26.7.1；旧版复现请切换回 `feature/demo1-v1-green-table`（`276dcff`）或 `demo1-v1-factory-navi`（`0142359`），不要把新版脚本与旧版图形引擎混用。26.11.1 尚未完成现场验证。

图形界面和任务程序均使用升级后的 `orca` 环境，分别在两个终端启动。已有 `orca` 时直接激活；没有时先执行 `conda create -n orca python=3.12`。

```bash
conda activate orca

cd ~/SY/OrcaPlayground
python -m pip install -r examples/euler/g1_vision_nav/requirements.txt
python -m pip check

python -m pip show orca-gym
python -c "import sys; print(sys.executable)"
```

确认 OrcaGym 版本及 Python 路径，运行脚本时使用 `orca` 环境。首次启动新版 OrcaLab 时还需完成其引擎下载；`pip show` 只证明 Python 包版本，不证明图形引擎已更新。此处复用已有运控模型，不需要完整强化学习训练环境或额外克隆 OrcaGym 源码。

本次接口迁移涉及三处：位姿字典读取改用 `query_body_xpos_xmat_xquat`；相机改为查询注册相机、按 RGB 端口启动推流；接收器按新版 12 字节帧头解析 H.264。旧版 `begin_save_video/get_current_frame` 已失效，不再用于启动相机。脚本保持原 ONNX、PD 参数和 1000 Hz 物理步进／50 Hz 运控频率。

### 3. 准备 Layout 文件

仓库内已提供 OrcaLab 26.10.2 **Layout v4.0** 文件（已绑定官方 `Orca` 底图与资产依赖），路径如下：

```text
OrcaPlayground/
└── docs/stage2/layouts/
    ├── green_table.json
    └── factory_navi.json
```

打开 OrcaLab 界面后，通过“文件 → 打开布局”直接打开对应文件即可自动切换到 `Carring` 或 `SimpleMovement_Conveybelt` 底图。下方命令的 `--layout` 参数默认指向此处文件，**仅打印场景路径提示，不会替你加载布局**；当前实际场景由 OrcaLab 界面中打开的 Layout 决定。


## 场景与相机

<a id="-手动拖动资产运行前必做"></a>

### 1. 订阅并同步资产

在 [ORCA 资产中心](https://simassets.orca3d.cn/?lang=zh)订阅飞书教程使用的资产包，并等待 OrcaLab 同步完成。Layout 只描述布局，不能代替对应的资产文件。

| 资产包 | 教程中的用途 |
| --- | --- |
| `g1_pick` | 本次使用的 G1 机器人 |
| `AutoProductionLine_Warehouse` | 工作台、周转箱等仓储资产 |
| `Industry_DataCenter_Plugging_01` | 办公桌、电气柜等资产 |
| `Industry_Workshop_Inspection_01` | 工业电气控制柜等资产 |
| `OfficeSupplies` | 绿色办公桌、货柜等资产 |
| `SimpleMovement_Conveybelt`（官方 `Orca` 版） | 传送带场景、金属桶与纸箱 |
| `SimpleMovement_Screw` | 螺丝刀、储物箱等资产 |
| `新手实例库配套资产`（`OrcaPlaygroundAssets`） | 协作机械臂、办公隔间与储物箱等配套资产 |
| `PlayGroundScene` | 示例场景与机器人资产 |
| `unitree_robots` | 宇树机器人资产 |
| `unitree_g1_southgrid1` | 南方电网赛事配套资产 |

<details>
<summary>查看教程中的资产订阅截图</summary>

![飞书教程中的资产包订阅列表](docs/stage2/images/asset-subscriptions.png)

</details>

### 2. 打开对应场景

终端 A 启动界面：

```bash
conda activate orca
cd ~/SY/OrcaPlayground
orcalab .
```

| Demo | 绑定底图（v4.0 自动切换） | 加载步骤 |
| --- | --- | --- |
| 绿色桌子 | `Carring` | 启动 `orcalab .` 就绪后，通过“文件 → 打开布局”选择 `docs/stage2/layouts/green_table.json` |
| 工厂巡检 | `SimpleMovement_Conveybelt`（`Orca`） | 启动 `orcalab .` 就绪后，通过“文件 → 打开布局”选择 `docs/stage2/layouts/factory_navi.json` |

> 建议先执行 `orcalab .` 待界面完全就绪后再打开布局，不要直接依赖命令行 `--layout` 启动，以免底图未就绪导致机器人未载入物理场景。

<details>
<summary>查看场景选择与 Layout 效果</summary>

**绿色桌子**

![选择 Carring 场景](docs/stage2/images/select-carring.png)

![绿色桌子 Layout](docs/stage2/images/green-table-layout.png)

**工厂巡检**

![选择 SimpleMovement_Conveybelt 场景](docs/stage2/images/select-factory-scene.png)

![工厂巡检 Layout](docs/stage2/images/factory-layout.png)

</details>

确认场景中已有 `g1` Actor，使用 `g1_pick_usda` 资产。本篇直接控制 Layout 中的机器人，无需额外添加第二台；这与第一篇使用的 G1 资产不同。

### 3. 开启头部 RGB 相机

展开大纲中的 **g1 → mujoco_wrap**，打开“递归显示”，在属性面板中找到头部相机：

- 启用头部相机（`head_cam`）的 RGB/彩色传感器，确认相机已注册。下图为旧版 UI，新版不再依赖旧 `IsRecording` 开关。
- 确认 `ColorPort` 为 `7070`，不要让其他**已启用彩色传感器**的相机占用同一端口（`g1_pick_usda` 未启用的 `camera_left`/`camera_right` 虽默认同为 `7070`，脚本会自动过滤忽略）。
- 本篇使用 RGB，脚本不依赖深度流。脚本按 `ColorPort` 查找唯一已启用彩色传感器的相机，只开启推流，不修改视角、分辨率或编码设置；原本已开启的流在退出时保留。

![G1 头部相机开关与 ColorPort 配置](docs/stage2/images/camera-settings.png)

### 4. 进入手动启动模式

点击右上角三角形启动图标，选择 **“无仿真程序（手动启动）”**，点击启动，确认界面进入 Runtime。

![选择无仿真程序手动启动](docs/stage2/images/manual-launch.png)

保持终端 A 和 OrcaLab 窗口运行，在终端 B 启动下方的任务脚本。不要同时运行 Empty Loop Simulation 或另一份控制程序。

| 通道 | 默认端口 | 作用 |
| --- | --- | --- |
| gRPC | `50051` | 仿真状态与控制 |
| RGB 视频流 | `7070` | 头部相机彩色图像 |
| 工厂网页预览 | `8765` | 可选的第一视角展示，不是相机取流端口 |

## Demo 1：绿色桌子绕障

**目标：**G1 从绿色桌子南侧出发，利用实时位姿朝北侧目标点前进，并根据 RGB 颜色信息绕过桌子。

在终端 B 中执行：

```bash
cd ~/SY/OrcaPlayground
conda activate orca
git switch feature/demo1-v1-green-table-orcalab-26.10.2

python examples/euler/g1_vision_nav/run_green_table_crossing.py \
  --layout docs/stage2/layouts/green_table.json
```

> `--layout` 默认即为 `docs/stage2/layouts/green_table.json`，也可直接运行 `python examples/euler/g1_vision_nav/run_green_table_crossing.py`。

[观看绿色桌子 Demo 视频](https://wcnlc0kde55u.feishu.cn/wiki/AnIAwm8ogio7sKkDFQZc1b9Cnef#BZtldaMmwo6pnFxQHhbcHvdpnug) · [查看该分支入口代码](examples/euler/g1_vision_nav/run_green_table_crossing.py)

运行时观察：头部 RGB 能持续取帧，绿色桌子进入视野后导航发生绕行，机器人最终到达目标附近。默认目标坐标为 `(4.7, 0.0)`，可通过 `--goal-x`、`--goal-y` 调整。

该入口默认执行 `4000` 个控制步，不会因到点而立即退出进程；需要提前结束时可按 `Ctrl+C`。
## Demo 2：工厂电气柜巡检

**目标：**沿预设路径点前进，利用 RGB 颜色规则修正运动方向，抵达电气柜附近后取景并保存照片。

先停止上一份 Demo，重新打开 OrcaLab 并选择工厂场景及 `factory_navi.json`，检查头部相机，再进入手动启动模式。终端 B 执行：

```bash
cd ~/SY/OrcaPlayground
conda activate orca
git switch feature/demo1-v1-factory-navi-orcalab-26.10.2

python examples/euler/g1_vision_nav/run_factory_navi.py \
  --layout docs/stage2/layouts/factory_navi.json
```

> `--layout` 默认即为 `docs/stage2/layouts/factory_navi.json`，也可直接运行 `python examples/euler/g1_vision_nav/run_factory_navi.py`。

[观看工厂巡检 Demo 视频](https://wcnlc0kde55u.feishu.cn/wiki/AnIAwm8ogio7sKkDFQZc1b9Cnef#PW9Rdag28oSvskxsIqtc4eMbnZg) · 入口脚本：`examples/euler/g1_vision_nav/run_factory_navi.py`

默认使用左侧路线。第一视角预览默认提供在仿真程序所在机器的 `http://127.0.0.1:8765`，不会自动打开浏览器；不打开网页不影响导航。加入 `--no-camera-window` 可关闭网页服务，RGB 接收和拍照仍会继续。

默认照片路径：

```text
envs/euler/g1_vision_nav/g1_cabinet_left_rgb.png
```

![飞书教程中的电气柜取景效果](docs/stage2/images/inspection-result.png)

程序按到点状态和蓝色柜体规则进行取景与拍照，没有接入 YOLO。请以本次日志中的“电气柜照片已保存，巡检完成”和文件修改时间确认结果，不能仅凭目录里存在旧照片判断成功。拍照后机器人切换为站立，进程继续到设定控制步数结束。


### 常用参数

| 参数 | 适用 Demo | 说明 |
| --- | --- | --- |
| `--addr` | 两者 | gRPC 地址，默认 `127.0.0.1:50051` |
| `--actor-name` | 两者 | 场景 Actor 名称，默认 `g1` |
| `--rgb-port` | 两者 | 头部 RGB 端口，默认 `7070` |
| `--layout` | 两者 | 当前布局文件的提示路径，不负责加载布局 |
| `--num-steps` | 两者 | 控制步数；绿色桌子默认 `4000`，工厂默认 `8000` |
| `--output` | 两者 | RGB 样本或巡检照片输出路径 |
| `--max-speed` | 工厂 | 巡航速度上限；默认 `1.2` m/s，需按实际场景验证，可用 `0.6` 降速复现 |
| `--no-camera-window` | 工厂 | 关闭网页预览服务 |

完整参数见对应入口的 `--help`。文档中的录屏展示已有运行效果；当前场景、相机设置和代码版本的完成情况仍应以实际运行结果为准。

## 常见问题

| 现象 | 排查方向 |
| --- | --- |
| 找不到入口脚本 | 用 `git branch --show-current` 确认分支；两个入口分别位于两个分支 |
| 场景空白或缺失资产 | 检查资产订阅与同步，确认选择了对应初始场景并打开正确 Layout |
| 无法连接 `50051` | 确认 OrcaLab 已进入 Runtime；远程运行时设置正确的 `--addr` |
| 一直等待 RGB | 检查新版引擎、RGB 传感器、相机注册和 `ColorPort=7070`；推流成功不等于已收到有效图像，断流时机器人保持站立 |
| 找不到关节或执行器 | 确认使用 `g1_pick_usda`，Actor 名为 `g1`，不要用第一篇的其他 G1 资产替代 |
| 机器人动作异常、画面跳动 | 检查是否同时开启了多个仿真推进程序；使用手动启动模式，只保留一个 Demo |
| RGB 正常但未绕障 | 检查图像是否持续更新、障碍物颜色是否进入视野；颜色规则不能识别所有障碍 |
| 到柜前但没有新照片 | 查看本次巡检日志、相机画面及文件修改时间；取景未确认时不会报告拍照成功 |

## 继续探索

完成复现后，可以先调整桌子位置、路径点或速度，每次只改变一个因素并观察结果。之后再尝试深度感知、自动路径规划、目标检测。

课程选用 G1，是因为本次资产配置提供相机与可复用运控模型，便于学习完整开发流程，并不代表人形机器人适合所有巡检任务。实际任务仍需依据场景与需求选择机器人和算法。

## 官方资料与致谢

- [第二篇飞书技术文档](https://wcnlc0kde55u.feishu.cn/wiki/AnIAwm8ogio7sKkDFQZc1b9Cnef)
- [第一篇入门资料（release/26.7.1）](https://github.com/Xbotics-Embodied-AI-club/Orcaplayground-G1-routing-inspection/tree/release/26.7.1)
- [OrcaPlayground 官方 README](https://github.com/openverse-orca/OrcaPlayground/blob/release/26.7.1/README.md)
- [OrcaGym](https://github.com/openverse-orca/OrcaGym) · [ORCA 官方文档](https://docs.orca3d.cn/) · [ORCA 资产中心](https://simassets.orca3d.cn/)

本项目基于 OrcaPlayground 和 OrcaGym。感谢上游项目及贡献者，许可证见 [LICENSE](LICENSE)。
