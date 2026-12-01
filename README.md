# 让大模型指挥机器人干活 · Agent-as-Policy

一个**不用采集示范数据、遇到失误能自己补救、跑完还能总结经验**的双臂机器人操作方案：让视觉大模型充当「眼睛和大脑」，负责认目标、看偏差、选动作；由底层控制代码充当「手脚和安全员」，结合深度相机把大模型的意图变成平稳、防碰撞的真实动作。

我们在 **OrcaLab** 仿真环境中以 **Unitree G1 双臂机器人药品分拣**作为验证任务：
- **左臂（侧面夹取）**：把桌上的两只圆柱形药瓶（`calcium`、`melatonin`）放进左侧紫色收纳筐；
- **右臂（从上往下抓）**：把桌上的两只长方形药盒（`herbbox`、`pharyngitis`）放进右侧蓝色收纳筐。

目前已在 **Anthropic（`claude-fable-5-2`）** 与 **DeepSeek-V4.1-Flash（API 模型 ID：`deepseek-flash`）** 两套视觉大模型上完成了全流程闭环验证。

![双臂药品分拣任务场景](docs/assets/medication_sorting/task_scene.png)
> **任务示意图**：Unitree G1 双臂站在工作台前（头部俯视视角）——桌面中间摆着两只圆柱药瓶（粉紫标签 `calcium`、深蓝标签 `melatonin`）和两只长方药盒（宽扁盒 `herbbox`、细长盒 `pharyngitis`）；机器人需要自己看图认出每件药品，用左臂把药瓶归入左侧紫筐，用右臂把药盒归入右侧蓝筐。

---

## 1. 为什么用这套方案？（三种做法对比）

在同一个双臂分拣场景里，我们先后试过**写死坐标的固定脚本**、**端到端模仿学习（采集 20 条共 21.9 万帧示范轨迹训练策略网络）**，最后做成了现在的 **Agent-as-Policy** 闭环方案。三者实测对比如下：

| 对比项 | 写死路线的固定脚本 | 端到端模仿学习（ACT / $\pi_{0.5}$） | 本方案：Agent-as-Policy |
|---|---|---|---|
| **前期准备成本** | 不用训练，但换个位置就得重写代码 | 要先录 20 条示范（5.35 GB）+ 显卡训练约 2.5 小时 | **0 条示范、0 分钟训练**（新场景只需标定一次相机） |
| **实际分拣结果** | 4/4（前提是物体丝毫不能歪） | **0/4**（20 条数据量太少，稍微偏一点就会卡住不动） | **4/4 全部入筐**（`claude-fable-5-2` 与 `DeepSeek-V4.1-Flash` 均跑通） |
| **跑完一轮用时** | 约 3.7 分钟（220 秒，不用等模型思考） | 5 分钟超时未完成 | **`claude-fable-5-2`：9 分 41 秒（581 秒）**<br>**`DeepSeek-V4.1-Flash`：12 分 30 秒（750 秒）** |
| **失误后能不能补救** | 不能（抓滑或碰歪就直接失败） | 不能（一旦偏离见过的数据就会原地乱抖） | **能**（点偏重找、抓空重抓、被挡住自己绕开） |
| **能不能越跑越稳** | 不能 | 得重新录数据、重新训练 | **能**（自动记下上次在哪跌倒，下一轮提前提醒模型） |
| **换物品 / 换模型** | 重写代码 | 重录数据并重新训练 | 改几行 `yaml` 配置；一行命令切换不同大模型 |

### 大模型和代码怎么分工？

| 谁来干 | 负责什么 | 为什么要这样分 |
|---|---|---|
| **视觉大模型** | 看桌面有哪些药、点出目标中心、看画面决定往哪边微调、被挡住时决定怎么绕 | 看图理解能力强，出现意外能临场换办法，换新物品也不用重新训练 |
| **深度相机与控制代码** | 用深度相机算出真实桌面距离、帮夹爪对准并测算还差多远、规划不撞桌不撞筐的路线 | 大模型看图指方向很准，但猜“具体差几厘米”容易失准；把精确距离和防碰撞交给代码最稳妥 |

整个过程中，大模型不需要输出任何复杂的三维坐标或关节角度，只需要从 **8 个简单的动作词**（`grasp` 抓住、`forward` 往前伸、`backward` 往后退、`left` 往左、`right` 往右、`retreat` 撤回、`aligned` 对准了、`skip` 跳过）里做选择。

---

## 2. 跑完一轮要多久？时间都花在哪了？

下面是两个大模型把 4 件药品全部分拣入筐的真实耗时统计：

### 2.1 两个模型的总用时

| 启动后端 | 模型名称 | 完成数量 | 总用时 | 平均每件用时 | 看图问答次数 |
|---|---|---:|---:|---:|---:|
| `--backend anthropic` | `claude-fable-5-2` | **4 / 4** | **581 秒（9 分 41 秒）** | 约 145 秒 | 约 35 次 |
| `--backend deepseek` | `DeepSeek-V4.1-Flash`（`deepseek-flash`） | **4 / 4** | **750 秒（12 分 30 秒）** | 约 188 秒 | 约 34 次 |

### 2.2 时间去向拆解

机械臂本身的运动速度可以按需调快，但与一气呵成跑完的固定轨迹脚本不同，Agent 需要在每个关键节点**“走一步 → 停稳拍图 → 等待大模型看图判断下一步”**。两套模型在五个环节的具体耗时去向如下：

| 环节 | `claude-fable-5-2` | `DeepSeek-V4.1-Flash` | 耗时拆解说明 |
|---|---:|---:|---|
| **① 大模型多视角看图与推理** | **87.1 秒（15.0%）** | **250.2 秒（33.4%）** | 每件药约 8~9 次看图决策（全程约 35 次）。`claude-fable-5-2` 单次约 `2.5 秒`；`DeepSeek-V4.1-Flash` 因带内部思考链（Reasoning Tokens），单次看图思考需 `5~7 秒`（两套模型总用时相差近 3 分钟主要就差在这里） |
| **② 分步闭环移动与停稳采样** | **352.6 秒（60.7%）** | **365.8 秒（48.8%）** | 包含机械臂轨迹执行，以及微调阶段“小步移动 → 停稳消除画面抖动 → 实时拍图”的分步闭环开销（动作速度本身可按需调快） |
| **③ 放药后张爪拔手与归位** | **93.5 秒（16.1%）** | **86.0 秒（11.5%）** | 4 件药共 4 次归位（每次约 `22 秒`）：松手后先竖直往上拔出筐口，到了高处再收爪退回原位 |
| **④ 夹爪三段闭合与试抬校验** | **31.6 秒（5.4%）** | **31.7 秒（4.2%）** | 按 `0.4 → 0.7 → 1.0` 分步合拢并原地试抬 3cm 检验是否抓牢（单次约 `4.7 秒`） |
| **⑤ 落筐静置与拍照确认** | **16.1 秒（2.8%）** | **16.1 秒（2.1%）** | 每次松开夹爪后静置约 `4 秒`，等药品在筐底彻底停稳后再拍照由模型做最终入筐确认 |

---

## 3. 系统框架与几个好用的实战小设计

![Agent-as-Policy 系统框架图](docs/assets/medication_sorting/framework.png)
> **系统框架图**：由「① 任务配置 → ② 多视角相机与深度测距 → ③ 视觉大模型做选择（只用 8 个简单动作词）→ ④ 安全校验与机械臂执行 → ⑤ 失误反馈与经验总结」组成闭环。

为了让两个不同的大模型都能稳定做到 `4/4` 成功，我们在工程上做了四个非常管用的实用设计：

1. **开启头部深度相机辅助对准（解决“斜看有偏差”和“左右来回晃”）**
   - **消除高药瓶的斜视偏差**：机器人头顶相机是斜向下看桌面的。药瓶有 11 厘米高，大模型点在瓶身正中间时，如果只按桌面高度去算位置，算出来的点会比真实药瓶偏远三四厘米。开启**深度相机**直接读取瓶身离镜头有多远后，定位误差缩小到了 **5 毫米左右**。
   - **横向一步移正 + 告诉模型还差多远**：大模型很会看“偏左还是偏右”，但让它猜“具体往左挪几厘米”经常一下挪过头，变成一左一右来回折腾。我们直接用深度相机测出的目标位置对比当前夹爪位置，**横向一步平移对准正中间**，同时量出指尖离药瓶还差几厘米直接提示给模型，模型只需要专心往前伸到位就能稳稳抓住。

2. **防刮碰靠近与“先抬高 3 厘米试试”**
   - **先移到目标上方再张爪**：机械臂初始位置离收纳筐很近，原地张开大夹爪很容易撞到筐沿；改成先收拢着爪子平移到药品正上方，再张开爪子往下探。
   - **够不着时自动缩小步子**：微调往前伸时，如果一步迈太大超出了手臂能伸到的极限，不会直接卡死报错，而是自动把这一步缩短一半再试，尽量够到能抓住的最深位置。
   - **夹住后先试抬一下**：夹爪合拢后不会马上往筐那边跑，而是先原地往上抬高 3 厘米——确认药瓶真的跟着手一起离桌了才开始搬运；万一没夹住滑掉了，当场张开爪子重新对准再抓（最多给 3 次机会）。

3. **同筐自动错开位置 + 伸进筐里轻放 + 竖直拔手**
   - **放第二件时自动往空位挪**：往同一个筐里放第二件药时，会自动往空着的那半边偏一点；即使两件药挨在一起、或者第二件轻轻压在第一件上面，只要稳稳落在筐壁围住的范围内都算成功。
   - **往下探低一点再松手**：确认对准筐口后，夹爪会顺势往筐里平稳下探几厘米、离筐底近一点再松手，避免从高处抛下去把药瓶摔弹出来；松手后保持张爪原路竖直往上拔出筐口，到了高处再收爪回家，绝不把刚放好的药盒重新夹出来。

4. **自动复盘上次为什么失败（越跑越懂事）**
   - 每次运行都会把全过程记在 `agent_out/` 文件夹里。如果上一轮在哪一步卡住了（比如把左边药瓶点成了隔壁药盒，或者还没伸到位就提前合爪抓空了），下一轮启动时程序会自动把上次的教训总结成一句直白的提醒塞进提示词里，帮大模型避开同一个坑（第一次跑、还没有历史文件夹时会自动跳过，不会报错）。

---

## 4. 环境准备

### 4.1 软硬件要求

| 项目 | 要求 |
|---|---|
| **OrcaLab** | ORCA Lab 开发者版（免费），登录账号后订阅下方 **4 个资产包** |
| **Python** | Python 3.12（推荐用 Conda 管理） |
| **显卡** | 能流畅运行 OrcaLab 画面即可；本项目物理计算跑 CPU，大模型走云端 API |

官方下载与文档：
- OrcaLab 下载：<https://www.orca3d.cn/download/>
- OrcaLab 文档：<https://docs.orca3d.cn/>
- OrcaGym 仓库：<https://github.com/openverse-orca/OrcaGym>

### 4.2 四步配好环境

**① 克隆本仓库并安装 Python 依赖**

```bash
# 1. 克隆本仓库对应分支并进入根目录
git clone -b handoff/medication-sorting https://github.com/JasonZhw/OrcaPlayground.git
cd OrcaPlayground

# 2. 安装项目运行依赖（以下两种方式任选其一即可）
# 方式 1（推荐）：直接复用已安装 OrcaLab 的 orcalab 环境（依赖版本已严格对齐，不会覆盖或影响 OrcaLab）
conda activate orcalab
pip install -r examples/euler/medication_sorting/requirements.txt

# 方式 2（可选）：若希望与 OrcaLab 客户端环境完全隔离，可新建独立虚拟环境
conda create -n med_agent python=3.12 -y && conda activate med_agent
pip install orca-gym==26.9.1 websockets -r examples/euler/medication_sorting/requirements.txt
```

**② 安装 OrcaLab、订阅 4 个资产包并导入场景**

打开并登录 OrcaLab，在资产商店搜索并订阅下载以下 **4 个资产包**（缺一不可）：

| 资产包名称 | 里面有什么 |
|---|---|
| `NursingHome` | 房间、工作台桌面、背景家具 |
| `unitree_g1_gripper` | Unitree G1 双臂带夹爪机器人 |
| `AutoProductionLine_Warehouse` | 左侧紫色收纳筐、右侧蓝色收纳筐 |
| `Medical` | 桌上的 4 件目标药瓶与药盒 |

订阅完成后，在 OrcaLab 里导入刚克隆下来的场景布局文件 [`docs/assets/medication_sorting/drag_classfication.json`](docs/assets/medication_sorting/drag_classfication.json)，就能一键摆好和演示图完全一致的桌面与药品。

**③ 配置大模型 API 密钥（配任意一个即可）**

在仓库根目录新建一个 `.env` 文件（已在 `.gitignore` 中忽略，不会误传上网），填入你手头有的模型密钥即可（**不需要同时配齐，配哪一个就能用哪一个**）：

```bash
cat > .env <<'EOF'
# 方式一：Anthropic / Fable 后端
FABLE_API_KEY=sk-ant-xxxxxxxx
FABLE_MODEL=claude-fable-5-2
FABLE_BASE_URL=https://api.anthropic.com

# 方式二：DeepSeek 视觉后端（DeepSeek-V4.1-Flash，API 模型 ID 填 deepseek-flash）
DEEPSEEK_API_KEY=sk-xxxxxxxx
DEEPSEEK_MODEL=deepseek-flash
EOF
```

如果你用的是其它兼容 OpenAI 接口的视觉模型（如 Qwen-VL、GPT-4o 等），在 `.env` 里填上 `OPENAI_BASE_URL`、`OPENAI_API_KEY`、`OPENAI_MODEL` 即可。

> **关于模型能力边界的说明（接口兼容 ≠ 闭环包过）**：
> 虽然代码在接口层支持任意兼容 OpenAI 的多模态端点，且 `--selfcheck` 会自动识别 `.env` 中配置的 API 测试连通性，但**接口能调通并不保证任意视觉模型都能跑完 `4/4` 分拣闭环**。本项目目前已实测验证 **`DeepSeek-V4.1-Flash`（`deepseek-flash`）** 与 **`Anthropic claude-fable-5-2`** 可稳定完成 `4/4` 闭环；接入其它模型更适合作为具身空间推理能力的横向对比实验。近期多项针对多模态大模型作为机器人策略（VLM-as-Robot-Policy）的权威评测给出了定量解释：
> - **EmbodiedBench（ICML 2025 Oral｜[论文 arXiv:2502.09560](https://arxiv.org/abs/2502.09560)｜[GitHub 仓库](https://github.com/EmbodiedBench/EmbodiedBench)）**：在 1,128 个具身任务上的评测表明，通用视觉大模型普遍存在**“高层语义规划强、底层物理操作弱（Top-Heavy Competence）”**的能力断层——即便如 GPT-4o 在全基准平均成功率也仅为 **28.9%**，在底层机械臂操作赛道（`EB-Manipulation`）失分最重；核心瓶颈在于**三维空间感知（Spatial Awareness）不足**，难以仅凭 2D 画面准确估计相对距离，且容易在全局俯视图与手腕第一视角（Ego-centric View）切换时混淆空间方位。
> - **VLABench（长周期语言条件操作基准｜[论文 arXiv:2412.18194](https://arxiv.org/abs/2412.18194)｜[GitHub 仓库](https://github.com/OpenMOSS/VLABench)）**：对 100 类长周期机械臂任务的评测归纳了 VLM 策略的两大典型失效模式——**“语义理解与细粒度空间定位脱节（Semantic-Spatial Disconnect）”**（模型能看懂目标大致区域，但像素级指点经常偏离真实交互中心）以及**“长周期误差累积（Long-Horizon Error Cascading）”**（在 30+ 步闭环中，单步前后/左右相对方位误判或在夹爪未到位时提前下令合爪 Premature Grasp，会导致后续状态逐级偏离直至任务失败）。
> - **Code as Policies（Google Research, ICRA 2023｜[论文 arXiv:2209.07753](https://arxiv.org/abs/2209.07753)｜[GitHub 仓库](https://github.com/google-research/google-research/tree/master/code_as_policies)）**：论证了大模型不应直接裸输出底层连续控制量或精细三维坐标，而应将高层语义/符号决策与底层确定性几何感知、控制原语（Control Primitives）解耦——这也是本项目引入“头部深度相机三维反投影 + 横向一步对中辅助 + 8 个离散动作词与安全栅栏”来弥合通用视觉模型空间短板的核心依据。

**④ 启动 OrcaLab 场景**

在 OrcaLab 顶部菜单栏点击「文件 → 打开布局」导入上述 `drag_classfication.json`，将启动方式选择为 **「无仿真程序（手动启动）」**，再点击界面上方的 **「▶ 运行（Play）」** 按钮使场景处于运行状态，即可通过下方的 `--selfcheck` 一键检查端口、相机画面和模型是否全部就绪。

---

## 5. 开始运行

### 5.1 常用启动命令

```bash
cd OrcaPlayground
conda activate orcalab

# 1. 运行前自检（机器人不动，自动检查依赖、仿真连接、三路相机画面与你配置的 API Key）
python examples/euler/medication_sorting/main.py --selfcheck

# 2. 直接开始分拣（未指定 --backend 时，会自动选用你在 .env 里配置好的模型）
python examples/euler/medication_sorting/main.py

# 3. 如果 .env 里配了多个模型，也可以手动指定用哪一个跑：
python examples/euler/medication_sorting/main.py --backend anthropic
python examples/euler/medication_sorting/main.py --backend deepseek
```

### 5.2 命令行可选参数

| 参数 | 作用说明 |
|---|---|
| `--selfcheck` | 不移动机械臂，逐项检查环境、相机画面与 `.env` 中已配置的模型是否可用 |
| `--backend anthropic\|deepseek\|openai` | 手动指定使用哪家视觉大模型（不填则按 `.env` 自动选择） |
| `--task <file>` | 任务配置文件路径（默认 `tasks/medication_sorting.yaml`） |
| `--homography <file>` | 相机桌面标定文件路径（默认 `layouts/homography.json`） |
| `--output <dir>` | 运行记录与经验总结保存目录（默认 `./agent_out`） |
| `--list-bodies` | 打印当前场景里所有可移动物体的名字、位置与长宽高 |
| `--calibrate` | 换了新场景或挪了机器人后，重新标定一次相机与桌面的对应关系 |
| `--full-body` | 使用未精简的全身模型（默认只算双臂物理，速度约快 2.8 倍） |

### 5.3 运行记录保存在哪？

每次运行都会在 `agent_out/` 下新建一个按时间命名的文件夹，不会覆盖以前的记录：

```text
agent_out/
├── lessons.json                     自动总结的历史失误教训与高成功率经验
└── 20261129T201822Z_ebca3bf1/
    ├── episode_result.json          这一轮每一步做了什么、最终有几件成功入筐
    ├── plans.json                   机械臂每一段移动的轨迹记录
    └── motion_context.json          最近一次动作的现场快照（方便出问题时排查）
```

当 `episode_result.json` 里的 `"status"` 显示为 `"complete"` 时，就代表 4 件药品已经全部分拣入筐并核验通过。

### 5.4 如果换了新桌子或新场景怎么重标相机？

仓库已经带好了当前场景的标定文件，**平时只是在桌面上挪动药瓶、药盒的位置，完全不需要重新标定**。只有当你换了全新场景、或者移动了机器人站立位置时，才需要跑一次自动标定：

```bash
# ① 看看场景里有哪些物体的名字可以用
python examples/euler/medication_sorting/main.py --list-bodies

# ② 挑一个显眼好认的物体，程序会自动把它挪到桌面十几个点拍照完成标定（结束后自动放回原处）
python examples/euler/medication_sorting/main.py --calibrate \
  --ref-body "<物体名字>" --ref-desc "<物体的外观描述>" \
  --homography layouts/<新标定文件名>.json

# ③ 之后带上新标定文件运行即可
python examples/euler/medication_sorting/main.py --homography layouts/<新标定文件名>.json
```

---

## 6. 目录与文件一览

```text
examples/euler/medication_sorting/
├── main.py          程序入口：读取 .env、连接三路彩色相机与头部深度流、环境自检
├── agent.py         主流程编排：加载上次经验 → 看图找药 → 安全靠近 → 深度辅助对准抓取 → 放进筐里 → 缩回原位
├── tools.py         动作工具箱：看图点击、深度辅助横向对中与测距、小步微调、分步夹紧与筐内轻放
├── lessons.py       跨轮经验本：自动检查上次运行卡在哪里，总结成提示词喂给下一轮
├── failures.py      失误翻译器：把底层报错翻译成大模型能听懂的中文补救提示
├── geometry.py      空间几何计算：推算侧握/顶握姿势、搬运安全高度、判断东西有没有落进筐里
├── planning.py      路线规划器：计算手臂关节怎么动才能既够得着目标、又不会撞到桌子和收纳筐
├── execution.py     底层执行器：推进物理仿真、控制夹爪开合、放完药后安全拔手回家
├── grounding.py     像素转位置：结合桌面标定与深度相机距离，把画面上的像素点换算成真实三维位置
├── scene.py         场景与碰撞管理：加载场景物体、设置指尖防滑摩擦与接触规则
├── task.py          任务读取：从 yaml 配置文件读取要抓哪些物品、分别放进哪个筐
└── model_trim.py    模型瘦身：只保留双臂参与计算，让规划和仿真跑得更快
```

常用配置文件：
- [`tasks/medication_sorting.yaml`](tasks/medication_sorting.yaml)：写明了要抓哪几件药、长什么样、用哪只手抓、放进哪个筐；
- [`layouts/homography.json`](layouts/homography.json) / [`layouts/camera.json`](layouts/camera.json)：已标定好的头部相机位置转换参数；
- [`docs/assets/medication_sorting/drag_classfication.json`](docs/assets/medication_sorting/drag_classfication.json)：OrcaLab 场景导入文件。

---

## 7. 常见问题与当前局限

### 常见问题

| 遇到什么情况 | 怎么解决 |
|---|---|
| `--selfcheck` 提示端口未监听 | 检查 OrcaLab 是否已经打开、导入了药品分拣场景并处于运行状态 |
| 自检提示「没抓到任何帧」 | 相机画面流还没准备好，在 OrcaLab 里重新加载一次场景再试 |
| 点击找药老是偏得很远 | 检查导入的场景是否和默认布局一致；确认 `.env` 里填的模型支持输入图片 |
| 上一轮测试把桌上的筐或药撞歪了 | 在 OrcaLab 界面上方点击「■ 停止」再重新点击「▶ 运行」即可恢复初始摆放（若在编辑态手动拖动过布局，可通过「文件 → 打开布局」重新加载） |

### 当前局限说明

- **目前仅在仿真环境验证**：所有测试均在 OrcaLab 仿真中完成，还没有部署到真实的物理机器人上；
- **部分判断仍借助了仿真里的物体信息**：虽然找位置、横向对准和测算抓取距离已经用上了**深度相机**，但药盒的摆放朝向以及最终“算不算掉进筐里”目前还是直接读了仿真环境里的物体外框信息；如果以后上真机，这部分需要换成深度点云识别；
- **换全新种类的物品时**：换形状差不多的瓶子、盒子只需改 [`tasks/medication_sorting.yaml`](tasks/medication_sorting.yaml)；如果要抓形状差异特别大的新物品，还需要在几何与场景配置里微调一下抓取高度和物体名称匹配规则。
