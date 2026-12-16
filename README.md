# Microduck 鸭子本机独立版：机票识别与全能语音交互助手（Rust）

[![CI](https://github.com/jiangdengke/microduck-ticket-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/jiangdengke/microduck-ticket-assistant/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/jiangdengke/microduck-ticket-assistant)](https://github.com/jiangdengke/microduck-ticket-assistant/releases)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Target](https://img.shields.io/badge/target-ARM64%20(Radxa%20ZERO%203W)-orange)](.cargo/config.toml)

直接运行在 Microduck 鸭子本机（Radxa ZERO 3W / Debian ARM64）上的 **Rust 原生单二进制**全能语音与视觉交互系统，与官方固件栈（`robotd` / `mediad` / `padd` / `tofd`）深度融合，开机自启、零 `.venv`、脱离电脑与手柄即可独立工作。

---

## 核心功能总览

### 1. 远场降噪收音与三层智能路由
- **HAT 硬件采集 + 实时频域降噪 + Silero ONNX VAD**：通过 ALSA（`plughw:aic3104`）提取板载右声道（`Mic3R`）16kHz 音频，自动开启 `aic3104` 硬件高通滤波（`ADC HPF`）；内置纯 Rust 256 点 STFT + Ephraim-Malah 维纳滤波实时压制舵机与风扇稳态噪声；经 `ort` 动态加载板载 `libonnxruntime.so` 运行内嵌 `silero_vad.onnx`（缺失自动回退能量 VAD），并在行走/转向时动态抬高步态抗噪门限，抑制脚步声误触发。
- **阿里云百炼流式 ASR + 1 槽排队防丢指令**：基于 `reqwest`（`rustls`）调用 `qwen3-omni-flash` 流式 SSE 快速转写，支持 1 槽语音排队，动作执行中继续说下一句不丢失。
- **待机静默拦截 + 25 秒唤醒连续对话窗口**：
  - **平时待机不插嘴**：未唤醒且非显式指令的旁人/办公室闲聊（及空文本/括号元文本）在 ASR 后 **0ms 直接静默丢弃**，不调大模型也不乱报错。
  - **喊一次连聊 25 秒**：喊「小鸭」（容错同音「小安 / 小雅 / 小丫」）零延迟播放启动预热的「在呢！」并开启 **25 秒连续对话窗口**，窗口内可自然多轮连聊无需反复喊唤醒词；说「安静 / 闭嘴 / 没事了 / 退下 / 拜拜」**0ms 立刻静默闭窗**。
  - **0ms 本地高频直通 + 快速大模型兜底**：常见指令（转向、前进/后退、坐下/站起、跟随/过来/看着我、停下、翻滚、跳舞、你过来啊、使能/卸力）及上下文追问（「再转一点 / 再走一点 / 再来一次」）**0ms 本地直通**；复杂语义与连招由百炼 `qwen-flash`（或任意 OpenAI 兼容模型）Function Calling 路由。

### 2. 自然口语对话、多轮记忆与实时张嘴对口型
- **开口拌嘴 + 无声微表情并发联动**：支持 `reply_and_react` 以 6~24 字活泼口语回复用户并同步叠加无声微表情，保留最近 **6 轮（90s TTL）** 对话上下文；跟随或眼神追踪期间说话不打断视觉锁定。
- **双引擎原生 Rust TTS + Symphonia 内存解码**：
  - 默认内置原生 Rust **`Edge-TTS`**（对齐 `edge-tts 7.4.2` `Sec-MS-GEC` v2 协议与 403 时钟偏移自动校准，免费免密，支持单次动作音色/语速覆盖）；
  - 同时内置原生 Rust **阿里云 DashScope CosyVoice WebSocket** TTS（复用 `DASHSCOPE_API_KEY`）；
  - 纯 Rust **`symphonia`** 内存解码 MP3 为 PCM16 后经 `aplay` 播报，播报期间自动抑制 VAD 防自说自听。
- **实时张嘴对口型**：按播报音频 RMS 音量包络实时经 `/run/padd/ai-mouth` 驱动鸭嘴同步张合，结束后自动闭嘴（未使能时自动静默跳过）。

### 3. 机票视觉识别与 V17 休息室精准测距
- **按需唤醒抓拍不抢相机（`mediad`）**：通过 `ws://127.0.0.1:8443` 申请临时唤醒租约、经 `/run/mediad/media.sock` 等待自动曝光稳定后从 `http://127.0.0.1:8080/frame` 拉取转正 PNG，不占用 `/dev/video0`，平时自动休眠降温。
- **并行预热提示 + 云端视觉识别**：命中机票词瞬间并行播放预热提示音与相机抓拍；自动路由至 **百炼智能体应用 API** 或 **视觉大模型**（默认 `qwen3-vl-plus`，亦支持自定义 OpenAI 兼容视觉网关）。
- **确定性本地测距与隐私播报**：内嵌 **V17 国内休息室** 30 个登机口与 5 个周边地标距离表（支持 `.json` / `.xlsx` 热替换），播报敬语、航班号、航站楼、登机口、规范中文登机时间与精确步行米数/分钟数，默认隐藏起降地与座位号保护隐私。

### 4. 端侧视觉追踪、激光寻人与高帧持续跟随
- **眼神追踪（`EyeTrack`）**：内嵌轻量 **YuNet ONNX（227KB）** 人脸检测，原地不动脚，4 轴头颈平滑锁定人脸注视，凑近触发激光 ToF 害羞互动。
- **喊小鸭过来（`ComeToMe`）**：视觉寻人 → 转向对准 → 迈步走近，结合头顶 **VL53L5CX 8×8 激光 ToF（15Hz）** 与视觉人脸高度双保险在安全距离（~42cm）自动停步打招呼。
- **持续跟随（`FollowMe`）**：内嵌 **RangiLyu NanoDet-Plus-m 320×320** 端侧人体背影/全身检测 + **14Hz ToF 帧间融合闭环**，支持弯道顺滑跟走、`<70ms` 贴脸急刹、近距离自动原地等待（`<= 60cm`）与迈步即刻续跟（`>= 75cm`），并支持随时语音 **0ms「停下 / 别跟了」** 急停。

### 5. 全身动作联动、自定义编排与多步连招
- **官方原生动作全接入**：直连 `/run/robotd.sock` 动态读取 **13 项官方表情**、**7 项身体技能**（翻滚、左/右脚踢、滑轮站立、装死、低头捡物、起坐切换）、**4 轴头部姿态**、**身体姿态**与**校准行走/原地转向**。
- **5 项自定义全身编排动作**：内置平滑余弦插值关键帧编排——**鞠躬欢迎**（`bow_welcome`，附「欢迎光临！」）、**左右张望**（`look_around`）、**害羞**（`shy`）、**跳舞扭屁股**（`dance_wiggle`）、**沈腾经典「你过来啊」嘲讽**（`taunt_come_here`，原地三连勾头招手 + 同步男声对口型喊话）。
- **多步连招编排（`run_sequence`）**：一句话顺序执行 2~8 步复合动作（如「先坐下，然后翻滚一下，然后再坐下」），坐姿接站立动作时自动插入起身衔接。
- **安全闸门、工作/休闲双模式与免手柄电源控制**：
  - **工作模式（`work`，开机默认，桌面防跌落）**：仅允许脖子以上动作（13 项官方表情、9 项聊天微表情、4 轴头部姿态、张嘴对口型、原地眼神追踪）+ 查机票 + 自然对话 + 使能/卸力；所有走动、转向、跟随、过来找我、坐站与全身技能/自定义编排动作自动拦截并礼貌提示切换。
  - **休闲模式（`leisure`）**：说「切换休闲模式」或调用 `POST /robot/mode` 一键解锁走动、跟随、坐站、翻滚与自定义全身编排；说「切换工作模式」即时切回桌面安全态并自动停止跟随/行走。
  - 全程遵守 `padd` 实体手柄优先抢断租约与 HOME/力矩/策略校验；支持同音容错的**语音两步使能**（含上力前安全语音提示）与 **0ms 紧急卸力**。

### 6. 局域网 HTTP 控制接口（`:8095`）
- 内置 `axum` 局域网控制服务，暴露抓图、语音播报、机票触发、工作/休闲模式切换、使能/卸力、单步动作、多步连招、自然语言路由与视觉追踪等全部 **18 个 HTTP 接口**，方便跨服务与同事直接联调。
- 完整接口参数、`tool` 清单与 `curl` / Python 联调示例请直接查看 **[docs/http-api.md](docs/http-api.md)**。

---

## 常用语音口令速查

| 场景 | 示例口令 | 响应机制 |
| :--- | :--- | :--- |
| 唤醒 / 连续聊天 | 「小鸭」「小鸭，讲个笑话」「那你再猜猜」 | 0ms 回「在呢！」并开启 25s 对话窗口，窗口内免唤醒多轮连聊 |
| 立即闭嘴 | 「安静」「闭嘴」「没事了」「退下」「别乱接话」 | 0ms 立即关闭对话窗口，静默不回嘴 |
| 机票识别 | 「帮我看下机票」「查登机口」「扫一下登机牌」 | 0ms 触发抓拍 → 视觉识别 → V17 测距 → 对口型播报 |
| 模式切换 | 「切换休闲模式」「进入工作模式」「桌面模式」「娱乐模式」 | 0ms 即时切换工作/休闲模式；切回工作模式自动停止行走与跟随 |
| 行走与微调 | 「往前走两步」「向右转」「向后转」「再转一点」「再来一次」 | 休闲模式 0ms 本地直通（工作模式下自动拦截并礼貌提示切换） |
| 视觉追踪与跟随 | 「看着我」「过来找我」「跟着我走」「别跟了 / 停下」 | 0ms 启停 `EyeTrack` / `ComeToMe` / `FollowMe` |
| 特色动作与连招 | 「鞠躬欢迎」「跳舞扭屁股」「你过来啊」「先坐下再翻滚再坐下」 | 自定义全身编排 / `run_sequence` 自动起坐衔接 |
| 免手柄使能 / 卸力 | 「小鸭使能 / 小鸭启动」「小鸭卸力 / 取消使能」 | 双保险两步上力归位（含同音容错）/ 0ms 急停断力矩 |

---

## 端到端业务流程图

![机票识别语音助手端到端流程图](docs/architecture-flow.svg)

<details>
<summary>查看 / 编辑 Mermaid 流程图源码（docs/architecture-flow.mmd）</summary>

```mermaid
flowchart TD
    subgraph S1["① 感知输入、实时降噪与三层路由"]
        Mic["HAT 麦克风 + STFT 降噪 + Silero VAD<br/>右声道 HPF · 维纳滤波压噪 · 行走步态动态抗噪门限"]
        ASR["阿里云百炼 ASR<br/>qwen3-omni-flash 转写 · 1 槽排队防丢指令"]
        HTTP["局域网 HTTP :8095<br/>/frame · /speak · /trigger · /robot/* · /robot/track/*"]
        Router(["三层意图路由（0ms 拦截直通 + 快速大模型）<br/>待机静默拦截 · 25s 唤醒对话窗口 · 0ms 高频/追问直通 · qwen-flash 多轮路由"])
    end

    subgraph S2["② 四大业务编排通道"]
        Ticket["机票视觉识别<br/>mediad 按需抓拍 → 视觉模型<br/>隐私话术 + V17 测距查表"]
        Custom["自定义全身编排 & 多步连招<br/>鞠躬欢迎 · 跳舞 · 张望 · 害羞 · 你过来啊<br/>run_sequence 自动起坐衔接"]
        Track["视觉追踪、寻人与持续跟随<br/>YuNet 人脸（眼神追踪 / 过来找我）<br/>NanoDet-Plus-m 320 人体 + 14Hz ToF 持续跟随"]
        Native["自然对话 · 官方动作 · 使能控制<br/>reply_and_react 开口拌嘴 + 6 轮记忆 + 预热「在呢！」<br/>13 表情 / 7 技能 · 同音使能 / 0ms 急停卸力"]
    end

    subgraph S3["③ 安全闸门与双路同步输出"]
        Speech["语音播报 + 实时张嘴对口型<br/>Edge-TTS（单次音色覆盖）/ CosyVoice<br/>RMS 音量包络驱动鸭嘴 · 播报抑制收音"]
        Gate["ActionGate 安全闸门 + 传感器租约<br/>HOME / 力矩校验 · padd 动态租约与手柄抢断<br/>/run/padd/ai-input & ai-mouth · tofd 15Hz"]
    end

    RobotD(["robotd 实体驱动（/run/robotd.sock）<br/>全身舵机 · 头部 4 轴 · 鸭嘴同步 · 步态与技能执行"])

    Mic --> ASR --> Router
    HTTP --> Router

    Router -- "机票词 / scan_ticket" --> Ticket
    Router -- "自定义动作 / 连招" --> Custom
    Router -- "看着我 / 过来 / 跟着我" --> Track
    Router -- "唤醒对话 / 动作 / 使能" --> Native

    Ticket --> Speech
    Custom -. "欢迎 / 嘲讽台词" .-> Speech
    Native -. "口语回复 / 唤醒应答" .-> Speech
    Custom --> Gate
    Track --> Gate
    Native --> Gate

    Speech -. "嘴部开度同步" .-> RobotD
    Gate -- "受控动作指令" --> RobotD

    classDef entry fill:#eff6ff,stroke:#3b82f6,color:#1e3a8a
    classDef router fill:#eef2ff,stroke:#4f46e5,color:#312e81
    classDef lane fill:#f8fafc,stroke:#64748b,color:#0f172a
    classDef output fill:#ecfdf5,stroke:#10b981,color:#064e3b
    classDef hw fill:#fff7ed,stroke:#f97316,color:#7c2d12

    class Mic,ASR,HTTP entry
    class Router router
    class Ticket,Custom,Track,Native lane
    class Speech,Gate output
    class RobotD hw
```

</details>

---

## V17 休息室测距与播报话术

识别到机票结构化字段后，系统会由本地模板统一生成播报文案并查表追加步行距离（不依赖大模型口算，确保数字 100% 准确）：

- **敬语与隐私规则**：
  - 统一以 **「尊敬的 XX 旅客您好」** 开场（未识别到姓名时为「尊敬的旅客您好」）。
  - 播报 **航班号、航站楼、登机口、规范中文登机/起飞时间**（如 `1810` → `18点10分`、`1900` → `19点整`）以及 **从 V17 休息室出发的距离与步行耗时**。
  - **不播报出发/到达地（从哪飞哪）**，**不播报座位号**，保护贵宾厅旅客隐私（结构化字段仍保留在 `/health` 调试接口中）。
- **播报示例**：
  > `尊敬的JOHN DOE旅客您好，您乘坐的是AC 2505航班，登机口H22，登机时间为7点45分。从V17休息室前往H22登机口距离180米，步行约3分钟。`
- **内置测距数据**（[assets/lounge_distances.json](assets/lounge_distances.json)）：
  - **V17 国内休息室登机口**：`401–424`（120–610 米）、`926–929`（190–280 米），另保留测试演示登机口 `H22`（180 米，步行约 3 分钟）和 `7`（240 米，步行约 4 分钟），共 30 个登机口。
  - **周边地标**：北一指廊入口（400 米）、北二指廊入口（100 米）、奎元馆（390 米）、北一至北二中段步行梯/洗手间（280 米）、中转柜台（150 米）。
  - 支持将 `lounge.data_path` 指向自定义 `.json` 或 `.xlsx` 测距表，直接热替换数据（纯 Rust `zip` + `quick-xml` 解析）。

---

## 目录结构

```text
microduck-ticket-assistant/
├── Cargo.toml                        # Rust 工程清单（纯 Rust TLS + ort load-dynamic + symphonia）
├── Cargo.lock
├── .cargo/config.toml                # `cargo board` 交叉编译别名（aarch64-unknown-linux-gnu.2.31）
├── .github/workflows/
│   ├── ci.yml                        # CI：密钥防泄漏 + Clippy / Tests + ARM64 交叉编译校验
│   └── release.yml                   # Tag 发布自动构建 ARM64 压缩包与 GitHub Release
├── .env.example                      # 环境变量模板（复制到鸭子 .env 填写密钥，严禁提交真实密钥）
├── .gitignore                        # 忽略 target / .env / config.json / 测试 PDF
├── config.example.json               # 完整配置模板（音频 VAD / 相机 AE / 百炼 / ASR / TTS / 休息室 / 机器人 / HTTP）
├── deploy.sh                         # 一键交叉编译 ARM64 单二进制并部署安装开机自启服务
├── ticket-assistant.service          # systemd 开机自启服务模板（含单线程降温配置）
├── assets/
│   ├── lounge_distances.json         # 内嵌 V17 国内休息室登机口与地标测距数据（含 H22 / 7 演示数据）
│   ├── silero_vad.onnx               # 内嵌官方 Silero VAD ONNX 模型
│   ├── face_detection_yunet_2023mar.onnx  # 内嵌 OpenCV YuNet 实时人脸检测模型（227KB）
│   └── nanodet_plus_m_320.onnx       # 内嵌 NanoDet-Plus-m 320×320 轻量人体检测模型
├── docs/
│   ├── architecture-flow.mmd         # 端到端流程图 Mermaid 源码
│   ├── architecture-flow.svg         # 端到端流程图矢量渲染图
│   └── http-api.md                   # 完整对外 HTTP 接口与全部 tool 调用文档
├── src/
│   ├── lib.rs                        # 库根模块
│   ├── main.rs                       # CLI 入口（run / scan / speak / test-mic / test-camera）
│   ├── config.rs                     # 配置模型（.env + JSON + 环境变量覆盖）
│   ├── lounge.rs                     # V17 休息室测距查表与步行时间估算（内嵌 JSON + 外部 JSON / XLSX）
│   ├── pipeline.rs                   # tokio 核心编排（降噪收音 -> 三层路由/25s 对话窗 -> 识别/对话/动作/追踪 -> 对口型播报）
│   ├── robot/
│   │   ├── mod.rs                    # robotd RPC + padd 动态租约 + ActionGate + 连招 + 对口型 + 0ms 直通与唤醒/闭窗判定
│   │   ├── choreography.rs           # 自定义平滑关键帧编排动作（鞠躬欢迎 / 左右张望 / 害羞 / 跳舞扭屁股 / 嘲讽·你过来啊）
│   │   ├── tracker.rs                # 视觉伺服引擎：眼神追踪 EyeTrack + 寻人过来 ComeToMe + 14Hz ToF 融合持续跟随 FollowMe
│   │   └── router.rs                 # OpenAI 兼容 Function Calling 语音动作路由器（qwen-flash / deepseek 等 + 多轮记忆）
│   ├── vision/
│   │   ├── mod.rs                    # 视觉检测模块导出
│   │   ├── face.rs                   # 内嵌 YuNet ONNX 本地实时人脸检测与目标平滑锁定
│   │   └── person.rs                 # 内嵌 NanoDet-Plus-m 320×320 本地人体检测与防切换目标粘滞锁定
│   ├── server.rs                     # axum 局域网 HTTP 控制与调试接口 (:8095，共 16 个路由)
│   ├── hardware/
│   │   ├── denoise.rs                # 纯 Rust 256 点 STFT + Ephraim-Malah 维纳滤波实时降噪
│   │   ├── microphone.rs             # HAT 右声道 HPF 采集 + 实时降噪 + Silero VAD + 步态动态门限 + 回声抑制
│   │   ├── speaker.rs                # Symphonia MP3 内存解码 + aplay 播放 + 柔音提示音合成
│   │   ├── tof.rs                    # 头部 VL53L5CX 8×8 激光 ToF 测距流客户端 (/run/tofd/tof.sock, 15Hz)
│   │   └── camera.rs                 # mediad 按需唤醒租约 + media.sock 原始 UYVY 高速取帧 + 转正 PNG 抓拍
│   ├── asr/
│   │   ├── mod.rs                    # ASREngine trait 与关键词匹配器
│   │   └── aliyun.rs                 # 阿里云百炼 qwen3-omni-flash 流式 SSE 语音转写
│   ├── agent/
│   │   ├── mod.rs                    # FlightTicketInfo、format_spoken_time 与隐私语音话术格式化
│   │   └── aliyun.rs                 # 百炼智能体 App API / qwen3-vl-plus / 自定义视觉网关自动路由
│   └── tts/
│       ├── mod.rs                    # TTSEngine trait、TTSOptions 单次音色覆盖与离线 mock
│       ├── edge.rs                   # 原生 Rust Edge-TTS（对齐 7.4.2 Sec-MS-GEC v2 协议，默认免密）
│       └── aliyun.rs                 # 原生 Rust 阿里云 DashScope CosyVoice WebSocket TTS
└── tests/
    └── pipeline_integration.rs       # 端到端集成测试（待机静默 / 25s 对话窗 / 多轮记忆 / 对口型 / 语音直通 / HTTP :8095）
```

---

## 交叉编译、一键部署与开机自启

### 1. 本机一次性安装交叉编译工具链（macOS / Linux）
```bash
rustup target add aarch64-unknown-linux-gnu
brew install zig cargo-zigbuild
```

### 2. 一键编译并部署到鸭子（安装开机自启服务）
在仓库根目录执行（将 IP 替换为鸭子局域网地址）：

```bash
./deploy.sh radxa@192.168.0.103 --install-service
```

> `deploy.sh` 在本机使用 `cargo board`（`aarch64-unknown-linux-gnu.2.31`）产出单个 ARM64 可执行文件，原子替换鸭子上的 `/home/radxa/ticket_assistant/ticket-assistant`，**无需在鸭子上安装 Rust、Python `.venv` 或 `apt-get`**。

### 3. 配置阿里云百炼 API Key（仅存在鸭子本机 `.env`）
登录鸭子编辑 `/home/radxa/ticket_assistant/.env`：

```bash
ssh radxa@192.168.0.103 'nano /home/radxa/ticket_assistant/.env'
```

填入你的凭据（来自阿里云百炼控制台 → API Key）：

```dotenv
DASHSCOPE_API_KEY=sk-你的百炼API_Key
# 选填：如果已在百炼创建专属智能体应用，填入 App ID 即可自动走智能体 API；留空则自动使用 qwen3-vl-plus
ALIYUN_AGENT_APP_ID=
```

保存后重启服务使密钥生效：

```bash
ssh radxa@192.168.0.103 'sudo systemctl restart ticket-assistant && systemctl status ticket-assistant --no-pager'
```

---

## 查看日志与局域网控制接口

服务常驻运行在鸭子 `:8095` 端口，完整接口规范、参数范围与全部 `tool` 列表请参阅 **[docs/http-api.md](docs/http-api.md)**。

### 实时查看运行日志
```bash
# 实时滚动查看 VAD 收音、语音转写、意图路由、视觉追踪与 TTS 播报日志
ssh radxa@192.168.0.103 "journalctl -u ticket-assistant -f"

# 查看最近 50 条日志
ssh radxa@192.168.0.103 "journalctl -u ticket-assistant -n 50 --no-pager"
```

### 常用 HTTP 接口速览（浏览器 / `curl`）
| 接口 | 说明 |
|---|---|
| `GET /health` | 实时状态、麦克风底噪/Silero 概率、最近转写与识别结果 |
| `GET /frame` | 自动唤醒头部相机并等待自动曝光稳定，返回转正 PNG（`720×1280`） |
| `GET /audio/latest` | 下载鸭子最近捕获的一段人声 WAV |
| `POST /speak` | 让鸭子直接播报指定中文（自动联动张嘴对口型与回声抑制） |
| `POST /trigger` | 手动触发一次拍照识别并播报（支持 `{"demo": true}`） |
| `GET /robot/status` | 查询就绪度、电量、CPU 温度、25s 对话窗口、动作目录与追踪状态 |
| `POST /robot/action` | 通过安全闸门直接触发单个机器人动作工具（行走/抬头/表情/技能/编排等） |
| `POST /robot/sequence` | 顺序执行 1~8 步多步动作连招（自动衔接坐站姿态与停顿） |
| `POST /robot/voice-route` | 测试或执行中文自然语言路由（`execute: false` 仅预览不触发舵机） |
| `POST /robot/enable` / `POST /robot/relax` / `POST /robot/home` | 免手柄两步使能、紧急卸力与单步回 HOME |
| `GET /robot/track/status` / `POST /robot/track/start` / `POST /robot/track/stop` | 视觉追踪状态查询与启停（`mode`: `eye` / `come` / `follow`） |

### 鸭子本机 CLI 单项测试命令
```bash
# 测 TTS + 扬声器播报（可加 --provider aliyun 测阿里云 CosyVoice）
/home/radxa/ticket_assistant/ticket-assistant speak "你好，机票识别助手已就绪"

# 测 HAT 麦克风录音（3 秒）
/home/radxa/ticket_assistant/ticket-assistant test-mic --seconds 3

# 测相机按需唤醒与抓拍
/home/radxa/ticket_assistant/ticket-assistant test-camera

# 手动跑一次完整识别（加 --demo 可离线测试播报）
/home/radxa/ticket_assistant/ticket-assistant scan --demo
```

---

## 常用配置项说明

可在鸭子 `/home/radxa/ticket_assistant/config.json` 或 `.env` 中微调（改完后 `sudo systemctl restart ticket-assistant` 生效）：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `audio.vad_backend` | `"auto"` | `"auto"` 优先动态加载板载 `libonnxruntime.so` 运行 Silero VAD，缺失时回退 `"energy"` |
| `audio.vad_speech_prob_start` | `0.28` | Silero 起录人声概率阈值（高灵敏远场调优；行走时自动温和抬高以抑制脚步声） |
| `audio.vad_silence_ms` | `650` | 说完停顿多少毫秒结束收音（兼顾停顿不断句与更快响应） |
| `audio.mic_pga_volume` | `92` | `aic3104` 硬件麦克风增益（0–119，92 约 +46 dB，兼顾远场高灵敏与低底噪不自激） |
| `voice_ack_cue_enabled` | `false` | 捕获人声送转写时是否轻响 95ms 提示音（默认关闭，按需开启） |
| `camera.ae_settle_limit_s` | `2.5` | 相机冷启动曝光稳定等待上限（秒） |
| `asr.keyword_required` | `true` | 是否启用关键词/意图门控（`false` 时任意人声直接触发拍照） |
| `lounge.current_lounge` | `"V17"` | 当前休息室 ID（内置 V17 国内休息室 30 个登机口含 `H22`/`7` 演示数据） |
| `lounge.data_path` | `""` | 留空用内嵌 JSON；也可指定自定义 `.json` / `.xlsx` 测距表路径 |
| `tts.provider` | `"edge"` | `"edge"`（免密原生客户端）或 `"aliyun"`（DashScope CosyVoice 原生 WS 客户端） |
| `robot.router_model` | `"qwen-flash"` | 动作路由大模型（支持 `ROBOT_ROUTER_ENDPOINT` + `ROBOT_ROUTER_API_KEY` 对接独立 OpenAI 兼容网关） |
| `robot.chat_reply_enabled` | `true` | 是否开启 `reply_and_react` 自然口语回复与并发无声微表情 |
| `robot.chat_wake_required` | `false` | 待机静默开关：`false` 为全开放直连路由；设为 `true` 时闲聊需先唤醒或在连续对话窗口内 |
| `robot.chat_window_s` | `25.0` | 唤醒后免重复喊「小鸭」的连续对话窗口时长（秒），每轮有效交互自动续期 |
| `robot.wake_ack_text` | `"在呢！"` | 启动预热缓存的纯唤醒应答语（留空关闭） |
| `robot.context_turns` / `context_ttl_s` | `6` / `90.0` | 多轮对话记忆上限轮数与过期秒数 |
| `robot.padd_lease_enabled` | `true` | 是否遵守 `/run/padd/ai-input` 与 `/run/padd/ai-mouth` 实体手柄租约（手柄随时抢断） |
| `robot.speech_mouth_enabled` | `true` | 播报语音时是否按实时音频音量包络驱动鸭嘴同步张合对口型 |
| `robot.listening_head_up_enabled` | `true` | 听人讲话与开口说话期间是否自动保持抬头仰视姿态（`listening_head_pitch: -1.15`, `listening_neck_pitch: 0.30`） |
| `robot.allow_voice_enable` | `true` | 是否允许语音明确口令脱离手柄执行两步使能（含同音容错与防误触校验） |
| `robot.follow_hold_tof_mm` / `follow_resume_tof_mm` | `600.0` / `750.0` | 持续跟随的激光 ToF 原地停步距离与续跟起步距离（毫米） |
| `robot.follow_person_threshold` | `0.35` | `NanoDet-Plus-m 320×320` 人体检测置信度阈值 |

---

## 硬件适配要点（Radxa ZERO 3W + HAT）

1. **HAT 音频芯片（`TLV320AIC3104`）**：板载麦克风仅连接在 **右声道（`Mic3R`）**，左声道为静音。程序以双声道录制后自动提取纯右声道并开启硬件 `ADC HPF (0.0045xFs)`，再经纯 Rust 维纳滤波降噪，兼顾远场灵敏度与舵机/风扇抗噪。
2. **复用官方 `libonnxruntime.so`**：采用与鸭子官方 `robotd` 相同的 `ort` (`load-dynamic`) + `libloading` 预探测策略，无需目标端 C++ 运行时库，单进程动态加载运行 Silero VAD、YuNet 人脸检测与 NanoDet-Plus-m 人体检测三个端侧模型。
3. **与 `mediad` 共存不冲突**：绝不直接打开 `/dev/video0`，而是复用 `mediad` 的本机 WebSocket 唤醒租约、`/run/mediad/media.sock` 原始 UYVY 高速帧流与 HTTP `/frame` 输出，保证官方页面实时预览正常且空闲自动休眠。
4. **ARM64 CPU 降温控制**：`ticket-assistant.service` 配置了 `OMP_NUM_THREADS=1`、`OMP_WAIT_POLICY=PASSIVE`，配合 NanoDet-Plus-m 320×320 轻量化模型与 110ms 视觉节拍控制，避免板卡长时间持续跟随过热降频。

---

## 本地运行单元测试

无需连接鸭子硬件或联网，在仓库根目录直接运行全部单元与集成测试：

```bash
cargo test

# 可选：联网验证 Edge-TTS 实时合成 + Symphonia MP3 解码
cargo test --test pipeline_integration test_live_edge_tts_and_symphonia_decode -- --ignored
```

---

## 开源协议

本项目基于 **[GNU General Public License v3.0 (GPL-3.0)](LICENSE)** 开源。

仓库内嵌的第三方 ONNX 模型权重保留其上游宽松协议（均与 GPL-3.0 兼容）：
- `assets/silero_vad.onnx`：[Silero VAD](https://github.com/snakers4/silero-vad)（MIT License）
- `assets/face_detection_yunet_2023mar.onnx`：[OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo)（MIT License）
- `assets/nanodet_plus_m_320.onnx`：[RangiLyu NanoDet-Plus](https://github.com/RangiLyu/nanodet)（Apache License 2.0）
