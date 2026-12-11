# Microduck 鸭子本机独立版：机票识别语音助手（Rust）

[![CI](https://github.com/jiangdengke/microduck-ticket-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/jiangdengke/microduck-ticket-assistant/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/jiangdengke/microduck-ticket-assistant)](https://github.com/jiangdengke/microduck-ticket-assistant/releases)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Target](https://img.shields.io/badge/target-ARM64%20(Radxa%20ZERO%203W)-orange)](.cargo/config.toml)

直接运行在 Microduck 鸭子本机（Radxa ZERO 3W / Debian ARM64）上的 **Rust 原生单二进制**语音 + 视觉机票识别助手，与官方固件栈（`robotd` / `mediad` / `padd` / `tofd`）保持统一，开机自启、零 `.venv`、脱离电脑即可工作：

- **HAT 麦克风 + 本地 Silero ONNX 神经网络人声检测**：通过 ALSA（`plughw:aic3104`）采集板载右声道（`Mic3R`）16kHz 音频流，自动启用 `aic3104` 硬件高通滤波（`ADC HPF`）消除直流漂移；通过 `ort`（`load-dynamic`）复用板载已预装的 `libonnxruntime.so`（与官方 `robotd` 方案一致，内嵌官方 `silero_vad.onnx`，缺失时自动回退自适应能量 VAD），精准过滤敲键盘、抖动纸张、碰桌等非人声杂音。
- **关键词语音门控（ASR）**：基于 `reqwest`（`rustls`）调用阿里云百炼 `qwen3-omni-flash` 流式 SSE 快速转写（~500–800ms），默认命中 `机票 / 登机牌 / 航班 / 登机口 / 查票 / 小鸭` 等关键词才触发拍照，闲聊与环境音静默忽略。
- **不抢占相机的按需抓拍（`mediad`）**：通过 `tokio-tungstenite` 连接 `ws://127.0.0.1:8443` 申请临时唤醒租约、经 `/run/mediad/media.sock` 监测自动曝光稳定（上限 2.5s），再从 `http://127.0.0.1:8080/frame` 获取已旋转转正的高清 PNG，不抢占 `/dev/video0`，不破坏官方控制台，平时自动休眠降温。
- **并行提示 + 阿里云百炼 Agent / 视觉识别**：命中关键词瞬间同时播放启动时已预热缓存的提示音（0ms 延迟）与唤醒相机抓拍，零额外等待；自动路由至 **百炼智能体应用 API**（填 `DASHSCOPE_API_KEY` + `ALIYUN_AGENT_APP_ID`）或 **百炼 `qwen3-vl-plus` 视觉模型**（仅填 `DASHSCOPE_API_KEY`），识别机票后以「尊敬的 XX 旅客您好」播报航班号、航站楼、登机口与规范中文登机时间（默认隐藏行程起降地与座位号保护隐私）。
- **休息室到登机口精准测距（确定性本地查表）**：内嵌 **V17 国内休息室**测距表（28 个登机口 `401–424 / 926–929` + 演示口 `H22 / 7` 与 5 个周边地标，零大模型幻觉、支持热加载自定义 `.json` / `.xlsx` 替换），识别出登机口后自动追加精确步行米数与预计步行分钟数。
- **实体小鸭原生动作联动（`robotd` + `padd` + 大模型 Function Calling）**：直连本机 `/run/robotd.sock` 动态读取实机 **13 项官方表情**（点头、摇头、好奇、思考、大笑、生气、调皮、难过等）、**7 项身体动作技能**（翻滚、左/右脚踢、滑轮站立、装死、低头捡物、起坐切换）、**4 轴头部姿态**与**短距离行走/转向**；语音经 ASR 转写后，明确机票词走 0ms 快速通道，其余指令由大模型 Function Calling（支持百炼 `qwen-flash` 或任意 OpenAI 兼容模型如 `cn:deepseek-v4.1-flash`）动态路由，全程遵守官方 `padd` 实体手柄输入租约、HOME/力矩/策略安全闸门与有声表情回声抑制；同时支持脱离手柄的**语音两步使能/即时卸力**（口令+大模型双重防误触校验，上力前语音安全播报缓冲，卸力 0ms 急停直达）。
- **双引擎原生 Rust TTS + Symphonia 内存解码播报（带回声抑制）**：
  - 默认内置原生 Rust **`Edge-TTS`** 客户端（对齐 `edge-tts 7.4.2` `Sec-MS-GEC` v2 令牌协议与 403 `Date` 时钟偏移自动校准，免费免密）；
  - 同时内置原生 Rust **阿里云 DashScope CosyVoice WebSocket** TTS 客户端（`run-task` / `continue-task` / `finish-task`，免 Python SDK，复用 `DASHSCOPE_API_KEY`）；
  - MP3 音频由纯 Rust **`symphonia`** 直接在内存解码为 PCM16（回退 `gst-launch-1.0`）后经 `aplay -D plughw:aic3104` 播报；播报期间自动抑制 VAD 并重置神经网络状态，避免自说自听。

---

## 端到端业务流程图

![机票识别语音助手端到端流程图](docs/architecture-flow.svg)

<details>
<summary>查看 / 编辑 Mermaid 流程图源码（docs/architecture-flow.mmd）</summary>

```mermaid
flowchart TD
    subgraph S1["① 感知输入、实时降噪与意图路由"]
        Mic["HAT 麦克风 + STFT 降噪 + Silero VAD<br/>右声道 HPF · 维纳滤波压噪 · 远场收音"]
        ASR["阿里云百炼 ASR<br/>qwen3-omni-flash 热词转写"]
        HTTP["局域网 HTTP :8095<br/>/trigger · /robot/* · /robot/track/*"]
        Router(["双层意图路由<br/>0ms 快捷急停 / 机票词 + Function Calling（deepseek-v4.1-flash）"])
    end

    subgraph S2["② 四大业务编排通道"]
        Ticket["机票视觉识别<br/>mediad 抓拍 → 视觉模型<br/>隐私话术 + V17 测距查表"]
        Custom["自定义全身编排 & 多步连招<br/>鞠躬欢迎 · 跳舞 · 张望 · 害羞 · 你过来啊<br/>run_sequence 自动起坐衔接"]
        Track["视觉追踪与激光寻人<br/>YuNet 人脸检测 · 眼神追踪 EyeTrack<br/>喊小鸭过来 · 8×8 ToF 安全刹车"]
        Native["官方动作 · 使能 · 聊天附和<br/>13 表情 / 7 技能 · 脱离手柄使能 / 卸力<br/>chat_react 日常聊天无声微表情"]
    end

    subgraph S3["③ 安全闸门与双路同步输出"]
        Speech["语音播报 + 实时张嘴对口型<br/>Edge-TTS（单次音色覆盖）/ CosyVoice<br/>RMS 音量包络驱动鸭嘴 · 播报抑制收音"]
        Gate["ActionGate 安全闸门 + 传感器租约<br/>HOME / 力矩校验 · padd 手柄优先抢断<br/>/run/padd/ai-input & ai-mouth · tofd 15Hz"]
    end

    RobotD(["robotd 实体驱动（/run/robotd.sock）<br/>全身舵机 · 头部 4 轴 · 鸭嘴同步 · 步态与技能执行"])

    Mic --> ASR --> Router
    HTTP --> Router

    Router -- "机票词 / scan_ticket" --> Ticket
    Router -- "自定义动作 / 连招" --> Custom
    Router -- "看着我 / 过来找我" --> Track
    Router -- "表情 / 使能 / 聊天" --> Native

    Ticket --> Speech
    Custom -. "欢迎 / 嘲讽台词" .-> Speech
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
├── .env.example                      # 环境变量模板（复制到鸭子 .env 填写密钥，严禁提交真实密钥）
├── .gitignore                        # 忽略 target / .env / config.json / 测试 PDF
├── config.example.json               # 完整配置模板（音频 VAD / 相机 AE / 百炼 / ASR / TTS / 休息室 / HTTP）
├── deploy.sh                         # 一键交叉编译 ARM64 单二进制并部署安装开机自启服务
├── ticket-assistant.service          # systemd 开机自启服务模板（含单线程降温配置）
├── assets/
│   ├── lounge_distances.json         # 内嵌 V17 国内休息室登机口与地标测距数据（含 H22 / 7 演示数据）
│   └── silero_vad.onnx               # 内嵌官方 Silero VAD ONNX 模型
├── docs/
│   ├── architecture-flow.mmd         # 端到端流程图 Mermaid 源码
│   └── architecture-flow.svg         # 端到端流程图矢量渲染图
├── src/
│   ├── lib.rs                        # 库根模块
│   ├── main.rs                       # CLI 入口（run / scan / speak / test-mic / test-camera）
│   ├── config.rs                     # 配置模型（.env + JSON + 环境变量覆盖，与旧版 100% 兼容）
│   ├── lounge.rs                     # V17 休息室测距查表与步行时间估算（内嵌 JSON + 外部 JSON / XLSX）
│   ├── pipeline.rs                   # tokio 核心编排（VAD -> ASR -> 机票识别 / 大模型动作路由 -> TTS）
│   ├── robot/
│   │   ├── mod.rs                    # robotd Unix Socket RPC + padd 输入/嘴巴租约 + ActionGate + 连招编排 + 对口型
│   │   ├── choreography.rs           # 自定义平滑关键帧编排动作（鞠躬欢迎 / 左右张望 / 害羞 / 跳舞扭屁股 / 嘲讽·你过来啊）
│   │   ├── tracker.rs                # 视觉伺服引擎：眼神追踪 EyeTrack + 喊小鸭过来 ComeToMe（ToF + 视觉双保险刹车）
│   │   └── router.rs                 # OpenAI 兼容 Function Calling 语音动作路由器（qwen-flash / deepseek 等）
│   ├── vision/
│   │   └── face.rs                   # 内嵌 YuNet ONNX (227KB) 本地实时人脸检测与目标平滑锁定
│   ├── server.rs                     # axum 局域网 HTTP 控制与调试接口 (:8095，含 /robot/track/*)
│   ├── hardware/
│   │   ├── denoise.rs                # 纯 Rust 256 点 STFT + Ephraim-Malah 维纳滤波实时降噪（压制舵机/风扇稳态噪声）
│   │   ├── microphone.rs             # HAT 右声道双通道 HPF 采集 + 实时频域降噪 + Silero VAD + 回声抑制
│   │   ├── speaker.rs                # Symphonia MP3 内存解码 + aplay 播放 + 柔音提示音合成
│   │   ├── tof.rs                    # 头部 VL53L5CX 8×8 激光 ToF 测距流客户端 (/run/tofd/tof.sock, 15Hz)
│   │   └── camera.rs                 # mediad 按需唤醒租约 + media.sock 原始 UYVY 高速取帧 + 转正 PNG 抓拍
│   ├── asr/
│   │   ├── mod.rs                    # ASREngine trait 与关键词匹配器
│   │   └── aliyun.rs                 # 阿里云百炼 qwen3-omni-flash 流式 SSE 语音转写
│   ├── agent/
│   │   ├── mod.rs                    # FlightTicketInfo、format_spoken_time 与隐私语音话术格式化
│   │   └── aliyun.rs                 # 百炼智能体 App API / qwen3-vl-plus / 占位模式自动路由
│   └── tts/
│       ├── mod.rs                    # TTSEngine trait 与离线 mock 提示音
│       ├── edge.rs                   # 原生 Rust Edge-TTS（对齐 7.4.2 Sec-MS-GEC v2 协议，默认免密）
│       └── aliyun.rs                 # 原生 Rust 阿里云 DashScope CosyVoice WebSocket TTS
└── tests/
    └── pipeline_integration.rs       # 端到端集成测试（关键词门控 / 并行缓存 / HTTP :8095 / XLSX 解析）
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

服务常驻运行在鸭子 `:8095` 端口，无需写代码即可在终端或浏览器调试：

### 实时查看运行日志
```bash
# 实时滚动查看 VAD 收音、语音转写、百炼视觉识别与 TTS 播报日志
ssh radxa@192.168.0.103 "journalctl -u ticket-assistant -f"

# 查看最近 50 条日志
ssh radxa@192.168.0.103 "journalctl -u ticket-assistant -n 50 --no-pager"
```

### HTTP 控制与诊断接口（浏览器 / `curl`）
| 接口 | 说明 | 示例 |
|---|---|---|
| `GET /health` | 实时状态、麦克风底噪/Silero 概率、最近转写与识别结果 | `http://192.168.0.103:8095/health` |
| `POST /trigger` | 手动触发一次拍照识别并播报（支持 `{"demo": true}`） | `curl -X POST http://192.168.0.103:8095/trigger -H 'Content-Type: application/json' -d '{}'` |
| `POST /speak` | 让鸭子直接播报一段指定中文 | `curl -X POST http://192.168.0.103:8095/speak -H 'Content-Type: application/json' -d '{"text":"请对准登机牌"}'` |
| `GET /frame` | 查看鸭子最近一次拍到的转正 PNG 照片 | `http://192.168.0.103:8095/frame` |
| `GET /audio/latest` | 下载鸭子最近捕获的一段人声 WAV | `http://192.168.0.103:8095/audio/latest` |
| `GET /robot/status` | 查询 `robotd` 连接状态、HOME/力矩就绪度、电量、已加载的 13 项表情与 7 项技能清单 | `http://192.168.0.103:8095/robot/status` |
| `POST /robot/voice-route` | 测试大模型语音动作路由（`execute: false` 为安全演练不触发舵机） | `curl -X POST http://192.168.0.103:8095/robot/voice-route -H 'Content-Type: application/json' -d '{"text":"往前走两步","execute":false}'` |
| `POST /robot/action` | 通过安全闸门直接触发单个机器人动作工具 | `curl -X POST http://192.168.0.103:8095/robot/action -H 'Content-Type: application/json' -d '{"tool":"express_emotion","arguments":{"emotion":"yes"}}'` |
| `POST /robot/sequence` | 顺序执行多步动作连招（最多 8 步，自动衔接起坐姿态与停顿） | `curl -X POST http://192.168.0.103:8095/robot/sequence -H 'Content-Type: application/json' -d '{"steps":[{"tool":"sit_down"},{"tool":"perform_skill","arguments":{"skill":"roulade"}},{"tool":"sit_down"}]}'` |
| `POST /robot/enable` / `POST /robot/relax` | 脱离手柄一键两步使能（`robot.init` 回 HOME + `robot.enable` 开策略）与即时急停卸力（`robot.relax`） | `curl -X POST http://192.168.0.103:8095/robot/enable` |
| `POST /robot/home` | 单步仅执行 `robot.init` 回 HOME（不开启行走策略） | `curl -X POST http://192.168.0.103:8095/robot/home` |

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
| `audio.vad_model_path` | `""` | 留空使用二进制内嵌的 `silero_vad.onnx`；也可指定外部模型文件路径 |
| `audio.vad_speech_prob_start` | `0.60` | Silero 起录人声概率阈值（真实人声约 0.98，敲键盘/纸张约 0.01） |
| `audio.vad_silence_ms` | `750` | 说完停顿多少毫秒结束收音（兼顾「小鸭，向右转」自然停顿不断句） |
| `audio.mic_pga_volume` | `74` | `aic3104` 硬件麦克风增益（0–119，74 约 +37 dB） |
| `voice_ack_cue_enabled` | `false` | 捕获人声送转写时是否轻响 95ms “叮”提示音（默认关闭，按需开启） |
| `voice_ack_cue_volume` | `0.12` | 提示音音量（建议 `0.05`–`0.30`） |
| `camera.ae_settle_limit_s` | `2.5` | 相机冷启动曝光稳定等待上限（秒） |
| `asr.keyword_required` | `true` | 是否启用关键词门控（`false` 时任意人声直接触发拍照） |
| `lounge.current_lounge` | `"V17"` | 当前休息室 ID（内置 V17 国内休息室 30 个登机口含 `H22`/`7` 演示数据） |
| `lounge.data_path` | `""` | 留空用内嵌 JSON；也可指定自定义 `.json` / `.xlsx` 测距表路径 |
| `lounge.walk_speed_m_per_min` | `75.0` | 步行时间估算速度（米/分钟） |
| `tts.provider` | `"edge"` | `"edge"`（免密原生客户端）或 `"aliyun"`（DashScope CosyVoice 原生 WS 客户端） |
| `robot.enabled` | `true` | 是否启用本机 `robotd` 动作联动与语音大模型动作路由 |
| `robot.router_model` | `"qwen-flash"` | 动作路由大模型（支持 `ROBOT_ROUTER_ENDPOINT` + `ROBOT_ROUTER_API_KEY` 对接独立 OpenAI 兼容网关，如 `cn:deepseek-v4.1-flash`） |
| `robot.padd_lease_enabled` | `true` | 是否遵守 `/run/padd/ai-input` 与 `/run/padd/ai-mouth` 实体手柄租约（实体手柄操作可随时抢断） |
| `robot.speech_mouth_enabled` | `true` | 播报机票与语音提示时是否按实时音频音量包络驱动鸭嘴同步张合对口型（未使能时自动静默跳过） |
| `robot.speak_on_denied` | `true` | 未回 HOME 或动作被安全闸门拦截时，是否语音礼貌提示原因 |
| `robot.allow_voice_enable` | `true` | 是否允许语音明确口令脱离手柄执行两步使能（含双重防误触校验与上力前语音安全提示） |
| `robot.chat_react_enabled` | `true` | 正常聊天时自动用轻微官方表情（思考/好奇/调皮/点头等）附和人类（未使能时静默不打扰，带冷却节流） |
| `robot.chat_react_silent` | `false` | `true` 时聊天附和仅做无声头部微表情（不发小鸭音效） |
| `robot.chat_react_cooldown_s` | `6.0` | 两次聊天附和微表情之间的最小冷却间隔（秒） |

---

## 硬件适配要点（Radxa ZERO 3W + HAT）

1. **HAT 音频芯片（`TLV320AIC3104`）**：板载麦克风仅连接在 **右声道（`Mic3R`）**，左声道为静音。程序以双声道录制后自动提取纯右声道并开启硬件 `ADC HPF (0.0045xFs)`，同时避免启动直流台阶与 6 dB 混音衰减。
2. **复用官方 `libonnxruntime.so`**：采用与鸭子官方 `robotd` 相同的 `ort` (`load-dynamic`) + `libloading` 预探测策略，交叉编译无需目标端 C++ 运行时库，板端单线程运行官方 Silero ONNX 模型。
3. **与 `mediad` 共存不冲突**：绝不直接打开 `/dev/video0`，而是复用 `mediad` 的本机 WebSocket 信令与 HTTP `/frame` 输出，保证官方页面实时预览正常且空闲自动休眠。
4. **ARM64 CPU 降温控制**：`ticket-assistant.service` 配置了 `OMP_NUM_THREADS=1`、`OMP_WAIT_POLICY=PASSIVE`，同时 ONNX Runtime 会话内部强制 `intra_threads=1` / `inter_threads=1`，防止多线程忙等发热。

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
