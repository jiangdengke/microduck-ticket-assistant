# Microduck 鸭子本机独立版：机票识别语音助手

直接运行在 Microduck 鸭子本机（Radxa ZERO 3W / Debian ARM64 / Python 3.13）上的独立语音 + 视觉机票识别助手，开机自启、脱离电脑即可工作：

- **HAT 麦克风 + 本地 Silero 神经网络人声检测**：通过 ALSA（`plughw:aic3104`）采集板载右声道（`Mic3R`）16kHz 音频流，自动启用 `aic3104` 硬件高通滤波（`ADC HPF`）消除直流漂移；内置轻量 C++/GGML 版 **Silero VAD v6.2**（单帧耗时 ~1.15ms，自动回退能量 VAD），精准过滤敲键盘、抖动纸张、碰桌等非人声杂音，并在捕获得到有效人声瞬间并行播放 95ms 轻柔提示音“叮”。
- **关键词语音门控（ASR）**：使用阿里云百炼 `qwen3-omni-flash` 快速转写（~500–800ms），默认命中 `机票 / 登机牌 / 航班 / 登机口 / 查票 / 小鸭` 等关键词才触发拍照，闲聊与环境音静默忽略。
- **不抢占相机的按需抓拍（`mediad`）**：通过 `ws://127.0.0.1:8443` 临时租约按需唤醒摄像头、经 `/run/mediad/media.sock` 监测自动曝光稳定（上限 2.5s），再从 `http://127.0.0.1:8080/frame` 获取已旋转转正的高清 PNG，不抢占 `/dev/video0`，不破坏官方控制台，平时自动休眠降温。
- **并行提示 + 阿里云百炼 Agent / 视觉识别**：命中关键词瞬间同时播放启动时已预热缓存的提示音（0ms 延迟）与唤醒相机抓拍，零额外等待；自动路由至 **百炼智能体应用 API**（填 `DASHSCOPE_API_KEY` + `ALIYUN_AGENT_APP_ID`）或 **百炼 `qwen3-vl-plus` 视觉模型**（仅填 `DASHSCOPE_API_KEY`），识别机票后以「尊敬的 XX 旅客您好」播报航班号、航站楼、登机口与登机时间（默认隐藏行程起降地与座位号保护隐私）。
- **休息室到登机口精准测距（确定性本地查表）**：内置 **V17 国内休息室**测距表（28 个登机口 `401–424 / 926–929` 与 5 个周边地标，零大模型幻觉、支持直接读取 `.xlsx` 替换），识别出登机口后自动追加精确步行米数与预计步行分钟数。
- **TTS 语音合成 + HAT 扬声器播报（带回声抑制）**：默认接入免费免密的 `edge-tts`（`zh-CN-XiaoxiaoNeural`），通过系统预装 `gst-launch-1.0` (`mpg123audiodec`) 解码后经 `aplay -D plughw:aic3104` 播报；同时预留阿里云百炼 DashScope CosyVoice TTS 插件。播报期间自动暂停 VAD 并重置神经网络状态，避免自说自听。

---

## 端到端业务流程图

![机票识别语音助手端到端流程图](docs/architecture-flow.svg)

<details>
<summary>查看 / 编辑 Mermaid 流程图源码（docs/architecture-flow.mmd）</summary>

```mermaid
flowchart TD
    Mic["HAT 麦克风<br/>aic3104 右声道 16kHz"]
    VAD{"Silero 神经网络 VAD<br/>+ 近场底噪门限"}
    DropNoise["丢弃非人声杂音<br/>敲键盘 / 纸张 / 碰桌"]
    VoiceSeg(["捕获有效语音段<br/>静音 600ms 切分"])
    AckCue["轻柔提示音 叮 95ms<br/>防回声抑制 并行播放"]
    ASR["阿里云百炼 ASR<br/>qwen3-omni-flash 转写"]
    Keyword{"命中关键词?<br/>机票 / 登机牌 / 航班等"}
    Ignore["静默忽略闲聊"]
    HTTP["局域网 HTTP 手动触发<br/>POST :8095/trigger"]
    StartScan(["并行启动机票识别"])

    Prompt["预热缓存提示音 0ms<br/>收到，正在识别机票信息"]
    Camera["mediad 相机按需唤醒<br/>WS 8443 + 测光 + PNG 抓拍"]
    Agent["阿里云百炼视觉 / 智能体<br/>Bailian App 或 qwen3-vl-plus"]
    Lounge["隐私话术模板 + V17 测距查表<br/>隐藏行程与座位 + 步行米数与耗时"]
    TTS["TTS 语音合成<br/>edge-tts 或 DashScope"]
    Speaker["HAT 扬声器播报<br/>GStreamer 解码 + aplay<br/>播报期间抑制麦克风"]

    Mic --> VAD
    VAD -- "非人声 / 杂音" --> DropNoise
    VAD -- "检测到人声" --> VoiceSeg
    VoiceSeg --> AckCue
    VoiceSeg --> ASR
    ASR --> Keyword
    Keyword -- "未命中" --> Ignore
    Keyword -- "命中关键词" --> StartScan
    HTTP --> StartScan
    StartScan --> Prompt
    StartScan --> Camera
    Camera --> Agent
    Agent --> Lounge
    Lounge --> TTS
    Prompt -. "播完汇合 避免重叠" .-> TTS
    TTS --> Speaker
```

</details>

---

## V17 休息室测距与播报话术

识别到机票结构化字段后，系统会由本地模板统一生成播报文案并查表追加步行距离（不依赖大模型口算，确保数字 100% 准确）：

- **敬语与隐私规则**：
  - 统一以 **「尊敬的 XX 旅客您好」** 开场（未识别到姓名时为「尊敬的旅客您好」）。
  - 播报 **航班号、航站楼、登机口、登机/起飞时间** 以及 **从 V17 休息室出发的距离与步行耗时**。
  - **不播报出发/到达地（从哪飞哪）**，**不播报座位号**，保护贵宾厅旅客隐私（结构化字段仍保留在 `/health` 调试接口中）。
- **播报示例**：
  > `尊敬的JOHN DOE旅客您好，您乘坐的是AC 2505航班，登机口H22，登机时间为7点45分。从V17休息室前往H22登机口距离180米，步行约3分钟。`
- **内置测距数据**（[lounge_distances.json](ticket_assistant/data/lounge_distances.json)）：
  - **V17 国内休息室登机口**：`401–424`（120–610 米）、`926–929`（190–280 米），另保留测试演示登机口 `H22`（180 米，步行约 3 分钟）和 `7`（240 米，步行约 4 分钟），共 30 个登机口。
  - **周边地标**：北一指廊入口（400 米）、北二指廊入口（100 米）、奎元馆（390 米）、北一至北二中段步行梯/洗手间（280 米）、中转柜台（150 米）。
  - 支持将 `lounge.data_path` 指向自定义 `.json` 或 `.xlsx` 测距表，直接热替换数据（纯标准库解析，无需安装 `openpyxl`）。

---

## 目录结构

```text
ticket_assistant/
├── .env.example                      # 环境变量模板（复制到鸭子 .env 填写密钥，严禁提交真实密钥）
├── .gitignore                        # 忽略 .env / .venv / config.json / 测试 PDF / 缓存文件
├── config.example.json               # 完整配置模板（音频 VAD / 相机 AE / 百炼 / ASR / TTS / 休息室 / HTTP）
├── deploy.sh                         # 一键同步部署到鸭子本机并安装开机自启服务
├── ticket-assistant.service          # systemd 开机自启服务模板（含 OpenMP 单线程降温配置）
├── requirements.txt                  # 轻量化依赖（edge-tts + pysilero-vad）
├── docs/
│   ├── architecture-flow.mmd         # 端到端流程图 Mermaid 源码
│   └── architecture-flow.svg         # 端到端流程图矢量渲染图
├── ticket_assistant/
│   ├── config.py                     # 配置模型（.env + JSON + 环境变量覆盖）
│   ├── lounge.py                     # V17 休息室测距查表与步行时间估算（支持 JSON / XLSX）
│   ├── pipeline.py                   # 核心编排（VAD -> 轻提示音/ASR -> 并行提示+抓拍 -> 百炼 -> 测距 -> TTS）
│   ├── server.py                     # 局域网 HTTP 控制与调试接口 (:8095)
│   ├── main.py                       # CLI 入口（run / scan / speak / test-mic / test-camera）
│   ├── data/
│   │   └── lounge_distances.json     # V17 国内休息室登机口与地标测距数据（含 H22 / 7 演示数据）
│   ├── hardware/
│   │   ├── microphone.py             # HAT 右声道采集 + Silero 神经网络/能量双后端 VAD + 回声抑制
│   │   ├── speaker.py                # HAT 扬声器播放（PCM16 / WAV / GStreamer MP3）+ 柔音提示音合成
│   │   └── camera.py                 # mediad 按需唤醒租约 + media.sock 测光 + 转正 PNG 抓拍
│   ├── asr/
│   │   ├── base.py                   # ASREngine 接口与关键词匹配器
│   │   └── aliyun.py                 # 阿里云百炼 qwen3-omni-flash 流式 SSE 语音转写
│   ├── agent/
│   │   ├── base.py                   # FlightTicketInfo 数据模型与隐私语音话术格式化
│   │   └── aliyun_agent.py           # 百炼智能体 App API / qwen3-vl-plus / 占位模式自动路由
│   └── tts/
│       ├── base.py                   # TTSEngine 抽象接口与离线 mock 提示音
│       ├── edge.py                   # Edge-TTS（当前默认，免费免密）
│       └── aliyun.py                 # 阿里云 DashScope CosyVoice TTS 预留插件
└── tests/
    └── test_pipeline.py              # 17 项单元测试（纯标准库即可本地运行）
```

---

## 快速部署与开机自启

### 1. 一键同步代码并安装开机自启服务
在 Mac / Linux 主机进入仓库根目录执行（将 IP 替换为鸭子局域网地址）：

```bash
chmod +x deploy.sh
./deploy.sh radxa@192.168.50.154 --install-service
```

> 部署脚本默认排除 `.env`、`.venv`、缓存与测试 PDF，并直接通过阿里云 PyPI 镜像引导安装依赖，不依赖可能超时的 `apt-get`。

### 2. 配置阿里云百炼 API Key（仅存在鸭子本机 `.env`）
登录鸭子编辑 `/home/radxa/ticket_assistant/.env`：

```bash
ssh radxa@192.168.50.154 'nano /home/radxa/ticket_assistant/.env'
```

填入你的凭据（来自阿里云百炼控制台 → API Key）：

```dotenv
DASHSCOPE_API_KEY=sk-你的百炼API_Key
# 选填：如果已在百炼创建专属智能体应用，填入 App ID 即可自动走智能体 API；留空则自动使用 qwen3-vl-plus
ALIYUN_AGENT_APP_ID=
```

保存后重启服务使密钥生效：

```bash
ssh radxa@192.168.50.154 'sudo systemctl restart ticket-assistant && systemctl status ticket-assistant --no-pager'
```

---

## 查看日志与局域网控制接口

服务常驻运行在鸭子 `:8095` 端口，无需写代码即可在终端或浏览器调试：

### 实时查看运行日志
```bash
# 实时滚动查看 VAD 收音、语音转写、百炼视觉识别与 TTS 播报日志
ssh radxa@192.168.50.154 "journalctl -u ticket-assistant -f"

# 查看最近 50 条日志
ssh radxa@192.168.50.154 "journalctl -u ticket-assistant -n 50 --no-pager"
```

### HTTP 控制与诊断接口（浏览器 / `curl`）
| 接口 | 说明 | 示例 |
|---|---|---|
| `GET /health` | 实时状态、麦克风底噪/Silero 概率、最近转写与识别结果 | `http://192.168.50.154:8095/health` |
| `POST /trigger` | 手动触发一次拍照识别并播报（支持 `{"demo": true}`） | `curl -X POST http://192.168.50.154:8095/trigger -H 'Content-Type: application/json' -d '{}'` |
| `POST /speak` | 让鸭子直接播报一段指定中文 | `curl -X POST http://192.168.50.154:8095/speak -H 'Content-Type: application/json' -d '{"text":"请对准登机牌"}'` |
| `GET /frame` | 查看鸭子最近一次拍到的转正 PNG 照片 | `http://192.168.50.154:8095/frame` |
| `GET /audio/latest` | 下载鸭子最近捕获的一段人声 WAV | `http://192.168.50.154:8095/audio/latest` |

### 鸭子本机 CLI 单项测试命令
```bash
# 测 TTS + 扬声器播报
/home/radxa/ticket_assistant/.venv/bin/python -m ticket_assistant speak "你好，机票识别助手已就绪"

# 测 HAT 麦克风录音（3 秒）
/home/radxa/ticket_assistant/.venv/bin/python -m ticket_assistant test-mic --seconds 3

# 测相机按需唤醒与抓拍
/home/radxa/ticket_assistant/.venv/bin/python -m ticket_assistant test-camera

# 手动跑一次完整识别（加 --demo 可离线测试播报）
/home/radxa/ticket_assistant/.venv/bin/python -m ticket_assistant scan --demo
```

---

## 常用配置项说明

可在鸭子 `/home/radxa/ticket_assistant/config.json` 或 `.env` 中微调（改完后 `sudo systemctl restart ticket-assistant` 生效）：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `audio.vad_backend` | `"auto"` | `"auto"` 优先使用 Silero 神经网络 VAD，缺失时自动回退 `"energy"` |
| `audio.vad_speech_prob_start` | `0.60` | Silero 起录人声概率阈值（真实人声约 0.98，敲键盘/纸张约 0.01） |
| `audio.vad_silence_ms` | `600` | 说完停顿多少毫秒结束收音 |
| `audio.mic_pga_volume` | `74` | `aic3104` 硬件麦克风增益（0–119，74 约 +37 dB） |
| `voice_ack_cue_enabled` | `true` | 捕获人声送转写时是否轻响 95ms “叮”提示音 |
| `voice_ack_cue_volume` | `0.12` | 提示音音量（建议 `0.05`–`0.30`） |
| `camera.ae_settle_limit_s` | `2.5` | 相机冷启动曝光稳定等待上限（秒） |
| `asr.keyword_required` | `true` | 是否启用关键词门控（`false` 时任意人声直接触发拍照） |
| `lounge.current_lounge` | `"V17"` | 当前休息室 ID（内置 V17 国内休息室 28 个登机口 + H22 演示数据） |
| `lounge.data_path` | `""` | 留空用内置 JSON；也可指定自定义 `.json` / `.xlsx` 测距表路径 |
| `lounge.walk_speed_m_per_min` | `75.0` | 步行时间估算速度（米/分钟） |
| `tts.provider` | `"edge"` | `"edge"`（免密）或 `"aliyun"`（DashScope CosyVoice，需安装 `dashscope`） |

---

## 硬件适配要点（Radxa ZERO 3W + HAT）

1. **HAT 音频芯片（`TLV320AIC3104`）**：板载麦克风仅连接在 **右声道（`Mic3R`）**，左声道为静音。程序以双声道录制后自动提取纯右声道并开启硬件 `ADC HPF (0.0045xFs)`，同时避免启动直流台阶与 6 dB 混音衰减。
2. **与 `mediad` 共存不冲突**：绝不直接打开 `/dev/video0`，而是复用 `mediad` 的本机 WebSocket 信令与 HTTP `/frame` 输出，保证官方页面实时预览正常且空闲自动休眠。
3. **ARM64 CPU 降温控制**：`ticket-assistant.service` 配置了 `OMP_NUM_THREADS=1`、`OMP_WAIT_POLICY=PASSIVE`、`GGML_NUM_THREADS=1`，防止 OpenMP 忙等自旋占用多核，常驻内存约 47 MB、四核总 CPU 占用约 6%。

---

## 本地运行单元测试

无需连接鸭子硬件或联网，在仓库根目录用纯 Python 标准库即可运行全部 17 项单元测试：

```bash
python3 -m unittest discover -s tests -v
```
