# Microduck 局域网 HTTP 控制接口文档

本服务运行在鸭子机载端（默认监听 `0.0.0.0:8095`），局域网同 Wi-Fi 下无需鉴权即可直接调用，支持语音播报、头部相机抓图、全身动作控制、连招编排、视觉追踪与自然语言指令路由。

> 下文示例统一用环境变量 `DUCK` 表示鸭子地址，联调前先替换成鸭子当前局域网 IP：
> ```bash
> export DUCK="http://<鸭子IP>:8095"
> ```

---

## 一、调用约定与安全须知

1. **通用响应头**：所有接口均返回 `Cache-Control: no-store`。
2. **常用 HTTP 状态码**：
   - `200 OK`：执行成功（JSON 接口一般带 `"ok": true`）
   - `400 Bad Request`：缺少必填参数、JSON 格式错误或枚举值非法
   - `404 Not Found`：尚无可用资源（如 `/audio/latest` 尚未录到语音）
   - `409 Conflict`：动作被安全闸门拦截（例如未使能、正在执行其他动作、参数越界）
   - `500 / 503`：底层 `robotd` / 相机 / TTS 服务暂不可用
3. **工作模式 / 休闲模式分级安全边界**：
   - 开机默认处于 **工作模式（`work`）**：仅允许脖子以上动作（`express_emotion` / `chat_react` / `head_pose` / `head_expression` / `mouth_pose` / `start_eye_tracking`）、查机票、口语对话、使能/卸力及模式切换；任何走动、转向、跟随、过来找我、坐站、全身技能或自定义编排动作都会被安全闸门拦截并返回 `409 Conflict`（语音触发时会礼貌提示切换休闲模式）。
   - 说 **「切换休闲模式」** 或调用 `POST /robot/mode {"mode":"leisure"}` 解锁全部下肢与全身大动作；切回 `work` 时会自动停止正在运行的 `ComeToMe` / `FollowMe` 或行走动作。
4. **运动前置条件**：所有会驱动舵机的动作、连招与视觉追踪接口都要求鸭子已使能（`GET /robot/status` 返回 `readiness.motion_ready == true`）。未使能时可先调用 `POST /robot/enable`。
5. **安全与急停**：
   - 任意时刻调用 `POST /robot/relax` 可立刻中断当前连招并切断全部舵机力矩。
   - 物理手柄优先级始终高于 HTTP/AI 控制，操作手柄会立即接管并终止正在执行的 AI 动作。
6. **跨域说明**：当前未开启浏览器 CORS 响应头，推荐由后端服务、脚本或 Postman/curl 调用；如需前端浏览器直连，可按需开启 CORS。

---

## 二、HTTP 接口总览

| 分类 | 方法与路径 | 说明 |
| :--- | :--- | :--- |
| 状态监控 | `GET /` 或 `GET /health` | 查询服务整体运行状态、脱敏配置、最近识别与语音记录 |
| 相机抓图 | `GET /frame` | 自动唤醒头部 IMX219 相机并等待自动曝光稳定，返回竖屏转正 PNG（`720×1280`） |
| 语音录音 | `GET /audio/latest` | 获取最近一次 VAD 捕获到的音频段（`audio/wav`） |
| 语音播报 | `POST /speak` | 文字转语音并在鸭子扬声器播报（默认微软 Edge-TTS，已使能时自动张嘴对口型） |
| 机票识别 | `POST /trigger` | 手动触发一次拍照、机票视觉识别、休息室测距并语音播报 |
| 机器人状态 | `GET /robot/status` | 查询运行模式、就绪度、电量、CPU 温度、动作目录、追踪状态与对话窗口状态 |
| 运行模式查询 | `GET /robot/mode` | 查询当前处于工作模式（`work`）还是休闲模式（`leisure`）及允许/拦截工具清单 |
| 运行模式切换 | `POST /robot/mode` | 切换工作模式（`work`）与休闲模式（`leisure`）；切回 `work` 自动停步并停止跟随 |
| 免手柄使能 | `POST /robot/enable` | 执行两步上力使能（`robot.init` 回 HOME + `robot.enable` 启动平衡策略） |
| 单步回零 | `POST /robot/home` | 仅执行 `robot.init` 上力归位 HOME |
| 紧急卸力 | `POST /robot/relax` | 立即取消连招并切断全部舵机力矩（进入安全软态） |
| 单步动作 | `POST /robot/action` | 按 `tool` + `arguments` 执行单个机器人动作（完整列表见第三节） |
| 多步连招 | `POST /robot/sequence` | 顺序执行 1~8 步动作连招，坐姿接站立技能时自动插入起身衔接 |
| 自然语言路由 | `POST /robot/voice-route` | 传入中文口令走意图路由（支持仅预览或直接执行） |
| 追踪状态 | `GET /robot/track/status` | 查询视觉追踪/跟随实时状态（模式、FPS、目标框、ToF 距离、速度） |
| 启动追踪 | `POST /robot/track/start` | 启动视觉追踪：`eye`（眼神追踪）、`come`（过来找我）、`follow`（持续跟随） |
| 停止追踪 | `POST /robot/track/stop` | 立即停止当前追踪/跟随并回正头部 |

> **补充（鸭子原生相机服务 `:8080`）**：`http://<鸭子IP>:8080/` 为鸭子原生 WebRTC 实时预览页（信令 `ws://<鸭子IP>:8443`）；程序按需抓图建议统一调本服务 `GET :8095/frame`（自带冷唤醒与自动曝光等待）。

---

## 三、各接口请求与响应示例

### 1. 头部相机抓图：`GET /frame`

- 返回：`Content-Type: image/png`（竖屏已转正 `720×1280`）。
- 平时相机休眠防发热，冷唤醒约 1.5~2.5 秒；若相机已在工作则立即返回。

```bash
curl "$DUCK/frame" -o head.png
```

### 2. 文字转语音播报：`POST /speak`

- 底层默认使用微软 Edge-TTS（当前音色 `zh-CN-XiaoxiaoNeural`，免 Key），播报期间自动静音麦克风防回声，已使能时自动按音量包络驱动鸭嘴张合。

```bash
curl -X POST "$DUCK/speak" \
  -H "Content-Type: application/json" \
  -d '{"text": "你好，欢迎来到贵宾休息室！"}'
```

返回：
```json
{"ok": true, "spoken_text": "你好，欢迎来到贵宾休息室！"}
```

### 3. 手动触发机票识别：`POST /trigger`

请求体可选（均可省略）：
- `prompt`（string）：附加提示词
- `demo`（bool，默认 `false`）：是否走演示数据
- `announce`（bool，默认跟配置）：拍照前是否先播报提示语

```bash
curl -X POST "$DUCK/trigger" \
  -H "Content-Type: application/json" \
  -d '{"announce": true}'
```

### 4. 查询机器人状态：`GET /robot/status`

```bash
curl "$DUCK/robot/status"
```

关键返回字段：
- `mode` / `mode_label`：当前运行模式（`"work"` / `"工作模式"` 或 `"leisure"` / `"休闲模式"`）
- `readiness.motion_ready`：是否已使能可执行动作
- `readiness.sitting`：当前是否坐姿
- `readiness.battery_percent` / `readiness.cpu_temp_c`：电量与 CPU 温度
- `chat_window_active` / `chat_window_remaining_s`：25 秒连续对话窗口状态
- `catalog` / `custom_actions`：板端实际已加载的官方表情、身体技能、头部轴限位与自定义编排清单
- `tracker`：当前视觉追踪实时状态

### 5. 工作 / 休闲模式查询与切换：`GET/POST /robot/mode`

```bash
# 查询当前模式与工作模式白名单/黑名单
curl "$DUCK/robot/mode"

# 切换到休闲模式（解锁行走、转向、跟随、坐站、翻滚与自定义动作）
curl -X POST "$DUCK/robot/mode" \
  -H "Content-Type: application/json" \
  -d '{"mode": "leisure"}'

# 切回工作模式（仅限抬头、表情、张嘴、原地眼神追踪、对话与查机票；自动停止移动追踪）
curl -X POST "$DUCK/robot/mode" \
  -H "Content-Type: application/json" \
  -d '{"mode": "work"}'
```

### 6. 使能 / 回 HOME / 紧急卸力

```bash
# 完整两步使能（耗时约 2~4 秒，站稳后返回）
curl -X POST "$DUCK/robot/enable"

# 单步回 HOME
curl -X POST "$DUCK/robot/home"

# 紧急卸力（立即生效）
curl -X POST "$DUCK/robot/relax"
```

### 7. 单步动作：`POST /robot/action`

统一请求格式：
```json
{
  "tool": "<tool 名称>",
  "arguments": { ... }
}
```
完整 `tool` 清单与参数规范见下方 **第四节**。

### 8. 多步连招：`POST /robot/sequence`

- `steps`：1~8 个动作对象数组，每个元素为 `{"tool": "...", "arguments": {...}}`。
- 允许放入连招的 `tool`：`express_emotion`、`perform_skill`、`perform_custom_action`、`sit_down`、`stand_up`、`walk_short`、`stop_moving`、`head_pose`、`head_expression`、`body_pose`、`mouth_pose`、`wait`。
- 特性：若当前坐姿且下一步需要站立（如 `roulade`、`walk_short`、`kick_left` 等），系统会**自动先插入 `stand_up`** 再执行。

```bash
curl -X POST "$DUCK/robot/sequence" \
  -H "Content-Type: application/json" \
  -d '{
    "steps": [
      {"tool": "sit_down", "arguments": {}},
      {"tool": "wait", "arguments": {"seconds": 1.0}},
      {"tool": "perform_skill", "arguments": {"skill": "roulade"}},
      {"tool": "sit_down", "arguments": {}}
    ]
  }'
```

### 9. 自然语言意图路由：`POST /robot/voice-route`

- `text`（必填）：中文口令
- `execute`（bool，默认 `false`）：`false` 仅返回路由决策预览；`true` 直接执行动作或开口回复

```bash
# 仅预览决策（不实际执行）
curl -X POST "$DUCK/robot/voice-route" \
  -H "Content-Type: application/json" \
  -d '{"text": "往前走两步", "execute": false}'

# 直接按中文口令执行
curl -X POST "$DUCK/robot/voice-route" \
  -H "Content-Type: application/json" \
  -d '{"text": "向右转", "execute": true}'
```

### 10. 视觉追踪与持续跟随：`/robot/track/*`

`mode` 可选值：
- `eye`（别名 `eye_track` / `gaze` / `look`）：眼神追踪，原地不动脚，头颈平滑盯住人脸
- `come`（别名 `come_to_me` / `approach`）：找人并走到面前约 42cm 激光安全距离自动停下打招呼
- `follow`（别名 `follow_me`）：`NanoDet-Plus-m 320` 人体检测 + 14Hz ToF 融合持续跟走（`<= 60cm` 原地等、`>= 75cm` 续跟，最长 180s）

```bash
# 启动持续跟随
curl -X POST "$DUCK/robot/track/start" \
  -H "Content-Type: application/json" \
  -d '{"mode": "follow"}'

# 查询实时追踪状态（FPS / 目标框 / ToF 距离 / 速度）
curl "$DUCK/robot/track/status"

# 立即停止追踪并回正头部
curl -X POST "$DUCK/robot/track/stop"
```

---

## 四、`POST /robot/action` 全部 `tool` 清单

> 注意：`POST /robot/action` 面向动作执行工具；使能（`enable_robot`）、卸力（`relax_robot`）和视觉追踪（`start_eye_tracking` / `come_to_me` / `follow_me` / `stop_tracking`）请直接调用对应的专用接口（`/robot/enable`、`/robot/relax`、`/robot/track/start`、`/robot/track/stop`）。

### 1. 行走与转向：`walk_short` / `stop_moving`

- **`walk_short`**（4 个参数均必填，结束后自动停步，同步阻塞返回）：
  | 参数 | 范围 | 说明 |
  | :--- | :--- | :--- |
  | `vx` | `-0.3` ~ `0.3` | 前后速度（m/s），**正数往前**、负数后退 |
  | `vy` | `-0.2` ~ `0.2` | 左右侧移（m/s），正左负右 |
  | `vyaw` | `-1.5` ~ `1.5` | 转向角速度（rad/s），正左负右（实机常用 `±1.0`） |
  | `seconds` | `0.1` ~ `5.5` | 持续时长（秒） |

  **实机标定常用组合**：
  | 效果 | `vx` | `vy` | `vyaw` | `seconds` |
  | :--- | :--- | :--- | :--- | :--- |
  | 往前走两步 | `0.22` | `0.0` | `0.0` | `1.8` |
  | 往后退两步 | `-0.18` | `0.0` | `0.0` | `1.6` |
  | 原地右转约 90° | `0.0` | `0.0` | `-1.0` | `2.3` |
  | 原地左转约 90° | `0.0` | `0.0` | `1.0` | `2.3` |
  | 原地向后转 180° | `0.0` | `0.0` | `1.0` | `4.2` |
  | 向左平移 | `0.0` | `0.16` | `0.0` | `1.5` |
  | 向右平移 | `0.0` | `-0.16` | `0.0` | `1.5` |

- **`stop_moving`**：发送零速度指令停步，`arguments: {}`。

### 2. 头部控制：`head_pose` / `head_expression`

- **`head_pose`**（参数均可选，未传轴默认归 `0.0`，**会保持目标姿态不自动回弹**）：
  | 参数 | 范围（rad） | 方向说明 |
  | :--- | :--- | :--- |
  | `head_pitch` | `-1.57` ~ `1.57` | **负数抬头**（常用 `-0.4` ~ `-0.8`），正数低头 |
  | `neck_pitch` | `-1.57` ~ `1.04` | 脖子俯仰（正数后仰可配合抬得更高，负数前倾） |
  | `head_yaw` | `-2.5` ~ `2.5` | 转头（正数向左、负数向右） |
  | `head_roll` | `-0.43` ~ `0.43` | 左右歪头 |

  ```json
  // 抬头看人
  {"tool": "head_pose", "arguments": {"head_pitch": -0.6}}

  // 头部回正
  {"tool": "head_pose", "arguments": {}}
  ```

- **`head_expression`**：
  - `gesture`（必填）：`"nod"`（点头）、`"shake"`（摇头）、`"tilt_left"`（左歪头）、`"tilt_right"`（右歪头）、`"neutral"`（回正）

### 3. 身体姿态、坐站与嘴巴：`body_pose` / `sit_down` / `stand_up` / `mouth_pose`

- **`body_pose`**（短暂调整后自动复位，4 个参数均必填）：
  - `z`（`-0.025` ~ `0.01` 米，机身升降）
  - `pitch`（`-0.25` ~ `0.25` rad，前后倾）
  - `roll`（`-0.25` ~ `0.25` rad，左右倾）
  - `seconds`（`0.1` ~ `1.5` 秒）
- **`sit_down`**：坐下，`arguments: {}`（已是坐姿直接返回 `already_target`）
- **`stand_up`**：清除头部偏移并站起，`arguments: {}`
- **`mouth_pose`**：仅控制嘴巴开合不发声，`arguments: {"open": 0.0~1.0}`（`0` 闭嘴、`1` 最大张嘴）

### 4. 官方原生表情：`express_emotion` / `chat_react`

- **`express_emotion`**（带原生头/嘴/身曲线与默认鸭子音效），`arguments: {"emotion": "<值>"}`：

  | `emotion` 值 | 含义 | `emotion` 值 | 含义 |
  | :--- | :--- | :--- | :--- |
  | `yes` | 点头肯定 | `laugh` | 开心大笑 |
  | `yes_fast` | 快速点头 | `excited` | 兴奋 |
  | `no` | 摇头否认 | `mock` | 调皮卖萌 |
  | `curious` | 好奇歪头 | `defiant` | 不服气 |
  | `mmh` | 思考 | `angry` | 生气 |
  | `sad` | 难过 | `impatient` | 不耐烦 |
  | `devastated` | 伤心欲绝 | | |

- **`chat_react`**（轻表情附和，支持静音播放），`arguments: {"emotion": "<值>", "silent": true}`：
  - 允许白名单：`curious`、`mmh`、`yes`、`mock`、`laugh`、`excited`、`sad`、`no`、`defiant`
  - `silent`（bool，可选）：`true` 时仅做无声微表情，不播放原生鸭子音效

### 5. 官方身体技能：`perform_skill`

`arguments: {"skill": "<值>"}`：

| `skill` 值 | 含义 |
| :--- | :--- |
| `roulade` | 翻滚 |
| `kick_left` | 左脚踢 |
| `kick_right` | 右脚踢 |
| `roller_stand` | 滑轮站立 |
| `play_dead` | 装死 |
| `ground_pick` | 低头捡物 |
| `sit_toggle` | 起坐切换 |

### 6. 自定义全身编排动作：`perform_custom_action`

`arguments: {"action": "<值>"}`：

| `action` 值 | 名称 | 说明 |
| :--- | :--- | :--- |
| `bow_welcome` | 鞠躬欢迎 | 全身弯腰深鞠躬，起身抬头并语音播报「欢迎光临！」 |
| `look_around` | 左右张望 | 伸脖左右大幅扫视并微转身张望 |
| `shy` | 害羞 | 轻退半步、低头歪头躲闪视线后偷偷回看 |
| `dance_wiggle` | 跳舞扭屁股 | 原地快步扭转+左右横移踩点，同步摇头晃脑 |
| `taunt_come_here` | 嘲讽·你过来啊 | 原地抬下巴三连勾头招手，同步男声对口型喊出「哼……来呀！你，过，来，啊！」 |

### 7. 其他辅助工具

- **`run_sequence`**：也可通过 `POST /robot/action` 调用，等价于 `POST /robot/sequence`，`arguments: {"steps": [...]}`。
- **`wait`**（仅在连招 `steps` 内使用）：停顿等待，`arguments: {"seconds": 0.1~5.0}`（省略时默认 `1.0` 秒）。
- **`stay_silent`**：占位静默工具，不做任何动作。

---

## 五、常用联调组合示例（Python）

```python
import requests

DUCK = "http://<鸭子IP>:8095"

# 1. 检查是否已使能，未使能则自动上力
status = requests.get(f"{DUCK}/robot/status", timeout=5).json()
if not status["readiness"]["motion_ready"]:
    requests.post(f"{DUCK}/robot/enable", timeout=20).raise_for_status()

# 2. 抬头 -> 抓拍头部图像 -> 头部回正
requests.post(f"{DUCK}/robot/action", json={"tool": "head_pose", "arguments": {"head_pitch": -0.6}}).raise_for_status()
img = requests.get(f"{DUCK}/frame", timeout=10)
img.raise_for_status()
with open("head.png", "wb") as f:
    f.write(img.content)
requests.post(f"{DUCK}/robot/action", json={"tool": "head_pose", "arguments": {}}).raise_for_status()

# 3. 往前走两步 + 开口说话
requests.post(
    f"{DUCK}/robot/action",
    json={"tool": "walk_short", "arguments": {"vx": 0.22, "vy": 0.0, "vyaw": 0.0, "seconds": 1.8}},
    timeout=10,
).raise_for_status()
requests.post(f"{DUCK}/speak", json={"text": "我走过来啦！"}, timeout=15).raise_for_status()
```
