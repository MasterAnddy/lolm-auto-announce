# 开发交接说明

这份目录是 **Wild Rift 敌方技能监控 / 闪现计时器** 的可继续开发源码。推荐入口是 `启动新版闪现计时器.py`；`app.py` 是识别引擎与旧调试窗口，不是日常用户入口。

公开版基线（2026-11-27）：安装 `requirements.txt` 后，在 Windows 11、Python 3.12 下运行 `python -m unittest discover -s tests -q`，281 项通过，0 项跳过。2026-09-13 的 Windows 交接快照记录了当时的 241 项。

## 五分钟启动

前置条件：Windows 10/11、64 位 Python 3.12、Discord 桌面客户端。建议在项目目录执行：

交接包可直接双击 `SETUP_DEV_ENV.bat` 自动完成下面的两套环境安装，然后运行 `RUN_TESTS.bat` 和 `RUN_APP.bat`。手动等价命令如下：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
.\安装视频识别环境.bat
python ".\启动新版闪现计时器.py"
```

`安装视频识别环境.bat` 会单独创建 `.ocr_env` 并安装 PaddleOCR。这个环境体积很大且包含本机路径，因此不在源码包中。首次安装 Paddle 模型或依赖需要联网；安装完成后常规识别可在本机运行。

日常启动使用 `RUN_APP.bat`，它会调用 `.venv` 中的 Python。

## 首次配置

程序在配置不存在时会使用内置默认值，并允许从主界面创建配置。若希望预先准备文件，可复制示例：

```powershell
Copy-Item app_config.example.json app_config.json
Copy-Item local_ai_config.example.json local_ai_config.json
Copy-Item data\discord_channels.example.json data\discord_channels.json
Copy-Item data\discord_voice_config.example.json data\discord_voice_config.json
```

Discord Bot Token 只能写入本机 `data/discord_voice_config.json`，不要写进源码、测试、截图、提交记录或问题报告。直播与语音使用同一个 Discord 语音频道 ID；远程确认频道可单独配置。接手者需要使用自己的 Bot、服务器和频道。

本地视觉 AI 是可选功能。未创建配置文件时，程序会尝试本机 Ollama 接口；复制示例后，`enabled` 为 `false`。启用时可以指定本机或私网 IP 上的 OpenAI-compatible 服务，裁片由对应主机处理。模型不可用时，PaddleOCR、OpenCV 与状态机继续工作。

## 架构与数据流

```mermaid
flowchart LR
    A["Discord 窗口 / 手动截图"] --> B["直播区域定位与动态裁剪"]
    B --> C["规则 + OCR + 学习型阶段安全门"]
    C --> D["比赛阶段状态机"]
    D -->|"加载界面"| E["上下两排阵容识别"]
    D -->|"游戏计分板"| F["敌方五行阵容补全"]
    D -->|"游戏中"| G["金币 HUD 锚点与技能提示 ROI"]
    E --> H["敌方阵容与技能槽"]
    F --> H
    G --> I["OCR / 红字 / 技能解析 / 人工确认"]
    I --> J["冷却计时、日志、语音播报"]
    H --> J
```

主要模块：

| 文件或目录 | 职责 |
|---|---|
| `启动新版闪现计时器.py` | 新版 Qt WebEngine 界面、Discord/识别编排、确认队列、语音与生命周期协调 |
| `local_ui/` | 新版 HTML/CSS/JavaScript 界面，通过 Qt WebChannel 与 Python 通信 |
| `app.py` | 截图、Paddle 后端客户端、阵容/计分板/技能识别 Worker 与旧调试界面 |
| `discord_stream.py` | Discord 窗口枚举、直播区域裁剪、手机/iPad 判断、阶段分类与技能 ROI |
| `stage_classifier.py` | MobileNetV2 ONNX 特征与小型 `loading/not_loading` 安全分类头 |
| `match_lifecycle.py` | 排队、选人、加载、游戏、计分板、结算的状态转换与阵容清空门控 |
| `hybrid_recognition.py` | OCR、头像/技能模板与可选本地视觉 AI 的保守合并 |
| `local_vision_ai.py` | OpenAI-compatible 本地视觉候选客户端；只返回候选，不直接改业务状态 |
| `discord_voice.py` | Discord 语音播报与远程确认消息 |
| `cooldown_tracker.py` / `cooldown_panel.py` | 召唤师技能绝对截止时间、面板与手动修正 |
| `hero_data.py` / `spell_parser.py` / `summoner_data.py` | 多语言英雄目录、技能文本解析与冷却数据 |
| `opencv_templates.py` / `assets/` | 英雄头像和召唤师技能图标模板 |
| `paddle_video_backend.py` | 在独立 `.ocr_env` 中运行的 PaddleOCR JSON 行协议后端 |
| `scripts/` | 困难阶段画面标注、训练和源码交接打包工具 |
| `tests/` | 单元与回归测试；禁止依赖个人 Discord 配置和历史截图目录 |

## 关键设计约束

- 五种界面语言共用阶段流程、坐标逻辑和 PP-OCRv5 mobile 模型。语言设置切换阶段词、英雄名、技能别名及 Windows OCR 语言。
- 加载界面识别与阵容完整度是两件事。低置信加载只能请求确认，不能直接清空或覆盖阵容。
- 游戏中只在真实金币/商店 HUD 下方扫描技能提示。打开全屏商店、计分板、选人和结算时不能扫描商品格或队友提示。
- 自动结果不足 3/5 时不能覆盖已有阵容；用户手动修正后，本局自动结果不能悄悄改回去。
- 确认提示在 Discord 语音关闭或未连接时使用本机语音；连接后由 Edge 在线合成，在频道播放。合成或播放时出现的异常会记录在语音状态中。
- 技能归属可在本地或已启用的 Discord 确认频道作答；Bot 会把证据图、OCR 原文和候选发送到该频道。加载页、敌方上下排及补齐阵容在本地作答。
- 画面坐标必须以裁净后的游戏画面或视觉锚点为基准，不能以 Discord 外层窗口的固定像素为基准。

## 测试与常用开发命令

运行完整测试：

```powershell
python -m unittest discover -s tests -q
```

只跑阶段与 Discord 相关测试：

```powershell
python -m unittest tests.test_discord_stream tests.test_match_lifecycle tests.test_stage_classifier -v
```

做最小导入检查：

```powershell
python -c "import app, discord_stream, stage_classifier; print('imports ok')"
```

应用读取像素时优先使用 Pillow 的 `get_flattened_data()`，旧版使用 `getdata()`。

## 学习型阶段分类器

随包提供的模型、评估记录和标注清单：

- `models/stage_classifier/mobilenetv2-12.onnx`
- `models/stage_classifier/current/stage_head.npz`
- `models/stage_classifier/current/stage_meta.json`
- `models/stage_classifier/current/evaluation.json`
- `models/stage_classifier/labels.json`

困难画面会写入 `data/stage_training/inbox/`。公开版保留历史标签和预训练分类头，重训须另外准备截图和划分。各类别的样本要求及划分步骤见[中文使用说明](README.zh-CN.md#离线学习型加载页安全门)。

`tests/fixtures/stage_classifier_features.npz` 只保存三张历史回归画面经过冻结 ONNX 骨干得到的 1000 维数值特征，用于验证当前分类头；它不包含截图像素、OCR 文本或玩家名称。测试还会用纯色合成图实际运行一次 ONNX 骨干，因此特征夹具不会掩盖骨干缺失或损坏。

标注与训练：

```powershell
python scripts\label_stage_frames.py
python scripts\train_stage_classifier.py
python scripts\train_stage_classifier.py --activate
```

先不带 `--activate` 训练并检查候选目录中的 `evaluation.json`。分类头权重用训练集拟合，验证集用于选择超参数，验证和测试的负例共同决定加载概率门槛；两组的误报数与召回率共同决定能否激活。激活会保留上一版。从主窗口启动训练时，成功后会通知当前读取线程热加载。

## 本地生成文件

下面的文件都属于运行状态或隐私数据，已经写入 `.gitignore`，不应提交：

- `.venv/`、`.ocr_env/`、`__pycache__/`
- `data/discord_voice_config.json`、`data/discord_channels.json`
- `app_config.json`、`local_ai_config.json`
- `learned_data.json`、`last_roster.json`
- `实时OCR记录.txt`、`召唤师技能记录.csv`
- `debug_recognition/`、`work/`、`data/stage_training/`
- `models/stage_classifier/candidates/`、`models/stage_classifier/previous/`

需要共享一次失败案例时，只挑选与问题直接相关的裁片，并先检查其中是否包含 Discord 用户名、玩家 ID、频道名称或其他私人信息。绝不能分享 Bot Token。

## 接手与版本控制建议

原始工作目录不是 Git 仓库，因此交接 ZIP 是当前源码快照，不包含提交历史。解压并验证后建议立即建立基线：

```powershell
git init
git add .
git commit -m "Import Wild Rift monitor handoff snapshot"
```

修改识别逻辑时，优先把真实失败场景抽象为不含个人信息的合成测试，再改实现。阶段阈值、坐标和敌我判断不能只针对一种语言或一张分辨率打补丁。

## 重新生成安全源码包

在项目目录运行：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_source_handoff.ps1
```

脚本只复制明确允许的源码、模型、素材、文档和配置示例，生成 `MANIFEST.sha256` 后压缩；不会复制真实 Token、频道 ID、日志、OCR 调试截图、训练收件箱或虚拟环境。

## 已知环境问题

- Discord 硬件加速可能让 `PrintWindow` 或系统截图得到黑帧；可保持窗口可见、关闭 Discord 硬件加速或使用手动选区。
- 手动计分板定位 K/D/A 时需要可用的 Windows OCR；程序依次尝试所选语言、英语和系统默认设置。阶段判定可结合画面布局和后台 PaddleOCR，英雄名及技能 OCR 主要使用 PaddleOCR。
- 首次 PaddleOCR 冷启动和首次下载模型会明显慢于后续热识别。
- `app.py` 直接运行会显示旧调试界面；正式本地入口始终是 `启动新版闪现计时器.py`。
