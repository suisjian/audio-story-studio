# 音频故事档案 · Audio Story Studio

把一整个音频文件夹拖进来，软件会自动完成：

**内容去重 → 原语言字幕 → 双 ASR 共识校验 → 中文翻译 → 故事总结档案**

本地运行（FastAPI + 本机网页）。只有“翻译”和“故事总结”会把字幕文本发给所选的语言模型接口（DeepSeek API 或本地 OpenAI 兼容小模型）。
当前版本：0.3.0（工作流可配置）。

---

## 这台机器上怎么用

1. 双击项目根目录的 **启动软件.cmd**（或 start.bat）。
2. 会自动打开 http://127.0.0.1:8787 （端口被占用时自动换一个）。
3. 三种入口任选：
   - 把整个文件夹拖到绿色区域（浏览器会上传到本机 data/uploads）；
   - 点“选择文件夹”；
   - 在“本机文件夹路径”里填路径（例如 I:\某个音声作品），点“扫描并开始”：直接读原文件，不复制。
4. 设置里已经填好 DeepSeek Key 和 ASR 环境。ASR 运行环境、模型与 ffmpeg 已收进本软件目录（`asr_runtime\`、`models\`、`tools\`），不再引用 `D:\pyvideotrans`；整个软件文件夹可一起复制到别的盘/电脑。
5. 也可以直接双击根目录的 AudioStoryStudio.exe（0.3.0 打包版，见下文“exe 版”）。
6. 如果不想要浏览器 / 本地端口，用根目录的 **AudioStoryStudioDesktop.exe**（独立窗口桌面版，见下文）。

注意：不要同时运行其它占用显存的程序——Whisper + Qwen3-ASR 是先后加载的，但仍可能受其它显存占用影响。

---

## 0.3.0 新增：冲突听原声 + exe 打包

### 在冲突卡片上试听原音频

- 双 ASR 对比出现待确认段落时，冲突区顶部会出现一个“审阅播放器”（HTML audio）。
  它播放的是该组代表文件的原始音频，不转码（GET /api/batches/{bid}/groups/{gid}/audio，支持 HTTP Range，可拖动进度条）。
- 每张冲突卡片的标题行新增“▶ 试听此段”按钮。点击后播放器的 currentTime 会跳到该冲突的 start 秒并开始播放，
  到 end 秒自动暂停；也可以直接拖播放器进度条自己听。
- 播放器在冲突区滚动时是 sticky 的，往下看其他冲突时还能继续用。
- 它能播放的前提是浏览器/系统支持该音频编码（wav 最稳）；不同格式的重复音频是同一内容，这里放的只是代表文件。

### exe 版（AudioStoryStudio.exe）

- 根目录的 AudioStoryStudio.exe 是 PyInstaller one-file 打包的 v0.3.0 主程序，约 26.9 MB；双击即可打开（会有一个控制台窗口显示地址，随后自动打开浏览器）。
- 它读取 exe 所在目录的 data/settings.json 与 data/batches，所以请把 exe 留在 I:\翻译总结软件\ 根目录（和 data、models 同级），不要单独复制到别处后期待它知道当前设置。
- 如果 8787 已有同软件在运行，双击 exe 会探测 /api/health 后直接打开已有页面；否则自动选 8787（被其他程序占用时顺延到 8788…）。参数：--port、--host、--no-browser。
- exe 内包含：Python 运行时、FastAPI/uvicorn 等主程序依赖、app/ 代码与 static 页面、asr_worker.py。
  6.2 GB 的 Qwen/Whisper 权重、ASR 用的 Python 运行环境与 ffmpeg **不在 exe 内**，但已经放在同目录的 `models\`、`asr_runtime\`、`tools\`；它们是自包含文件夹的一部分，不是单文件 portable 包。
  这些路径已经改为相对软件目录存储（见下一节），所以把整个 `I:\翻译总结软件` 文件夹搬到另一个盘/另一台 Windows 电脑后仍能直接使用（前提是显卡/驱动能跑 CUDA；GPU 显存会自动重读）。
- 修改后重新打包：改完 app/ 或 static/ 的源码后，双击 build_exe.cmd（等价于 .venv\Scripts\python.exe -m PyInstaller --noconfirm --clean AudioStoryStudio.spec，再复制 dist\AudioStoryStudio.exe 到根目录）。
  首次需要 pyinstaller：uv pip install --python .venv\Scripts\python.exe -r requirements-build.txt。
  打包只是把当前源码做一个快照；源码、data、设置和已有结果都不受影响，所以后续修改不难：改源码 → 重跑 build_exe.cmd 即可。
- 打包用的入口是 exe_entry.py；生成的可执行文件和 build/dist 过程文件已加入 .gitignore，建议通过 GitHub Releases 分发而不是直接 commit 二进制。

### 自包含 ASR 运行环境（已不再依赖 D:\pyvideotrans）

- 已将原外部 ASR 环境整体搬进软件目录：
  - `asr_runtime\python\` ← `D:\pyvideotrans\env310`（Python 3.10 embeddable + appcode + site-packages）
  - `asr_runtime\_internal\` ← `D:\pyvideotrans\win-pyvideotrans-v4.11\_internal`（torch / transformers / qwen_asr 等）
  - `models\large-v3.pt` ← Whisper 权重；`tools\ffmpeg\` ← ffmpeg / ffprobe
  - Qwen3-ASR-1.7B / Qwen3-ForcedAligner-0.6B 原本就在 `models\`
- 设置里的 `asr_python`、`asr_bootstrap_paths`、`whisper_model_path`、`qwen_asr_dir`、`qwen_aligner_dir`、`ffmpeg_path`、`ffprobe_path` 现已指向上述目录，并在 `data/settings.json` 中存为**相对路径**（载入时相对软件根目录解析）；不再含任何 `D:\pyvideotrans` 引用。
- 为适配中文目录：`asr_runtime\_internal\nagisa\tagger.py` 打了小补丁（先 chdir 到数据目录，再用 ASCII 相对文件名让 DyNet 加载模型），解决带中文路径下 `qwen_asr` 导入失败。
- 已用新路径实跑：Whisper large-v3 与 Qwen3-ASR 1.7B 都在 `asr_runtime\python\python.exe` 下加载到 `cuda:0`，成功识别 `data/test_input/short20.wav`。
- 大小：`asr_runtime` 约 13.1 GB（含 appcode 内 junction 展开的重复 models/ffmpeg；属于复制冗余），`models` 约 9 GB，`tools\ffmpeg` 约 0.3 GB；需要整目录复制即可。`asr_runtime/`、`tools/` 已加入 `.gitignore`。

### 已放入的 Whisper large-v2 与 ChickenRice 日→中直译 CT2 模型

- `models\large-v2.pt` — OpenAI Whisper large-v2 官方原样权重，3,086,999,982 字节，SHA-256 `81f7c96c852ee8fc832187b0132e569d6c3065a3252ed18e56effd0b6a73e524`（与 openai-whisper `_MODELS` 一致）。从同哈希的 HF 字节镜像 `Angelholl/openai-whisper-pt` 获取。放入 `models` 后自动发现为 `whisper__large-v2-a8b7df` / 标签 **Whisper · large-v2**，可在设置下拉直接选；已用现有 whisper backend 实测 `cuda:0` 加载并转录 `short20.wav`。
- `models\whisper-large-v2-translate-zh-v0.2-st-ct2\` — ChickenRice 海南鸡饭 v2 日→中直译 CT2 模型（HF `chickenrice0721/whisper-large-v2-translate-zh-v0.2-st-ct2`，Apache-2.0）。含 config.json、model.bin（3,086,913,037 字节，SHA-256 `d9ede0107bf5eef437db3625216e2395aebafd0a72967c5583c6234659d18273`）、preprocessor_config.json、tokenizer.json、vocabulary.json、README.md。已接入 faster-whisper/CTranslate2 backend，自动识别为 **海南鸡饭 v2 · 日→中直译 (CT2)**，可用于校验 ASR 与“字幕校对”对照候选（不再作为“翻译方式”选项；作为校验 ASR 时不参与原文级冲突比对）。

### Qwen3-ASR 改用 CUDA 显存（0.3.0 后续修复）

- Qwen3-ASR-1.7B 和 ForcedAligner-0.6B 现在通过 device_map=cuda:0 加载到显卡，dtype=bf16（显卡不支持 bf16 时用 fp16），和 Whisper 一样用显存。
- 之前没有传 device_map，Transformers 默认把约 7GB 权重加载进系统内存，CPU 识别一段 458 秒音频用了 329 秒；CUDA 后 955 秒音频只用 42.8 秒识别（总耗时 56 秒）。
- 旧版 qwen_device / qwen_batch_size 设置已退出 UI：设备统一由 `asr_device` 控制；Qwen3 批大小固定用默认 4（`qwen_batch_size` 仅作为旧字段兼容保留，不再提供输入框）。
- 设备由 `asr_device` 统一控制（默认 `auto`：有 CUDA 用显存，没有则 CPU）；也可显式选 `cuda`（无 CUDA/显存不足会明确报错，不静默回退）或 `cpu`。旧的 `qwen_device` / `whisper_device` 字段已不再作为 UI 选项（保留向后兼容）。
- **动态显卡检测 + 模型是否合适本机显存的判断**：设置 → ① ASR 会在打开设置/切换主/校验 ASR/切换设备/重新识别模型时实时调用 `nvidia-smi`，显示**当前这台电脑的显卡型号、总显存、当前空闲显存**；并把所选模型（主/校验取较大者）的估算值与检测到的总显存/空闲显存比较，给出 **✓ 适合本机显存** 或 **⚠ 显存可能不足** 的结论。没有任何按电脑写死的“推荐显存”列表：换到另一台电脑会自动显示那一台的实际显卡信息并重新判断。
- 显存估算 `vram.estimate_model_vram`：**优先用本机实测自适应校准**——worker 运行时以 0.3s 间隔采样 nvidia-smi，取"峰值−基线"作为该模型真实占用，经 `vram_peak` 事件写入 `data/vram_calibration.json`（按 模型+后端+精度 键控、取历史最大）；下次估算优先用实测×1.05 安全余量，越用越准、跨机器自适配。无实测时回退到按模型大小/精度的公式（已用 RTX 5080 手动校准：Qwen3≈7.1G、large-v3/v2 .pt≈11.4G、turbo≈5.5G、CT2≈4.2G）。**CT2 回退公式按 compute_type 折算权重**（int8≈0.55×、int8_float16/bfloat16≈0.6×、fp16/bf16≈1×、fp32≈2×）。设置页提示会标注"本机实测校准"或"按模型大小估算"。实测仍随显卡/驱动/音频长度浮动，属参考性；选 cuda 显存不足或 OOM 时 worker 明确报错。

### 主 ASR / 校验 ASR 分别选择

- 设置 → 语言与 ASR 引擎现在有两个独立下拉：“主 ASR（字幕时间轴锚点）”和“校验 ASR（对照）”，可以分别选 Qwen3-ASR 或 Whisper；不再用两个复选框来推断副 ASR。
- 新增设置 secondary_engine（默认空=自动：用另一个引擎；可选 qwen3 / whisper）。若主/校验选了同一个引擎会阻止保存并提示；要只跑一个 ASR 不校验，把“ASR 次数”设为 1。
- 修改角色只影响之后新生成/重算的共识；已有 consensus 文件里保存的 primary_engine/secondary_engine 不会自动改。
- 设置里的两个下拉不再写死只有 Qwen3 / Whisper 两项：自动发现的模型（见下）也会出现在下拉里。

### 设置按 ASR / 翻译 / 总结 大类重排 + 海南鸡饭 v2（ASR校验/字幕校对）+ faster-whisper + 手动开始

- 设置弹窗现在按大类组织：**① ASR**（源语言、ASR 次数、主 ASR、校验 ASR、运行设备、faster-whisper 精度、动态显卡检测与模型是否适合本机显存的判断）；**② 翻译**（DeepSeek 官方/中转 API、第三方中转 API、本地小模型、不翻译；以及“字幕校对”对比开关与海南鸡饭 v2 直译模型选择）；**③ 总结**（独立选择 API，不和翻译绑定）。
- **字幕校对（翻译层对比 · 两方原文/翻译卡片）**：开启 `chickenrice_compare`（默认开）后，文本翻译（deepseek/custom/local）完成后再用海南鸡饭 v2 直译一遍音频，生成 `translation_compare.json`；组详情的“字幕校对 · 原文 / 翻译卡片”把两方并排展示，每一方都是**上面原文卡片、下面翻译卡片**：
  - **左侧 ASR 方**（如 Whisper large-v3）：原文卡片 = ASR 识别的日文原文字幕；翻译卡片 = 文本翻译 provider 的中文译文（`original_label` / `translated_provider` 标在标题/标签上）。
  - **右侧 海南鸡饭 v2 直译方**：**此模型不生成原文**，原文卡片保留为提示“此模型不生成原文（仅输出中文直译）”；翻译卡片 = 它直接输出的中文。
  - **可操作的翻译层字幕校对**：相似度三档配色（界面固定）：<20% 红「低相似度」、20%~50% 黄「疑似类似」、≥50% 绿；卡片头部有「相似度 XX%」徽标；工具条有红/黄/绿三色计数、已确认/未确认计数和「只看低相似度差异（红/黄）」筛选。每条卡片有「▶ 试听此段」（桌面版按条目 start/end 截 mp3 经 webview 桥播放；网页版跳到该段并自动暂停）；**直接点击左侧译文或右侧译文整块即采用该侧**（也可输入自定义文本 / 丢弃这条）；页面滚动位置在重绘后保留。选择会写回 `translation_compare.json`（`final_text`/`final_source`/`reviewed`）、`translation.json` 和 `translated.srt`/`bilingual.srt`/`translation_qa.json`，并立即重新导出；同时清空该组 `summary` 阶段，点“继续处理”只重跑总结。`original.srt` 不变。**「结束任务」时，字幕校对里尚未确认的条目自动沿用主 ASR 译文（左侧）作为最终字幕并标 reviewed，已有选择保持不变；接口返回 `auto_accepted` 条数。** 左侧音频列表每张卡片还有 **「本次跳过总结」** 勾选框（`POST /api/batches/{bid}/groups/{gid}/skip-summary {skip:true|false}`）：勾选后点“继续处理”时该组把 `stages.summary` 置 `skipped`（一次性：用后自动清 `skip_summary` 标记），不给这一篇重新生成总结，最终状态按满足处理；其它组照常总结。
- **双 ASR 中包含只输出中文直译的模型（如海南鸡饭 v2 CT2）时不再误报冲突**：这种模型不生成原文，拿它的中文输出与 V3 的日文原文逐字比较会把每条都判成低相似度/待确认冲突。现在 `asr_models.is_translate_only` 识别这类模型后自动跳过原文级冲突比对（`conflicts=0`、`needs_review=False`）：
  - 原文改由正常 ASR（如 Whisper large-v3）提供；如果原主 ASR 选的是直译模型而校验是正常 ASR，则自动改用正常 ASR 作为原文来源；
  - 直译模型的输出作为翻译候选；在“字幕校对 · 原文 / 翻译卡片”里与文本翻译译文按左右两方卡片对照（左侧原文卡片 + 翻译卡片；右侧提示“此模型不生成原文” + 它的中文输出）；
  - 该直译模型若已作为 ASR 引擎跑过，Stage 4c 直接复用它的 `asr_<id>.json` 片段对齐到原文字幕，不再重复加载模型；
  - consensus 里记录 `comparison_enabled=false`、`comparison_disabled_reason='translate_only_peer'`、`direct_translate_engines`；组详情显示说明“已跳过原文级冲突比对”，不会再出现“待确认段落/校对错误”。
- **旧批次修复**：如果某个批次的 `consensus.json` 是旧版按原文级混合语言比较产生的（例如 V3 日文 vs 海南鸡饭中文全部冲突），打开批次时 `GET /api/batches/{id}` 会返回 `mixed_compare_legacy=true`，页面顶部提示并出现 **「重新生成校对结果」** 按钮；点一次后 pipeline 会清理该组旧的 consensus/译文/校对卡片并重建为无冲突版本（ASR 已有结果复用；此操作会重新生成该批次的译文和卡片）。
- 已移除「自定义 ASR 显存档位」、单独的模型路径输入框、**Qwen3 显存批大小输入框**以及静态的每模型“推荐显存”清单：现在固定使用软件根目录的 `models` 文件夹（设置 → 高级里有“ASR 模型文件夹”只读路径 + **「打开 models 文件夹」按钮**，点击直接在系统资源管理器打开；不再提供路径输入框），Whisper .pt、Qwen3-ASR / ForcedAligner、CT2 模型全部自动识别；ASR 下拉里只显示模型名称（不再逐个标“显存需求约 X GB”），显存适配改由**动态显卡检测 + 所选模型判断**在提示条里给出（不再分轻/中/重档，也没有档位定制）。
- 新增 **faster-whisper / CTranslate2 ASR 后端**：`models/` 中带 `config.json + model.bin` 的目录自动识别为 CT2 模型（id 前缀 `fw__`）。`whisper-large-v2-translate-zh-v0.2-st-ct2` 被识别为 `task=translate` 的 **海南鸡饭 v2 · 日→中直译 (CT2)**，会出现在主/校验 ASR 下拉里。⚠ 它输出中文，不是日文原文：做校验 ASR 时不会参与原文级冲突比对（见上），只作为中文翻译候选与校对卡片右侧输出；不再作为“翻译方式”选项。
- 新增 `faster_whisper_compute_type`（auto / float16 / bfloat16 / int8_float16 / int8_bfloat16 / int8）：同一个 CT2 模型可以用精度档省显存/换速度。
- 新增 `asr_device`（auto / cuda / cpu，默认 **auto**）：所有本地 ASR 共用；auto 有 CUDA 用显存、没有则 CPU；显式选 CUDA 且无 CUDA/显存不足会报错。
- **「翻译方式」已移除海南鸡饭 v2 选项**：翻译方式现在只可选 `deepseek / custom / local / none`；旧 settings/批次里的 `translation_provider='chickenrice'` 自动回退为 `deepseek`（文本翻译）。海南鸡饭 v2 只保留两个用途：① 校验 ASR（ASR2，原始输出仅留内部用于校对，不参与原文级冲突、不导出）；② “字幕校对”的对照候选（`chickenrice_compare` 默认开，模型由 `chickenrice_model_id` 选定；若校验 ASR 已是海南鸡饭则直接复用其输出）。`chickenrice_translate.py` 的 `translate_cues` 仍用于校对候选生成。另有 `custom` 第三方中转 API（`custom_llm_base_url / custom_llm_model / custom_llm_api_key / custom_llm_temperature`）和独立 `chickenrice_model_id`。
- **总结 API 完全独立配置**：`summary_provider` 可选 deepseek / custom / local，分别读取 `summary_deepseek_*`、`summary_custom_llm_*`、`summary_local_llm_*`，不再复用翻译区域的任何 Base URL / API Key / 模型。设置 → ③ 总结里有三组独立表单（DeepSeek 官方 / 第三方中转 / 本地小模型）和独立的清除 Key 按钮。旧的 `summary_provider='inherit'` 自动迁移为 `deepseek`；旧设置文件第一次加载时会把翻译的 API 配置复制一份作为总结的初始值，之后各改各的互不影响。总结阶段调用 `chat(..., purpose='summary')`，缺失所需总结 Key 时提示到“设置 → ③ 总结”配置。
- **拖入音频后不再自动开始**：拖入/选文件夹/上传扫描完成后批次进入 ready，按钮显示“开始处理”；可先在“本批次流程选项”里选 ASR 次数/对比/翻译方式/总结，再点“开始处理”或“应用并继续处理”。API 的 `auto_process` 默认改为 false。如当前批次刚扫描未开始，保存设置后新的全局流程选项也会同步到它。
- **翻译按句缓存 / 断点续翻**：`app/translation_cache.py` 以 (provider, model, 术语表, 原文句) 的 SHA-256 为键把译文存到 `data/translation_cache.json`。`translate_cues` 每批先查缓存，命中的句子直接复用、**只有未缓存的句子才调用 API**；中断后重跑时已翻过的句子免费复用，实现续翻。设置 → ② 翻译显示缓存句数并提供「清除翻译缓存」（`POST /api/translation-cache/clear`）以便全部重翻。缓存上限 2 万句（`MAX_ENTRIES`，超出按插入顺序淘汰最旧条目），不会无限增长。
- **扫描失败可重试**：扫描阶段崩溃/中断的批次（无 groups）在批次头部显示「重新扫描」按钮（`POST /api/batches/{id}/rescan`），无需重新拖入。
- **日常存储维护（app/maintenance.py）**：
  - 每个组完成并导出字幕后自动删除 `prepared.wav` 与残留 `*.parts.json`（重跑时按需重新准备，不会影响冲突试听/结果文件）；
  - `run.log` 超过 512KB 自动原地轮转保留尾部 256KB；
  - 启动时与设置 → **④ 存储维护 → 「清理临时文件」**（`POST /api/maintenance/sweep`）会清理：已完成组的 prepared.wav、过期分块检查点、孤儿 `data/uploads/<已删除批次>`、`*.tmp` 残留和超大日志；**不删除字幕/译文/总结/共识/ASR 结果，跳过正在运行的批次**；
  - 实测对旧批次清理释放 421.5MB（482MB → 约 66MB），其余为必须保留的结果 JSON/SRT；
  - ASR 运行时中未被三个本地后端使用的 GUI/TTS 包（gradio、gradio_client、wandb、PySide6/shiboken6、speech_recognition、perth、diffusers、piper 等）已移除，`asr_runtime` 7.81GB → 7.32GB；Whisper turbo、Whisper CT2 直译、Qwen3-ASR 三个后端均已实测可运行（Qwen 需要保留 nagisa）。
- **识别分块 + 断点续跑**：`asr_worker` 把长音频按 ~120s 切块（切点选在附近最安静处，避免切断词语），每块识别完立即写入 `<asr结果>.parts.json` 检查点；中断后重跑只补未完成的块，不再从 0 重识别整文件。Whisper 与 faster-whisper 均支持；Qwen3 仍整文件识别。块边界由音频确定性计算，音频变化时检查点自动作废。
- **中断恢复 + 手动停止 + 卡死看门狗 + ASR 实时进度**：
  - 启动时 `pipeline.recover_interrupted()` 会把仍停在 `processing/queued/scanning/queued_scan/uploading` 的旧状态批次标为 `partial`，提示“上次处理被中断…点击继续处理”，按钮可点；已完成阶段保留，中断时尚未写出结果文件的阶段会重跑（扫描阶段中断也不再永久卡住）。
  - 批次运行中顶部出现 **「停止」** 按钮（`POST /api/batches/{id}/cancel`）：设置取消事件，`run_engine` 在下一个轮询周期 kill 当前 ASR worker 并返回 -9；翻译阶段在每批 API 调用之间（progress 回调）与各阶段边界检查取消事件、摘要阶段在每组之间检查，因此翻译/总结阶段点停止也会在当前请求返回后停下。停止后批次置 `partial` 可继续；「结束任务」保留 `manual_ended` 并置 `ended`，之后点“继续处理”会清除 `manual_ended` 重新正常完成（不再被强制改回 ended）。
  - `run_engine` 增加**无输出看门狗**（默认 1800s 无任何 stdout 判定卡死，kill worker 返回 -8），避免 worker 挂起时单线程执行器被永久阻塞。
  - `run_engine` 重构为：reader 线程只解析 stdout 入队，**所有 log/on_event 回调都在主线程执行**，消除跨线程改 batch 字典与“残留 reader 写错引擎进度”的竞态；ASR 进度统一为 0–100 百分比口径。
  - Whisper/Qwen 运行时把 tqdm 百分比解析进批次进度（约 1 秒节流），长音频不再长时间只显示“模型已载入，开始识别…”。
  - 前端轮询重渲染组详情时**保留冲突自定义输入框内容、焦点与滚动位置**，处理中不再冲掉正在输入的文字。
- openai-whisper 的“档位”是**不同的模型文件**：tiny / base / small / medium / large-v1 / large-v2 / large-v3 / turbo（大小与速度/显存不同，可在 models 里放多个 .pt 并在下拉里选择）；同一模型在 openai-whisper 里不能改计算精度，但换成 faster-whisper/CT2 后端后可用 `faster_whisper_compute_type` 对同一模型做 int8/float16 等精度档。

### 拖入单个/多个音频 + 自定义 ASR 模型自动识别 + 显存提示

- 拖拽区现在支持单个音频、多个音频、整个文件夹（网页版走上传，桌面版通过 pywebview WebView2 的 DOM drop 事件拿真实路径，不经过上传）。**桌面版把文件拖到窗口任意位置都可以**（document 级 dragover/drop 允许 + body 级 DOM drop 监听），不只限拖拽区。也可以点“选择音频文件”用系统文件选择器选一个/多个。若拖入后仍无反应，可看 `data/drop_debug.log`（记录是否收到 drop、是否拿到真实路径）。
- 修复拖入日文/中文文件名无反应：Windows 控制台默认 GBK，`print(paths)` 遇到 `♪` 等字符会抛 UnicodeEncodeError，导致后面的 JS 扫描调用没执行。现在控制台用 `ascii()` 安全输出，诊断日志仍写 UTF-8；已加回归测试。
- 新增 `POST /api/batches/scan {paths:[...]}`（也可把 `path` 直接指向一个音频文件）：只扫描指定的文件，不会顺带扫描它所在文件夹里的其它音频；每条音频生成一个批次组，支持多个文件来自不同目录。
- 自定义模型自动发现：软件根目录的 `models` 文件夹（与 data 目录同级；设置里的 `custom_models_dir` 旧字段仍兼容，但界面保存时会固定清空为软件 `models`）中，`*.pt` 自动识别为 Whisper 模型；含 `config.json` 且 `thinker_config.model_type == qwen3_asr` 的目录自动识别为 Qwen3-ASR 模型（Qwen3-ForcedAligner 会被排除）。
- 发现的模型会自动出现在“主 ASR / 校验 ASR”下拉里，选项标注“（自定义）”；每个模型有稳定的、适合做文件名的 engine id（如 `whisper__large-v3-turbo-1a2b3c`）。把模型放进 `models` 后，设置页显示当前模型文件夹路径（如 `I:\翻译总结软件\models`），点 **「打开 models 文件夹」** 直接打开资源管理器放模型，再点“重新识别模型”即可刷新。
- 显存适配：设置页 `asrVramHint` 每次打开/切换后调用 `nvidia-smi` 读取本机显卡型号/总显存/当前空闲显存，显示“检测到显卡：…”，再把所选主/校验 ASR 中较大的显存估算值与之比较：
  - 预估 > 总显存 90% 或 > 当前空闲 − 512MB → ⚠ 显存可能不足；否则 → ✓ 所选模型适合本机显存；
  - 未检测到 NVIDIA 显卡/nvidia-smi → 明确提示无法判断；“自动”设备模式会走 CPU（很慢），显式 CUDA 会报错；
  - 设备选 CPU 时提示显存判断不适用。
  批次开始时 pipeline 也会用 `vram.preflight` 把显卡信息和 warning 写入日志/`notice`/`batch['vram_check']`（与之前一致）。估算值 `estimate_model_vram` 已按实测校准（见上），但没有静态的每模型“推荐显存”显示，也不再提供档位定制。
- 模型文件夹自动识别：设置 → 高级里的“ASR 模型文件夹”现在**只读显示软件根目录的 `models` 实际路径**，旁边是 **「打开 models 文件夹」按钮**（调用 `POST /api/open-models-dir`，Windows 下用 `os.startfile` 打开资源管理器；目录不存在会自动创建）。`*.pt`→Whisper；`config.json+model.bin`→CT2；`model_type=qwen3_asr`→Qwen3-ASR；ForcedAligner（qwen3_forced_aligner）会自动配套识别。**不再提供模型文件夹路径输入框，也不再单独填 Whisper / Qwen3 / ForcedAligner 路径**；把模型放进打开的这个 `models` 文件夹后点“重新识别模型”。
- 换电脑：把软件文件夹复制过去后，打开设置会自动用那一台电脑的 `nvidia-smi` 读取实际显卡型号/总显存/空闲显存，并重新判断所选模型是否合适，不需要手改任何显存数值。ASR Python、ffmpeg 和模型文件夹路径均存为相对软件目录的路径，整个文件夹复制后可继续使用。

### 软件内文档查看器 + Word 导出（修复桌面版点击输出卡死）

- 原因：桌面版没有 HTTP 服务，之前点“下载”区的 ASR 结果链接会尝试打开 /api/... 地址，WebView2 跳转后无法返回，看起来卡死。
- 现在点击任何输出条目都会在软件内弹出文档查看器，不跳转浏览器/不打开外部程序：Qwen3 原始结果显示识别全文 + 带时间戳明细；Whisper 结果同理；SRT/MD/JSON 输出直接显示文本。
- 查看器里 Qwen3 / Whisper 结果有“导出 Word (.docx)”按钮（python-docx 生成：标题、元信息、识别全文段落、时间戳表格，可在桌面版弹另存为对话框；网页版走 /api/batches/{bid}/groups/{gid}/word/{engine} 下载），所有输出还有“另存原文件”。
- 原来的 /api/.../files/{name} 下载接口保留；网页版也可以走软件内查看器。

### 冲突审阅降噪 + 翻译 JSON 截断修复（0.3.0 后续）

- 之前把几乎每个“小差异”和“副 ASR 独有碎片”都列成待确认，加上同一个副 ASR 段落会被多个主段重叠引用，12 个文件里出现了 803 条待确认（大量重复）。
- 现在默认 review 阈值 consensus_review=0.5：只有相似度低于 0.5 的高疑点 conflict 才需要人工确认；agree、minor、相似度≥0.5 的 conflict 自动采用主 ASR，副 ASR 独有的碎片自动忽略（默认仍采用主 ASR）。人工已确认的裁决永远保留。
- 迁移已有批次后，待确认从 803 条降到 145 条（每段 0–29 条；人工已确认的 11 条仍保留为已确认），不再显示重复的 secondary_only 碎片。
- 冲突候选翻译失败原因：g005 一次请求的候选文本太多时 DeepSeek 返回被截断的 JSON（JSON 结构不完整）导致整个组失败。现在 conflict 候选翻译默认每批最多 20 条 / 2200 字符；也支持从截断输出里回收完整条目（_salvage_translations），只补缺的 id；重试时同样可回收。
- 迁移脚本只改 consensus 的 needs_review/auto_accepted 等派生标记，不改 final_text，所以已完成的翻译/总结不需要重做；只重跑 g001（有已保存裁决）和 g005（之前失败）留下的阶段。

### 试听音频过短修复

- 原因：冲突段的 start/end 来自 Qwen3 ForcedAligner，很多 token 是 0 宽度（g001 793 个里 342 个），所以“试听此段”只有 0.4 秒；另外桌面版之前把片段硬截到 60 秒，长冲突（如 180 秒字幕）也只播前 60 秒。
- 现在给每个待确认冲突计算 review_start / review_end：按副文本找到最近的 Whisper 段并取并集，再保证至少按文字长度估算的时长（每分钟 6 字/秒左右），两端加 0.3 秒缓冲；字幕原始 start/end 不动。
- 桌面版试听改用 review_start/review_end，不再硬截 60 秒（安全上限 300 秒），片段改 16k 单声道 MP3 64kbps 以减小 JS bridge 体积；网页版试听同样用新窗口。
- 迁移 141 条待确认后，最短 2.1s、最长 188.8s，全部覆盖候选文字；你之前确认的裁决不变。

### 一键应用 ASR 字幕 + 字幕自动写到音频文件夹

- 冲突区上方新增“一键应用整份 ASR 字幕”按钮：主 ASR 的引擎一个、校验 ASR 的引擎一个；点击后会确认“覆盖人工选择”，然后本组全部 needs_review 冲突统一采用该引擎的候选文本，清空待确认队列，并自动继续翻译、总结。
- 批次顶部新增动态的“整批应用 <ASR> 字幕”按钮：按本批实际用到的 ASR 模型生成（双 ASR 会有两个，自定义模型也会列出）；点哪个就给全批所有有冲突的组统一采用该 ASR，并自动开始继续处理。
- 每个组处理完成（以及组详情里的“保存到音频文件夹”）时，按下面布局导出（**不再导出 ASR1/ASR2 原始字幕**）：
  - **中文成品** `<音频同名>.zh.srt`：写在**每个源音频所在目录**（重复音频的每个成员目录都写），即音频旁直接可用的中文字幕。
  - **原文 / 双语**：写到**每个音频所在目录下的「字幕存档\<音频名>\」**里，即 `音频目录/字幕存档/音频名/original.srt`、`.../bilingual.srt`（`ARCHIVE_DIRNAME='字幕存档'`）。每个音频一个以音频名命名的子文件夹：不同子目录的同名音频各存各的、不会互相覆盖；一次拖入散落多目录的文件也不会把存档建到盘根或因根目录只读而静默丢失。中文 `.zh.srt` 仍就近写在每个音频旁。
  - 组详情的“两套 ASR”仍按 `ASR1 · 模型` / `ASR2 · 模型` 标注（仅内部标识，原始结果留在 data/batches 内用于校对，不导出）。
  - 已有旧批次无需重新翻译：打开组详情点一次「保存到音频文件夹」即按新布局重写（旧的 `.ASR1/.ASR2` 文件不会自动删除，可手动清理）。
- `group.exported_subtitles` 记录文件/目录与时间，页面的“音频文件夹内的字幕”区会列出实际写入路径；`POST /api/batches/{bid}/groups/{gid}/export-subtitles` 可手动重写。
- 现有批次已立即补写：音声目录 24 个 .srt、EX 目录 12 个 .srt（每音频 3 份）。

---

### 独立窗口桌面版（AudioStoryStudioDesktop.exe）

- AudioStoryStudioDesktop.exe 是真正的桌面窗口版：双击后弹出一个应用窗口（窗口模式、没有黑控制台），不打开浏览器，不监听 8787 或任何端口。
  窗口用 pywebview（Edge WebView2，Windows 自带运行时）渲染，HTML/CSS/JS 已内联；所有业务调用经
  window.pywebview.api → DesktopApi.http_request → FastAPI TestClient（ASGI 进程内调用），没有本地 HTTP 接口。
- 使用差异：选文件夹走系统文件夹对话框（点击绿色区域、“选择文件夹”或“浏览…”都会弹），选完直接扫描本机路径，不复制文件。
  桌面版也支持把单个音频、多个音频或文件夹拖到窗口任意位置（不只是拖拽区；pywebview 的 WebView2 DOM drop 事件会给出真实路径，直接按 `paths` 建批次）；也可点“选择音频文件”。diagnostics：`data/drop_debug.log` 会记录 drop 事件里的文件名/路径。
  其余设置、批次选项、冲突中文对照、裁决、继续处理、日志、下载等与网页版一致。
- 桌面版“▶ 试听此段”：点击后由进程内 bridge 用 ffmpeg 从原音频截取该冲突前后少量缓冲的
  16k 单声道 WAV（最多 60 秒），以 data URL 交给 audio 控件；不经过 HTTP。
  网页版仍然播放整文件并 Range 跳转。
- 桌面版已加 Windows 命名互斥锁（单实例）：已有 AudioStoryStudio 窗口时再次双击 exe 会提示“已经在运行中”，不会出现两个窗口同时读写同一份 data；只有 `--smoke-test` 会跳过该锁。
- exe 中包含 pywebview/pythonnet 等窗口依赖；Windows 需要 WebView2 Runtime（Win11 自带；这台机器已实测可用）。
  模型、ASR Python 环境和 ffmpeg 同样不包含，仍从 data/settings.json 的路径读取。
- 重新打包：双击 build_desktop.cmd（等价于 .venv\Scripts\python.exe -m PyInstaller --noconfirm --clean
  AudioStoryStudioDesktop.spec 然后复制 dist\AudioStoryStudioDesktop.exe 到根目录）。
  requirements-build.txt 已包含 pyinstaller 和 pywebview。旧的网页版 AudioStoryStudio.exe 仍可继续使用。

---

## 这版新增：流程自主选择 + 冲突候选中文对照

### 1. 两种层面都能选

- **全局默认**：右上角“设置 → 默认处理流程（用于新批次）”里设好，新扫描/新上传的批次会快照一份。
- **每个批次单独改**：批次页顶部有一行“本批次流程选项”，可随时修改；点“应用并继续处理”保存并继续跑。

可选项目：

| 选项 | 可选值 | 说明 |
|---|---|---|
| ASR 次数 | 1 / 2 | 1 次只用主 ASR；2 次会跑两个已启用的 ASR |
| 两次 ASR 对比 | 开 / 关 | 仅 2 次时有意义。关掉 = 两个结果都保存，但原文字幕直接用主 ASR，不做比对、不标冲突 |
| 翻译方式 | DeepSeek API（官方/中转）/ 第三方中转 API / 本地小模型 / 不翻译 | 本地小模型走 OpenAI 兼容接口；海南鸡饭 v2 不再是翻译方式选项 |
| 是否生成故事总结 | 开 / 关 | 关掉后总结阶段标为 skipped |
| 总结 API | DeepSeek API / 第三方中转 API / 本地小模型 | 使用总结自己的独立 API 配置（`summary_*`），不复用翻译的 Key/Base URL/模型；旧值 inherit 自动转 deepseek |

修改选项时不会白白重跑已经做完的步骤：改 ASR 次数/对比会清掉 consensus 及下游（已有 ASR 结果文件会复用，只补缺的模型）；改翻译只清翻译及下游；只改总结开关/provider 就只清 summary。清掉的内容会在点“应用并继续处理”后重新生成。

选 2 次 ASR 但设置里只勾了一个引擎，会明确报错；可以到设置里勾上两个，或把 ASR 次数改回 1。服务未配置（比如 DeepSeek Key 没填）时，识别和已有阶段的结果会保留，页面顶部会提示缺少哪个 provider。

### 2. 本地小模型（OpenAI 兼容）

设置 → “本地小模型设置”里填：

- Base URL：例如 Ollama 是 http://127.0.0.1:11434/v1 ，LM Studio 是 http://127.0.0.1:1234/v1 ；
- 模型名称：例如你在 Ollama 里 pull 的那个模型名（qwen2.5:7b、qwen3:4b 等，按你本机实际为准）；
- API Key：可选，本地服务通常不用。

实现走 /chat/completions。如果本地服务不支持 response_format 的 json_object，会收到 400/422 后自动去掉 response_format 再重试。**这台机器目前没有运行 Ollama/LM Studio，也没装本地翻译模型**；需要你先启动对应服务并 pull 一个模型，否则选本地会提示未配置模型名。DeepSeek 与本地 provider 不要混为同一种 Key：清理本地 Key 有独立按钮。

### 3. 冲突候选的中文对照（重点）

双 ASR 对比时，一个冲突段落会有两边候选原文。现在流水线在正常翻译完成后、总结之前多做一步：

- 对每个 needs_review 段落的 primary_text 和 secondary_text 分别翻译成简体中文（相同文本会去重只翻一次）；
- 写回 consensus.json 每个 unit 的 primary_text_zh / secondary_text_zh；
- conflicts.json / 界面里，两个候选按钮下方都会显示“中文：...” ，上面保留原语言原文；
- 你直接看中文的两种意思选“主 ASR / 校验 ASR”，或输入自定义文本（建议确认后）；
- 翻译方式选成“不翻译”时，候选中文不会生成。

这一步在阶段里记为 conflict_translate。保存人工裁决后照旧会清掉 translate/summary，点“继续处理”会重新翻译并总结；候选译文会随 consensus 保留。

---

## 当前版本做了什么

### 1. 文件夹扫描与内容去重（app/dedupe.py）

参照你 autotool 里 batchtool/batch.py 的思路，重写成了独立模块：

- **完全一致**：整文件 SHA-256 分组；
- **时长粗筛**：只有时长接近（相差 ≤ max(1.5s, 0.4%)）才做指纹比较；
- **近似重复**：取 15% / 50% / 85% 三段解码成 8k 单声道；每 10ms 算 RMS 包络，包络互相关找粗 lag；再在 ±25ms 内做 PCM 归一化互相关（先粗采样后细采样）；三段中最小波形相关 ≥ 0.90 判为同内容。

同组只把**代表文件**送入 ASR / 翻译 / 总结。代表优先顺序：无损 → 采样率高 → 码率高 → 文件大。
相关度与成员写入组信息，在界面上能看到（例如 clip45.wav 组并掉 clip45.m4a 和 clip45.mp3，相关度 0.999 / 0.998）。
支持 wav / mp3 / flac / m4a / aac / ogg / opus / wma / aiff / ape / wv，以及带音轨的 mp4/mkv/m4v/webm。

### 2. 声道分析与音频准备（app/audio_analysis.py）

对双声道音频取头/中/尾窗口，计算左右 RMS 与相关度：

- 单声道 → 直接识别；
- 左右几乎一致（相关度 ≥ 0.97）→ 只取左声道，避免混音梳状滤波；
- 一侧几乎无声 → 只取有声的那侧；
- 左右差异较大 / 部分相关 → **界面上会显示警告**，默认混成 16kHz 单声道交给 ASR。

所有决定写入每组的 prep.json，界面显示“声道分析”提示。

**未实现（下个版本）**：左右声道独立识别后合并、VAD 语音活动过滤、人声/伴奏分离、说话人分离。
这一版用“声道分析 + 能选则选”降低常见问题，并用 Whisper 的 condition_on_previous_text=False、温度回退、no_speech_threshold 等参数减少静音段重复幻觉。

### 3. 双 ASR 与原语言层共识（app/consensus.py）

默认配置（已验证）：

- **主 ASR（时间轴锚点）**：Qwen3-ASR-1.7B + Qwen3-ForcedAligner-0.6B
- **校验 ASR**：Whisper large-v3（本地 .pt）
- 两者读同一份 prepared.wav。

流程：

1. 对两份转写做 NFKC、小写、去标点和空白后，用字符级 difflib.SequenceMatcher 做全局对齐；
2. 以主 ASR 的段落为锚点，取它在副 ASR 中对应的文本，计算相似度；
3. ≥ consensus_accept（默认 0.92）→ agree，直接采用主 ASR 文本；
4. 介于 consensus_minor（默认 0.72）和阈值之间 → minor，标为“有差异”；
5. 更低 → conflict；副 ASR 有、主 ASR 没有的文字 → secondary_only；
6. 不一致的段落进入 conflicts.json 和界面底部“双 ASR 校验 · 待确认段落”。

**重要原则**：不一致时默认保留主 ASR 文本。界面给出两边候选文本，点选后保存；选“自定义”可以手改。
保存裁决后点“继续处理”，会从翻译、总结重新跑（已完成的 ASR 会跳过，不重复烧 GPU）。

- 一致不等于真理；两个模型可能犯同一个错；冲突审阅是必需的。
- 每段都保留在 consensus.json：主文本、副文本、相似度、kind、是否 reviewed。
- 单 ASR 模式（只启用一个引擎）也支持：所有段落标记为 unverified，不做校验。

### 4. 翻译与质量检查（app/translate.py）

- 从 consensus 后的 original.srt 分批（默认 ≤40 条、≤5000 字符）发给所选翻译 provider（DeepSeek 或本地小模型），要求按 id 一对一返回 JSON。缺 id 会补请求一次；JSON 格式错误会重试最多 3 次。
- 产出 translated.srt、bilingual.srt、translation.json。
- **译文层不做投票**。只做确定性的翻译 QA：空译文、数字不一致、长度比例异常 → translation_qa.json，界面显示。
- 不翻译时，原文字幕和共识结果仍然会保存。

### 5. 分块故事总结（app/summarize.py）

1. **分块记笔记**：把（优先）中文字幕按 ≤5000 字符切块，逐块让所选总结 provider 提取 events / characters / topics / quotes（只依据文本，不猜）；
2. **汇总**：把所有分块笔记合并发给模型，生成 JSON：title、logline、synopsis、characters[]、plot[]（带 cues 编号范围）、highlights[]、tags[]、content_warnings[]；
3. **程序校验时间引用**：模型只能写 cues: "12-20" 这样的字幕编号；后端根据 cue 编号反查时间并算 time_label；无效编号的条目会丢弃并记入 warnings。不会让模型凭空写 mm:ss；
4. 写出 story.json 与可读的 story.md；
5. 没有明确故事线时（闲聊 / 教程），prompt 会要求如实概括话题，不硬编剧情；title 可以为 null。

---

## 每个唯一音频组会生成的文件

目录：data/batches/<批次ID>/groups/<组ID>/

| 文件 | 说明 |
|---|---|
| prepared.wav | 预处理后的 16k 单声道输入；组完成后自动删除（重跑会重建） |
| prep.json | 声道分析 + 准备方案 + 代表文件信息 |
| asr_qwen3.json | Qwen3-ASR 原始结果（text + 对齐 items） |
| asr_whisper.json | Whisper 原始结果（segments + words） |
| consensus.json | 逐段共识明细（主/副文本、相似度、人工裁决） |
| conflicts.json | 只含待确认/已确认的冲突条目 |
| original.srt | 共识后的原语言字幕 |
| translated.srt | 简体中文译文字幕 |
| bilingual.srt | 原文 + 译文双语字幕 |
| translation.json、translation_qa.json | 译文数据、QA 提示 |
| story.json、story.md | 结构化故事档案与可读版本 |

批次级：data/batches/<ID>/batch.json（状态、进度、组元数据）、run.log、manifests/。
用户设置：data/settings.json（**含 DeepSeek API Key，已被 .gitignore 忽略，不要提交**）。

---

## 目录结构

~~~text
I:\翻译总结软件\
├─ app\
│  ├─ main.py           FastAPI 路由
│  ├─ pipeline.py       批次流水线：prepare → ASR ×2 → consensus → translate → summary
│  ├─ dedupe.py         三层内容去重（参考 autotool 算法重写）
│  ├─ audio_analysis.py 声道分析 + 16k wav 准备
│  ├─ consensus.py      字符级对齐、共识、冲突、人工裁决
│  ├─ translate.py      翻译 + 确定性 QA
│  ├─ summarize.py      分块笔记 → 结构化故事 → cue 校验
│  ├─ llm.py            DeepSeek JSON 客户端（urllib，无额外 SDK）
│  ├─ asr_runner.py     启动 ASR 子进程、事件读取
│  ├─ store.py / config.py / subtitles.py
│  └─ static\           index.html / style.css / app.js
├─ asr_worker.py        独立 ASR worker（Whisper / Qwen3-ASR 在 asr_python 里跑）
├─ run.py               启动本机网页
├─ exe_entry.py         exe 入口（PyInstaller）
├─ AudioStoryStudio.spec / build_exe.cmd / requirements-build.txt
├─ AudioStoryStudio.exe  打包输出（gitignore；本地双击用）
├─ build/ dist/         PyInstaller 中间产物（gitignore）
├─ scripts\download_models.py
├─ tests\               33 个 unittest
├─ data\                运行时（gitignore：设置、批次、上传、测试输入）
├─ models\              gitignore：Qwen3-ASR-1.7B、ForcedAligner-0.6B、large-v3.pt，约 9 GB
├─ asr_runtime\         gitignore：自带 ASR Python 3.10（python\）、torch/qwen_asr 等（_internal\），约 13 GB
├─ tools\ffmpeg\        gitignore：自带 ffmpeg.exe / ffprobe.exe
├─ .vendor\             gitignore：修复 qwen 导入的 Pillow 12.1.1
├─ .venv\               gitignore：主程序依赖
├─ start.bat / 启动软件.cmd
├─ requirements.txt / pyproject.toml / LICENSE / README.md
~~~

---

## 依赖与安装（换一台机器时）

主程序（纯网页层，很轻）：

~~~powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
~~~

ASR 运行环境需要 PyTorch（CUDA）、openai-whisper、qwen-asr。**这台机器上现已把原来的 pyVideoTrans 环境整套复制进本软件目录**（见“自包含 ASR 运行环境”一节）：

- ASR Python：\`asr_runtime\python\python.exe\`（相对路径；源码运行时位于软件根目录）
- asr_bootstrap_paths：\`.vendor\` → \`asr_runtime\_internal\` → \`asr_runtime\python\appcode\`（最后一个是 append 兜底）
- Whisper 模型：\`models\large-v3.pt\`
- Qwen 目录：\`models\Qwen3-ASR-1.7B\`；ForcedAligner：\`models\Qwen3-ForcedAligner-0.6B\`
- ffmpeg / ffprobe：\`tools\ffmpeg\ffmpeg.exe\`、\`tools\ffmpeg\ffprobe.exe\`

如果要在另一台机器上重建 ASR 环境（可选）：

~~~powershell
uv venv .asr-venv --python 3.12
uv pip install --python .asr-venv\Scripts\python.exe torch torchaudio --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .asr-venv\Scripts\python.exe openai-whisper qwen-asr
python scripts\download_models.py
~~~

然后在设置“高级”里把 ASR Python 指向 .asr-venv\Scripts\python.exe，模型目录填 models\...。
（全新环境的包版本兼容性未在本机逐项实测；最稳的是已内置并实跑验证的 asr_runtime。）

下载模型（ModelScope 镜像，在这条网络上比 HuggingFace 快很多）：

~~~powershell
.venv\Scripts\python.exe scripts\download_models.py
~~~

模型来自 Qwen 官方；本机已用 SHA-256 与 HuggingFace LFS 元数据核对两个模型的大文件一致。
Qwen3-ASR / Qwen3-ForcedAligner 是 Apache-2.0；Whisper 是 MIT。
DeepSeek API 需要你自己的 Key，在设置里填（不会回显，也不会出现在 /api/settings 的返回里）。

---

## 设置项

- source_language：源语言，默认 ja；可以 auto 让 Whisper 自动检测。
- asr_engines：默认 ["whisper","qwen3"]；primary_engine 默认 qwen3。自定义模型发现后会成为合法 engine id，例如 `whisper__large-v3-turbo-1a2b3c` / `qwen3__Qwen3-ASR-0.6B-123abc`。
- custom_models_dir：旧字段（兼容外部路径读取）；现在 UI 固定使用软件根目录的 `models` 文件夹（保存设置时会清空该字段），模型放进去后点“打开 models 文件夹”旁的“重新识别模型”。
- consensus_accept / consensus_minor：0.92 / 0.72（可在 data/settings.json 调）。
- whisper_model_path、whisper_device；qwen_asr_dir、qwen_aligner_dir；qwen_batch_size（旧字段，UI 已移除；qwen_batch_size 固定按默认 4 生效，仍兼容读取，一般不用改）。
- asr_device：auto（默认）/ cuda / cpu，统一控制 Qwen3、openai-whisper、faster-whisper 的本地运行设备。
- faster_whisper_compute_type：auto（默认）/ float16 / bfloat16 / int8_float16 / int8_bfloat16 / int8，faster-whisper CT2 模型的精度档。
- chickenrice_model_id：海南鸡饭 v2 本地直译模型（留空=第一个已发现）；只用于“字幕校对”对照候选，不再作为翻译方式
- chickenrice_compare（默认 true）：翻译层“字幕校对”对比开关；translation_compare_threshold（默认 0.5）为后端 `different`/`low_similarity` 统计阈值；界面红/黄/绿三档配色固定为 <20% / 20~50% / ≥50%，并支持「只看低相似度差异（红/黄）」过滤。
- asr_tier_* / asr_model_tier_labels / asr_model_vram_overrides 是旧版档位字段：UI 已移除（不再使用/显示），保留仅为兼容旧 settings.json。
- ASR 设备：选 cuda 但 CUDA 不可用、或显存 OOM 时会明确报错（提示关闭占显存程序/换更小的模型/查看设置页动态显存提示）；选 auto 时自动用 CUDA，没有才用 CPU。Qwen3 批大小固定默认 4，不再提供界面调整。
- deepseek_model（默认 deepseek-v4-flash）、deepseek_base_url、deepseek_api_key。
- translate_batch_cues / translate_batch_chars、summary_chunk_chars。
- 流程默认值：asr_count（1/2）、asr_compare、translation_provider（deepseek / custom / local / none；旧值 chickenrice 自动回退 deepseek）、do_summary、summary_provider（deepseek / custom / local）。
- 总结独立 API 配置：summary_deepseek_base_url/model/api_key/temperature；summary_custom_llm_base_url/model/api_key/temperature；summary_local_llm_base_url/model/api_key/temperature。所有总结 Key 在 `public_settings` 里都会被掩码成 `*_api_key_set` / `*_api_key_hint`，不会下发到前端。
- 本地模型：local_llm_base_url、local_llm_model、local_llm_api_key、local_llm_temperature。
- 第三方中转 API：custom_llm_base_url、custom_llm_model、custom_llm_api_key、custom_llm_temperature（独立于 DeepSeek 配置；翻译和总结均可选 custom）。

可以在右上角“设置”弹窗改，或者直接改 data/settings.json 后刷新 / 重启。

---

## 本地 HTTP 接口（调试用）

- GET /api/settings、PUT /api/settings
- POST /api/open-models-dir —— 打开（必要时创建）软件 `models` 文件夹（Windows 资源管理器）
- POST /api/batches/scan {path, paths?, auto_process?} —— 读本机文件夹/单个音频/拖入的文件列表；**auto_process 默认 false**（只扫描，等用户点“开始处理”）
- POST /api/batches/create-upload {name} → POST /api/batches/{id}/upload?rel=... → POST /api/batches/{id}/scan-uploaded {auto_process}
- GET /api/batches、GET /api/batches/{id}
- GET /api/batches/{id}/groups/{gid} —— 组详情（consensus/story/conflicts/QA 等）
- POST /api/batches/{id}/options {asr_count?, asr_compare?, translation_provider?, do_summary?, summary_provider?} —— 修改本批次流程选项并清空受影响的阶段
- GET /api/batches/{id}/groups/{gid}/files/{name} —— 下载输出
- GET /api/batches/{id}/groups/{gid}/audio —— 冲突审阅用的原音频，支持 HTTP Range（206）
- POST /api/batches/{id}/process —— 继续 / 重试
- POST /api/batches/{id}/groups/{gid}/resolve {unit_id, choice, text?} —— 人工裁决；choice: primary / secondary / custom / drop
- GET /api/batches/{id}/log、DELETE /api/batches/{id}

服务只绑定 127.0.0.1，没有登录鉴权。**不要把端口直接暴露到公网。**

---

## 测试

~~~powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

86 个单元测试：SRT 往返、共识（一致/冲突/裁决）、摘要 cue 校验、md 渲染、选项归一化与 provider 配置检查、冲突候选翻译（mock）、本地 OpenAI 兼容 provider 的 response_format 回退、声道分析 different/same 分支（回归：修复 stereo advice 的 tuple unpack）、Qwen worker 的 qwen_device/qwen_batch_size 配置、Qwen3/Whisper Word 文档导出、冲突审阅自动通过策略与截断 JSON 回收、冲突试听窗口覆盖 Whisper 时段回归、一键应用引擎冲突、字幕写回音频目录（中文在音频旁、原文/双语集中到「字幕存档」、不导出 ASR1/ASR2）、自定义 ASR 模型发现（Whisper .pt / Qwen3-ASR 目录、排除 ForcedAligner）、custom engine 的 consensus backend 分发、worker_config 自定义模型路径和 VRAM 估算、自定义档位阈值/覆盖/按不同 GPU 容量自动告警、相对路径设置的可移植性（存相对路径、载入解析回软件目录）、GBK 控制台输出日文路径不抛异常、CT2/faster-whisper 模型自动发现与 worker 配置、ChickenRice 直译片段按时间比例对齐 cue、custom/chickenrice provider 检查与 asr_device 自动档、ForcedAligner 从模型文件夹自动配套识别、翻译层对比（低相似度标记/空文本处理）、总结独立 API 配置的迁移/掩码/provider 检查、总结与翻译使用各自不同 model 和 Bearer Key 的路由隔离验证、openai-whisper .pt / CT2 显存估算按实测峰值校准的回归断言、打开/自动创建 models 文件夹并启动资源管理器（mock os.startfile）的回归测试、直译型 CT2 模型（不输出原文）与普通 ASR/转录型 CT2 的区分（is_translate_only）、移除海南鸡饭 v2 翻译方式后旧 translation_provider=chickenrice / summary_provider=inherit 的迁移回退、启动时 stale processing/queued/scanning/queued_scan/uploading 批次恢复为 partial（保留已完成阶段、跳过仍在运行的批次）、request_cancel 仅在批次运行时生效且置位取消事件、翻译缓存键/存取/清除与 translate_cues 只翻未缓存句（续翻零调用）、音频分块在静音处切点/覆盖完整/检查点存取与作废、去重 link 的 member 为组内局部索引（修复跨组全局索引越界 IndexError）与 _dup_links 越界容错、显存实测校准存取/估算优先实测/CT2 精度折算/auto 取任意实测精度、对已 ended 批次点“继续处理”时清除 manual_ended 以恢复正常完成状态、run.log 超限轮转、翻译缓存上限淘汰、维护清理（只删可再生临时文件、保留结果、跳过运行中批次、清孤儿上传）、完成组清理 prepared.wav 与分块检查点、store.snapshot 深拷贝与 get 引用共享的隔离、discover_models 缓存(mtime 自动失效/invalidate/返回副本)、_finalize_batch_counts 不再夹带导出清理、字幕存档按音频名分文件夹(不同子目录同名不覆盖、不落到盘根)、翻译层字幕校对的裁决逻辑（采用左/右/自定义/丢弃、reviewed/无未确认统计、translate.json→translated.srt/bilingual/QA 写回、结束任务时未确认条目自动沿用左侧主 ASR 译文）。 字幕导出加了硬性归属校验：每个 zh.srt 的目标路径必须属于本组的 members/representative，不属于的跳过并记 errors（防止 files 批次的 batch.file_paths 再越权写入其它组音频）；写入后还会回读校验字节与 translated.srt 一致。

已在本机做过端到端验证（data/test_input）：

- 4 个文件（clip45.wav / clip45.mp3 / clip45.m4a / short20.wav）→ 去重成 2 个唯一组，前三个相关度 0.998～0.999；
- 双 ASR 跑 45s + 20s 两段 → 原字 SRT → 翻译 → 故事 JSON/MD；
- 人工裁决 1 条冲突 → 重新翻译、总结 → 批次 done（2/2 成功）；
- 新流程回归：批次扫描后改成 1 次 ASR、关闭对比、关闭总结 → 只跑 Qwen3、无冲突、无 story；再打开总结只重跑总结；再改回 2 次 ASR + 对比 → 补跑 Whisper、生成 7 段冲突，并且每段候选都写入了 primary_text_zh / secondary_text_zh；
- 上传文件夹接口和本机路径扫描接口都有实际请求验证。
- 冲突音频端点用 Range: bytes=1000-1999 验证返回 206 Partial Content；界面截图确认播放器与试听按钮出现。
- 打包后的 AudioStoryStudio.exe 已在 8791 端口启动验证：health 0.3.0、能读到原 data 批次、静态页 200、音频 Range 206；默认端口有本软件时会打开已有页面。
- 验证时把 pyVideoTrans 的 DeepSeek Key 填进了本地 data/settings.json（不在源码里）。
- 本机未安装/启动 Ollama 或 LM Studio，本地模型路径只用 mock HTTP 服务验证了请求与回退逻辑，没有实测真实本地翻译质量。

---

## 已知限制 / 下一步建议

1. **还没有**：VAD 过滤、人声/伴奏分离、说话人分离、左右声道各自 ASR 后合并。
2. 共识只是字符相似度阈值 + 人工审阅；没有第三模型投票。改 primary / 语言 / 阈值后，对已有 consensus 的旧组不会自动重算（新批次生效）；需要新批次或删掉该组再跑。
3. 一次只跑一个 worker；进度是轮询，不支持中途取消。
4. 翻译 / 总结所需的字幕文本会发给所选 provider（DeepSeek 或本地 OpenAI 兼容服务）；ASR 全本地。不要提交 data/ 到 GitHub（有 Key、原文/译文、上传音频）。
5. 音频内容版权、R18/R15 等分级与传播限制，需要你自己确认；软件只是处理工具。
6. 当前总结默认用中文（translated.srt）。如果译文不对，可以手动改 translated.srt 后重跑；若要重新生成总结，删掉 story.json 点“继续处理”。

---

## 许可证与致谢

本项目自己写的代码以 **MIT** 发布，见 LICENSE。

第三方：

- Qwen3-ASR / Qwen3-ForcedAligner（HuggingFace Qwen/Qwen3-ASR-1.7B 等）：Apache-2.0；
- openai/whisper：MIT；
- FastAPI / Uvicorn / NumPy：BSD-style / MIT-family；
- 内容去重算法参考并按你自己的 autotool（batchtool/batch.py）的“时长窗口 + 三段包络/PCM 互相关”方案改写为独立实现；
- FFmpeg 使用系统 / 用户自行提供的可执行文件；若要随仓库分发 exe，请留意其构建的 GPL/LGPL 条款；
- DeepSeek API 输出遵循其服务条款；本项目不内置 Key。

功能相似不等于抄袭；本项目对 pyvideoTrans 仅通过读取其运行时环境（可选）兼容，**没有复制 pyvideoTrans 的源码**。