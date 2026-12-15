# 音频故事档案 · Audio Story Studio

把一整个音频文件夹拖进来，软件会自动完成：

**内容去重 → 原语言字幕 → 双 ASR 共识校验 → 中文翻译 → 故事总结档案**

本地运行（FastAPI + 本机网页）。只有“翻译”和“故事总结”会把字幕文本发给 DeepSeek。
当前版本：0.1.0（MVP）。

---

## 这台机器上怎么用

1. 双击项目根目录的 **启动软件.cmd**（或 start.bat）。
2. 会自动打开 http://127.0.0.1:8787 （端口被占用时自动换一个）。
3. 三种入口任选：
   - 把整个文件夹拖到绿色区域（浏览器会上传到本机 data/uploads）；
   - 点“选择文件夹”；
   - 在“本机文件夹路径”里填路径（例如 I:\某个音声作品），点“扫描并开始”：直接读原文件，不复制。
4. 设置里已经填好你现有的 DeepSeek Key 和 ASR 环境（来自 pyvideotrans 的安装）。
   可以在右上角“设置”里修改。

注意：不要同时用 pyvideotrans GUI / autotool 跑同一批文件——Whisper + Qwen3-ASR 会占满 CUDA 显存。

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

- 从 consensus 后的 original.srt 分批（默认 ≤40 条、≤5000 字符）发给 DeepSeek，要求按 id 一对一返回 JSON。缺 id 会补请求一次；JSON 格式错误会重试最多 3 次。
- 产出 translated.srt、bilingual.srt、translation.json。
- **译文层不做投票**。只做确定性的翻译 QA：空译文、数字不一致、长度比例异常 → translation_qa.json，界面显示。
- 不翻译时，原文字幕和共识结果仍然会保存。

### 5. 分块故事总结（app/summarize.py）

1. **分块记笔记**：把（优先）中文字幕按 ≤5000 字符切块，逐块让 DeepSeek 提取 events / characters / topics / quotes（只依据文本，不猜）；
2. **汇总**：把所有分块笔记合并发给模型，生成 JSON：title、logline、synopsis、characters[]、plot[]（带 cues 编号范围）、highlights[]、tags[]、content_warnings[]；
3. **程序校验时间引用**：模型只能写 cues: "12-20" 这样的字幕编号；后端根据 cue 编号反查时间并算 time_label；无效编号的条目会丢弃并记入 warnings。不会让模型凭空写 mm:ss；
4. 写出 story.json 与可读的 story.md；
5. 没有明确故事线时（闲聊 / 教程），prompt 会要求如实概括话题，不硬编剧情；title 可以为 null。

---

## 每个唯一音频组会生成的文件

目录：data/batches/<批次ID>/groups/<组ID>/

| 文件 | 说明 |
|---|---|
| prepared.wav | 预处理后的 16k 单声道输入（可删，重跑会重建） |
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
├─ scripts\download_models.py
├─ tests\               8 个 unittest
├─ data\                运行时（gitignore：设置、批次、上传、测试输入）
├─ models\              gitignore：Qwen3-ASR-1.7B、ForcedAligner-0.6B，约 6.2 GB
├─ .vendor\             gitignore：修复 qwen 导入的 Pillow 12.1.1，只复用旧环境时需要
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

ASR 运行环境需要 PyTorch（CUDA）、openai-whisper、qwen-asr。两种做法：

**A. 复用已装好的 pyVideoTrans 环境（这台机器就是这样，已配置好）**

设置里填：

- ASR Python：D:\pyvideotrans\env310\python.exe
- asr_bootstrap_paths（每行一个。倒数第二前是插到 sys.path 头部，最后一行是 append 兜底）：
  1. I:\翻译总结软件\.vendor （只为了让 Qwen 的 transformers 用到 Pillow 12；否则会被旧 Pillow 8.4 卡住导入）
  2. D:\pyvideotrans\win-pyvideotrans-v4.11\_internal
  3. D:\pyvideotrans\env310\appcode （**必须放最后**：里面有不同 Python 版本编译的 stdlib .pyc，放前面会出现 bad magic number in struct）
- Whisper 模型：D:\pyvideotrans\win-pyvideotrans-v4.11\models\large-v3.pt
- Qwen 目录：I:\翻译总结软件\models\Qwen3-ASR-1.7B

**B. 全新独立环境**

~~~powershell
uv venv .asr-venv --python 3.12
uv pip install --python .asr-venv\Scripts\python.exe torch torchaudio --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .asr-venv\Scripts\python.exe openai-whisper qwen-asr
python scripts\download_models.py
~~~

然后在设置“高级”里把 ASR Python 指向 .asr-venv\Scripts\python.exe，模型目录填 models\...。
（全新环境的包版本兼容性未在本机逐项实测；最稳的是上面 A，已经验证。）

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
- asr_engines：默认 ["whisper","qwen3"]；primary_engine 默认 qwen3。
- consensus_accept / consensus_minor：0.92 / 0.72（可在 data/settings.json 调）。
- whisper_model_path、whisper_device：默认 cuda。
- qwen_asr_dir、qwen_aligner_dir。
- deepseek_model（默认 deepseek-v4-flash）、deepseek_base_url、deepseek_api_key。
- translate_batch_cues / translate_batch_chars、summary_chunk_chars。

可以在右上角“设置”弹窗改，或者直接改 data/settings.json 后刷新 / 重启。

---

## 本地 HTTP 接口（调试用）

- GET /api/settings、PUT /api/settings
- POST /api/batches/scan {path, auto_process} —— 读本机文件夹
- POST /api/batches/create-upload {name} → POST /api/batches/{id}/upload?rel=... → POST /api/batches/{id}/scan-uploaded {auto_process}
- GET /api/batches、GET /api/batches/{id}
- GET /api/batches/{id}/groups/{gid} —— 组详情（consensus/story/conflicts/QA 等）
- GET /api/batches/{id}/groups/{gid}/files/{name} —— 下载输出
- POST /api/batches/{id}/process —— 继续 / 重试
- POST /api/batches/{id}/groups/{gid}/resolve {unit_id, choice, text?} —— 人工裁决；choice: primary / secondary / custom / drop
- GET /api/batches/{id}/log、DELETE /api/batches/{id}

服务只绑定 127.0.0.1，没有登录鉴权。**不要把端口直接暴露到公网。**

---

## 测试

~~~powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

8 个单元测试：SRT 往返、共识（一致/冲突/裁决）、摘要 cue 校验、md 渲染。

已在本机做过端到端验证（data/test_input）：

- 4 个文件（clip45.wav / clip45.mp3 / clip45.m4a / short20.wav）→ 去重成 2 个唯一组，前三个相关度 0.998～0.999；
- 双 ASR 跑 45s + 20s 两段 → 原字 SRT → 翻译 → 故事 JSON/MD；
- 人工裁决 1 条冲突 → 重新翻译、总结 → 批次 done（2/2 成功）；
- 上传文件夹接口和本机路径扫描接口都有实际请求验证。
- 验证时把 pyVideoTrans 的 DeepSeek Key 填进了本地 data/settings.json（不在源码里）。

---

## 已知限制 / 下一步建议

1. **还没有**：VAD 过滤、人声/伴奏分离、说话人分离、左右声道各自 ASR 后合并。
2. 共识只是字符相似度阈值 + 人工审阅；没有第三模型投票。改 primary / 语言 / 阈值后，对已有 consensus 的旧组不会自动重算（新批次生效）；需要新批次或删掉该组再跑。
3. 一次只跑一个 worker；进度是轮询，不支持中途取消。
4. 仅向 DeepSeek 发送翻译 / 总结所需的字幕文本；ASR 全本地。不要提交 data/ 到 GitHub（有 Key、原文/译文、上传音频）。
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
