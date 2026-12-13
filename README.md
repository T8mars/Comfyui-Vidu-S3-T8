# Vidu S3 · ComfyUI 原生节点与 Windows 整合包

**简体中文** · [English](README_EN.md)　｜　[下载 v0.3.2](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/tag/v0.3.2) · [模型](https://huggingface.co/t8star/Vidu-S3-Comfy) · [示例工作流](example_workflows) · [上游项目](https://github.com/shengshu-ai/Vidu-S3)

用一张人像和一段语音生成数字人，或用文字和参考图编辑视频。**10 个原生节点、8 套内置工作流**，支持 Mini、Pro、动作时间轴和实时互动。ComfyUI 与 Windows 桌面版可独立运行，也可以共用模型目录。

### v0.3.2 · 天文台转头示例

[观看 4.5 秒实测样片](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.3.2/Observatory-Turn-05.mp4) · [下载工作流、首帧、音频和样片](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.3.2/Observatory-Turn-05.zip) · [查看 JSON](https://github.com/T8mars/Comfyui-Vidu-S3-T8/blob/v0.3.2/docs/workflows/05_observatory.json)

把示例包 `input` 下的两个文件复制到 `ComfyUI/input/`，拖入 `05_observatory.json`。人物先转头看向画面左侧的纸鹤，第 2 秒开始转回正面，最后微笑。实测使用 Avatar Mini、384 档、`sage_triton` 和固定种子 `3141`。这套教学示例与内置的 05 参考图时间轴工作流分别提供。

- **ComfyUI** 支持 RTX 4090（SM 8.9）的 Sage Triton 路径。已通过 SM 8.9 交叉编译，实机验证使用 RTX 5090 Laptop。读取宿主精度设置失败时跳过首帧缓存，任务可以继续。
- **Windows 桌面版** 修复返回启动页后持续等待的问题。静态首帧可单独试听音频，成片生成后显示播放器。点击「填入一句话示例」可快速试用自然口播，撤销可恢复分段提示词。
- **升级** 可沿用原模型。已安装桌面版的用户可在设置中检查更新。

[![相同种子的列车镜头逐帧对照，点击播放完整教学](https://raw.githubusercontent.com/T8mars/Comfyui-Vidu-S3-T8/main/docs/media/speed-comparison.jpg)](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.3.1/Next-Frame-Class-031.mp4)

**《下一帧》加速教学 · 中文配音及字幕**　[完整教学 · 2:06](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.3.1/Next-Frame-Class-031.mp4) · [新版片头 · 1:00](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.3.1/Next-Frame-031.mp4) · [设置与实测 · 1:06](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.3.1/Speed-Lesson-031.mp4) · [同种子分屏 · 14 秒](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.3.1/Same-Seed-AB.mp4) · [原片、输入、六套工作流与字幕](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.3.1/Speed-Class-Materials.zip)

四段原片均由 Avatar Mini 在本地生成，输出为 1376 × 768、24 fps。片头另加三维纸鹤、转场、配乐和字幕。点击场景名可下载带原声的独立 MP4。

| 样片 | 观察重点 | 生成时长 | 种子 |
| --- | --- | ---: | ---: |
| [雨夜列车](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.2.1/train.mp4) | 问句中的眉眼和口型 | 4.5 秒 | 213 |
| [黑沙海岸](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.2.1/sea.mp4) | 发丝与海浪的运动 | 4 秒 | 814 |
| [星空剧场](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.2.1/sky.mp4) | 眨眼与冷暖侧光 | 4.5 秒 | 3141 |
| [放映室](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.2.1/end.mp4) | 停顿和收尾微笑 | 4.5 秒 | 1072 |

[初版四套工作流与输入](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.2.1/ComfyUI-Class.zip)

## 选择运行方式

| 入口 | 安装与启动 |
| --- | --- |
| [ComfyUI 原生节点](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.3.2/ComfyUI-ViduS3-T8-v0.3.2.zip) | 在 Manager 搜索 [Vidu S3 · T8star-Aix](https://registry.comfy.org/nodes/comfyui-vidu-s3-t8)，核对发布者 `t8star`。也可解压到 `ComfyUI/custom_nodes/`，安装依赖后重启。 |
| [Windows 独立整合包](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.3.2/Vidu-S3-Portable-Setup.zip) | 解压后双击 `Install-Vidu-S3.cmd`，安装完成后运行 `ViduS3.exe`。首次安装需联网下载运行时，后续可在设置中自动下载兼容更新。[桌面说明](https://github.com/T8mars/Comfyui-Vidu-S3-T8/blob/main/desktop/README.md) |

两种安装包均不含模型。需要支持 BF16 的 NVIDIA 显卡、CUDA 版 PyTorch、匹配的 Triton 和 FFmpeg。建议首次试跑用 **Mini、384 档、3 秒**。显存紧张时用 `stream` 逐层卸载，并将文本编码器设为 `cpu`。

<details>
<summary>使用 Git 手动安装节点</summary>

在支持 V3 节点的 ComfyUI 根目录执行，使用宿主 Python 并保留已有的 CUDA 版 PyTorch。

```bash
git clone https://github.com/T8mars/Comfyui-Vidu-S3-T8.git custom_nodes/Comfyui-Vidu-S3-T8
python -m pip install -r custom_nodes/Comfyui-Vidu-S3-T8/requirements.txt
```

</details>

## 单卡加速与实测

在 ComfyUI「加载模型 → attention」或桌面版「高级设置 → 注意力」中选择 `sage_triton`。RTX 4090（SM 8.9）和 SM 12.0 支持该路径。建议搭配 Mini、`auto` 显存策略和 `quantized` 精度。SM 12.0 还可选择 `cudnn`，精修融合优化仅针对 SM 12.0。

Sage Triton 用于符合条件的 BF16 注意力（头维度 128），其余调用回退到 PyTorch SDPA。生成报告中 `ranks[0].attention_calls.sage_triton` 大于 0 表示实际使用了 Sage。节点按后端读取精度，读取失败时跳过首帧缓存，保留宿主设置。复现旧版画面时沿用原注意力设置。

**已有 v0.3.0 权重可以直接复用。** v0.3.1 更新了加载逻辑和注意力算子。首次安装数字人 Mini，按精简文本编码器清单下载约需 61.06 GiB。[四款模型的文件清单](https://huggingface.co/t8star/Vidu-S3-Comfy/tree/main/manifests/v0.3.1)

| 生成到 MP4 可用 | v0.3.0 默认 | v0.3.1 默认 | cuDNN BF16 | Sage Triton INT8 |
| --- | ---: | ---: | ---: | ---: |
| 首条 | 154.87 秒 | 143.07 秒 | 115.78 秒 | 103.76 秒 |
| 同进程同素材，换种子 | 118.01 秒 | 104.44 秒 | 62.84 秒 | 55.71 秒 |

RTX 5090 Laptop 24 GB，Avatar Mini，512 档，4.5 秒输入，保留原采样与精修。每格为一次完整生成，已有文件和编译缓存。Sage Triton 首条提速 1.49 倍，续跑 2.12 倍。图片、声音、提示和种子全部更换后耗时 83.96 秒。默认模式的两个成片分别复现旧版 MP4 哈希，加速模式会改变部分表情细节。[桌面加速设置截图](https://raw.githubusercontent.com/T8mars/Comfyui-Vidu-S3-T8/main/docs/media/speed-settings.jpg)

## 0.3.0 加速与量化

桌面版打开「高级设置」，ComfyUI 打开「加载模型」节点。已有工作流沿用原精度。在 SM 12.0 显卡上，7 种常见尺寸的 INT8 投影会自动启用针对 BF16 输出优化的算子。其他尺寸和显卡沿用通用算子。

| 使用场景 | 建议设置 | 作用 |
| --- | --- | --- |
| 常规生成 | `auto` + `quantized` | Mini 用 INT8，Pro 用校准 W4A8。单卡 Mini 优先让视频层常驻。离线单卡遇到 CUDA 显存不足时自动用逐层加载重试一次。 |
| 显存紧张 | `stream` + `cpu` 文本编码 | 逐层调入需要的权重。先从 384 档开始。 |
| 实验性压缩 | 单卡 Mini 选 `int6` 或 `int4` | 每次加载时在内存中压缩中间层 MLP，保留注意力、首尾层和精修器精度。会增加准备时间，人物细节可能变化。 |
| 同种子对照 | `compat` + `quantized` | 使用原分层策略，关闭新增的 INT8 优化算子、Mini 条件缓存和 Pro 列投影复用。 |

内置下载器只取锁定版本的 4 个文本编码分片，节省约 20.66 GiB。旧的 9 分片目录可继续使用。四款量化模型去重共约 244.64 GiB，单独使用 Avatar Mini 约 61.06 GiB。实验压缩复用 Mini INT8 下载，原始文件保持不变。

输出 JSON 记录实际注意力调用、常驻层数、各阶段耗时和峰值显存。混合精度的 `saved_weight_bytes` 只统计压缩的权重。自动策略可利用省下的空间让更多层常驻，显存峰值未必同比降低。

## 在 ComfyUI 复现第一镜

![ComfyUI 画布加载雨夜列车的首帧、驱动音频、数字人节点及原片预览](https://raw.githubusercontent.com/T8mars/Comfyui-Vidu-S3-T8/main/docs/media/comfyui.jpg)

1. 按[模型下载说明](https://huggingface.co/t8star/Vidu-S3-Comfy)准备 `avatar-mini` 和共享组件，保留目录结构。默认根目录是 `ComfyUI/models/Vidu-S3/`。已有权重可在 `extra_model_paths.yaml` 注册为 `vidu_s3`。
2. 打开[工作流 06](example_workflows/06_editing_inspect.json)，切换到 `avatar-mini`，运行 `check`。用 `download` 补齐文件或用 `verify-and-repair` 校验修复。从上游下载文本编码器需要 [T5Gemma 访问权限](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it) 和 `hf auth login`。
3. 解压[教学工作流](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.2.1/ComfyUI-Class.zip)，把 `input` 中的 **8 个文件**直接复制到 `ComfyUI/input/`。将 `workflows/01_train.json` 拖入画布，确认模型目录和音频后运行。成片与 JSON 报告保存在 `ComfyUI/output/ViduS3/NextFrame/`。

| 内置工作流 | 用途 |
| --- | --- |
| [01 数字人](example_workflows/01_avatar_inputs.json) · [02 视频编辑](example_workflows/02_editing_inputs.json) | 使用自己的首帧与音频，或编辑视频并选择是否保留原声。 |
| [03 数字人示例](example_workflows/03_avatar_example.json) · [04 双参考图](example_workflows/04_editing_two_references.json) | 使用内置素材试跑，无需下载教学包。 |
| [05 时间轴](example_workflows/05_avatar_timeline.json) · [06 检查模型](example_workflows/06_editing_inspect.json) | 分段控制动作、切换参考图，或检查模型。 |
| [07 实时数字人](example_workflows/07_avatar_live.json) · [08 实时编辑](example_workflows/08_editing_live.json) | 运行后打开实时面板，选择本地文件或采集设备。 |

## Windows 桌面版

![桌面版创作空间，已载入雨夜列车图片和音频并完成预检](https://raw.githubusercontent.com/T8mars/Comfyui-Vidu-S3-T8/main/docs/media/desktop-zh.jpg)

在「模型管理」选择模型目录，回到「创作空间 → 数字人」，载入首帧与音频，填写动作提示词，点击「预检」后生成。可在「任务与历史」回看结果、收藏或复用参数。

<details>
<summary>课堂放映室与配套素材</summary>

![离线课堂放映室，支持循环播放和首帧对照](https://raw.githubusercontent.com/T8mars/Comfyui-Vidu-S3-T8/main/docs/media/classroom.jpg)

在「设置 → By T8star → 教学样片」打开发布页。解压[完整教学包](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.2.1/Next-Frame-T8star.zip)，用浏览器打开 `classroom.html`。按数字键 1–6 切换片头、四段样片与对照短片。包内还提供无对白字幕版、分轨音频、提示词、种子和工作流。

</details>

实时采集通常需要 localhost 或 HTTPS。24 fps 是播放帧率，推理速度取决于硬件。联网导演默认关闭，启用前需配置 `DASHSCOPE_API_KEY` 并确认外发素材范围。

## 授权

This product is based on Vidu S3.

使用与再分发须遵守 [LICENSE](LICENSE)、[NOTICE](NOTICE) 和[第三方许可](THIRD_PARTY_NOTICES.md)。欧盟、英国、美国及韩国需另获书面授权。请核对商业授权条件，使用有权处理的素材并保留 AI 生成标识。[修改说明](MODIFICATIONS.md)

## T8star

[B站](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix/) · [Hugging Face](https://huggingface.co/t8star) · [免费画廊](https://www.openzhenzhen.com)<br>
[在线 AI 应用](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121) · [ComfyUI 整合包](https://pan.quark.cn/s/264edb7e36bd) · [API](https://api.seedance.nz/sign-up?aff=5f4w)
