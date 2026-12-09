# Vidu S3 修改声明

This product is based on Vidu S3.

基线来自 [shengshu-ai 官方仓库](https://github.com/shengshu-ai/Vidu-S3/tree/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85)，对应提交 8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85。本地项目由第三方适配。未重新训练或重新发布模型权重。

- 将 Engine 和 Director 置于包内命名空间。新增单设备显存管理、按层卸载、PyTorch SDPA 回退、量化分片加载、单设备 Pro 并行投影聚合、流式媒体输出与反馈。上游模型的推理入口和分布式模块在本包中作了相应修改。
- 增加 Python 调用接口、硬件与素材检查、下载和校验、任务控制、原生 ComfyUI 扩展、便携应用、界面翻译、工作流和本机会话面板。Director 的视频客户端改用进程内队列。Studio 的资源路径跟随宿主。外发导演、审核及推流需要明确配置。
- 成片和实时画面保留 AI-generated 标识。离线视频编辑的保留原声选项为本地扩展。
- 使用上游发布的官方示例素材及预置提示。原项目代码、模型、商标和第三方权利归各自权利人。随包保留 LICENSE、NOTICE 和 THIRD_PARTY_NOTICES.md。使用本项目及相关模型必须遵守所附协议及第三方许可，包括适用地区、用途、标识、再分发、下游条款及商业授权条件。
- 桌面图标使用 Lucide，授权见界面目录中的 LUCIDE-LICENSE。Electron、Chromium、Python 及已安装库的声明保留在其分发目录。FFmpeg 由 imageio-ffmpeg 提供，相关代码和构建资料见 [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) 和 [FFmpeg](https://ffmpeg.org/)。对外分发前应另核对随附运行时及编码器的许可和源代码提供义务。

## 0.3.0

- 为单卡添加按推理阶段加载、视频分支优先常驻、显存预算和离线重试。增加按会话复用参考图、按提示段复用条件和有上限的进程内文本缓存。
- 仅对锁定的 T5Gemma 索引按名称直接映射编码器张量。保留完整模型和原始导出的加载方式。
- 复用 Pro 列并行的激活量化。新增可选 Mini INT6、INT4 中间层混合精度及对应 Triton 解包算子。低比特压缩由本项目执行，非上游发布的低比特检查点。
- 针对 SM 12.0 上部分 INT8 投影，按行分组调度并转置缩放因子，保持原分组累加顺序。兼容模式沿用通用算子。

## 0.3.1

- 新增可选的 cuDNN BF16 和 SageAttention Triton INT8 注意力。增加精修层 RMS 与旋转位置编码融合，仅在对应尺寸和显卡启用。
- 单卡可复用声音特征。在显式加速模式下，还可复用首图和时间步参数、并行读取模型分片，并在内存充足时提前准备精修器。
- 离线视频按顺序后台编码，保留原有帧数、音频、画幅和水印检查。
