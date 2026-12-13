# Vidu S3 · Native ComfyUI nodes and Windows app

[简体中文](README.md) · **English**　|　[Download v0.3.2](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/tag/v0.3.2) · [Models](https://huggingface.co/t8star/Vidu-S3-Comfy) · [Workflows](example_workflows) · [Upstream project](https://github.com/shengshu-ai/Vidu-S3)

Animate a portrait with speech or edit video with text and reference images. **10 native nodes and 8 bundled workflows** cover Mini, Pro, timed prompts and live sessions. ComfyUI and the Windows app run independently and can share one model directory.

### v0.3.2 · Observatory head turn

[Watch the 4.5-second result](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.3.2/Observatory-Turn-05.mp4) · [Get the workflow, portrait, audio and video](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.3.2/Observatory-Turn-05.zip) · [View JSON](https://github.com/T8mars/Comfyui-Vidu-S3-T8/blob/v0.3.2/docs/workflows/05_observatory.json)

Copy both files from the kit’s `input` folder to `ComfyUI/input/` and load `05_observatory.json`. The presenter turns toward the paper crane on the left. At two seconds she turns back toward the camera and smiles. The sample uses Avatar Mini, the 384 preset, `sage_triton` and seed `3141`. This lesson is separate from the bundled reference timeline example 05.

- **ComfyUI** adds a Sage Triton path for the RTX 4090 (SM 8.9). The kernels were cross-compiled for SM 8.9 and tested on an RTX 5090 Laptop. If the host precision settings are unavailable, generation continues without first-frame caching.
- **Windows desktop** restores the workspace after navigating back to the startup screen. Listen to the input audio while viewing the still frame, then play the video once rendering finishes. Choose **Use a short prompt** for a one-sentence example. Undo restores the previous script.
- **Upgrading** uses the existing weights. Desktop users can check for updates in Settings.

[![Frame-matched comparison of v0.3.0 and Sage Triton. Play the lesson.](https://raw.githubusercontent.com/T8mars/Comfyui-Vidu-S3-T8/main/docs/media/speed-comparison.jpg)](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.3.1/Next-Frame-Class-031.mp4)

**The Next Frame · Mandarin, with Chinese captions**　[Full class · 2:06](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.3.1/Next-Frame-Class-031.mp4) · [Opening · 1:00](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.3.1/Next-Frame-031.mp4) · [Settings and benchmark · 1:06](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.3.1/Speed-Lesson-031.mp4) · [Frame-matched A/B · 14 s](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.3.1/Same-Seed-AB.mp4) · [Footage, inputs, six workflows and captions](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.3.1/Speed-Class-Materials.zip)

The four original clips were generated locally with Avatar Mini at 1376 × 768 and 24 fps. The edited film adds a 3D paper crane, transitions, music and Chinese subtitles. Select a scene to download its original MP4 with Mandarin audio.

| Clip | What to watch | Duration | Seed |
| --- | --- | ---: | ---: |
| [Night train](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.2.1/train.mp4) | Eyebrows and lip shapes during a question | 4.5 s | 213 |
| [Black sand beach](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.2.1/sea.mp4) | Hair and waves in motion | 4 s | 814 |
| [Observatory](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.2.1/sky.mp4) | Blinks under warm and cool light | 4.5 s | 3141 |
| [Projection booth](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.2.1/end.mp4) | A pause and a closing smile | 4.5 s | 1072 |

[Original four workflows and inputs](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.2.1/ComfyUI-Class.zip)

## Choose an installation

| Download | Setup |
| --- | --- |
| [Native ComfyUI nodes](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.3.2/ComfyUI-ViduS3-T8-v0.3.2.zip) | Search Manager for [Vidu S3 · T8star-Aix](https://registry.comfy.org/nodes/comfyui-vidu-s3-t8) by `t8star`. For manual setup, extract under `ComfyUI/custom_nodes/`, install dependencies and restart. |
| [Standalone Windows app](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.3.2/Vidu-S3-Portable-Setup.zip) | Extract the ZIP, run `Install-Vidu-S3.cmd`, then launch `ViduS3.exe`. Setup downloads the runtime on first install. Settings supports automatic downloads for compatible updates. [Desktop guide in Chinese](https://github.com/T8mars/Comfyui-Vidu-S3-T8/blob/main/desktop/README.md) |

Download weights separately. Use an NVIDIA GPU with BF16 support, CUDA PyTorch, compatible Triton and FFmpeg. Start with **Mini at 384 for 3 seconds**. If VRAM runs low, use `stream` placement and set the text encoder to `cpu`.

<details>
<summary>Install the nodes with Git</summary>

From the root of a V3-compatible ComfyUI installation, use its Python interpreter and keep the existing CUDA build of PyTorch.

```bash
git clone https://github.com/T8mars/Comfyui-Vidu-S3-T8.git custom_nodes/Comfyui-Vidu-S3-T8
python -m pip install -r custom_nodes/Comfyui-Vidu-S3-T8/requirements.txt
```

</details>

## Single-GPU acceleration and benchmarks

Choose `sage_triton` in **Load Model → attention** or **Advanced settings → Attention** on desktop. This path targets the RTX 4090 (SM 8.9) and SM 12.0. Start with Mini, `auto` placement and `quantized` precision. The `cudnn` fast path and fused refiner optimizations remain specific to SM 12.0.

Sage Triton handles eligible BF16 attention with head size 128. Other calls use PyTorch SDPA. Check the output JSON for a positive `ranks[0].attention_calls.sage_triton` count. If the host's backend precision settings cannot be read, the first-frame cache is skipped. Host settings remain unchanged. Keep the original attention setting for same-seed comparisons.

**Existing v0.3.0 weights work with both modes.** The loader and attention kernels changed in v0.3.1. For a fresh install, Avatar Mini uses 61.06 GiB with the compact encoder download. [Per-model file lists](https://huggingface.co/t8star/Vidu-S3-Comfy/tree/main/manifests/v0.3.1)

| Time to the completed MP4 | v0.3.0 default | v0.3.1 default | cuDNN BF16 | Sage Triton INT8 |
| --- | ---: | ---: | ---: | ---: |
| First clip | 154.87 s | 143.07 s | 115.78 s | 103.76 s |
| Same process and inputs, new seed | 118.01 s | 104.44 s | 62.84 s | 55.71 s |

RTX 5090 Laptop 24 GB, Avatar Mini, 512 preset, 4.5 s input, original sampling and refinement. One render per cell with existing file and compiler caches, timed from generation to MP4. Sage Triton reached 1.49× on the first clip and 2.12× on the repeat. Changing image, speech, prompt and seed took 83.96 s. Both tested default-mode MP4s matched their v0.3.0 hashes. The accelerated modes can change facial details. [Desktop settings screenshot](https://raw.githubusercontent.com/T8mars/Comfyui-Vidu-S3-T8/main/docs/media/speed-settings.jpg)

## Acceleration and precision in 0.3.0

Open Advanced settings in the app or the Load Model node in ComfyUI. Existing workflows keep their original precision. On SM 12.0 GPUs, seven common INT8 projection shapes use a tuned kernel with BF16 output. Other shapes and GPUs keep the standard kernel.

| Use case | Settings | Behavior |
| --- | --- | --- |
| Everyday generation | `auto` + `quantized` | Mini uses INT8 and Pro uses calibrated W4A8. Single-GPU Mini prioritizes video layers. Offline single-GPU jobs retry once with layer streaming after a CUDA out-of-memory error. |
| Limited VRAM | `stream` + `cpu` text encoder | Load weights on demand. Start at 384. |
| Experimental compression | `int6` or `int4` on single-GPU Mini | Repack intermediate MLPs in memory at each load. Attention, first and last blocks and the refiner keep their precision. Expect extra load time and possible changes to facial detail. |
| Compare the same seed | `compat` + `quantized` | Use legacy placement and disable the tuned INT8 kernel, Mini condition cache and shared Pro column quantization. |

The built-in downloader uses four pinned text encoder shards, saving about 20.66 GiB. Existing nine-shard installations still work. The four quantized variants share about 244.64 GiB in total. Avatar Mini alone needs about 61.06 GiB. Both experimental modes reuse the original Mini INT8 download and leave it intact.

The output JSON records the attention backends used, resident layers, stage times and peak VRAM. The `saved_weight_bytes` field measures packed weights only. Automatic placement can use the freed space for more resident layers, so peak VRAM may change less.

## Recreate the first shot in ComfyUI

![Night train workflow showing the portrait, audio, Avatar node and original clip preview](https://raw.githubusercontent.com/T8mars/Comfyui-Vidu-S3-T8/main/docs/media/comfyui.jpg)

1. Follow the [model card](https://huggingface.co/t8star/Vidu-S3-Comfy) to install `avatar-mini` and the shared components under `ComfyUI/models/Vidu-S3/`. Preserve the folder structure. To reuse an existing directory, register it as `vidu_s3` in `extra_model_paths.yaml`.
2. Open [workflow 06](example_workflows/06_editing_inspect.json), select `avatar-mini` and run `check`. Use `download` for missing files or `verify-and-repair` to check and restore them. The upstream text encoder requires [T5Gemma access](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it) and `hf auth login`.
3. Extract the [teaching workflows](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.2.1/ComfyUI-Class.zip). Copy all **eight files** inside `input` directly into `ComfyUI/input/`. Drag `workflows/01_train.json` onto the canvas, check the model folder and audio, then run. Look for the MP4 and JSON report in `ComfyUI/output/ViduS3/NextFrame/`.

| Bundled workflows | Purpose |
| --- | --- |
| [01 Avatar](example_workflows/01_avatar_inputs.json) · [02 Editing](example_workflows/02_editing_inputs.json) | Use your own portrait and audio, or edit a clip with optional original audio. |
| [03 Avatar example](example_workflows/03_avatar_example.json) · [04 Two references](example_workflows/04_editing_two_references.json) | Try bundled media without the teaching kit. |
| [05 Timeline](example_workflows/05_avatar_timeline.json) · [06 Inspect](example_workflows/06_editing_inspect.json) | Schedule actions and reference changes or check model files. |
| [07 Live avatar](example_workflows/07_avatar_live.json) · [08 Live editing](example_workflows/08_editing_live.json) | Run the graph and open the live panel for files, microphone or camera input. |

## Windows app

![The desktop Create view with the train portrait, audio and preflight result](https://raw.githubusercontent.com/T8mars/Comfyui-Vidu-S3-T8/main/docs/media/desktop-en.jpg)

Select a model directory in **Models**. In **Create → Avatar**, load an image and an audio file, enter a motion prompt and run the preflight check before generating. Open **History** to review results, mark favorites or reuse settings.

<details>
<summary>Offline classroom and teaching material</summary>

![Classroom player with looping and a first-frame comparison](https://raw.githubusercontent.com/T8mars/Comfyui-Vidu-S3-T8/main/docs/media/classroom.jpg)

Open **Settings → By T8star → Tutorial clips** to visit the release. Extract the [full kit](https://github.com/T8mars/Comfyui-Vidu-S3-T8/releases/download/v0.2.1/Next-Frame-T8star.zip) and open `classroom.html` in a browser. Press 1–6 to switch between the film, four clips and the comparison. The Chinese-language kit includes a version without dialogue subtitles, audio stems, prompts, seeds and workflows.

</details>

Browser capture usually requires localhost or HTTPS. Playback is 24 fps. Inference speed depends on hardware. The online director is off by default. Configure `DASHSCOPE_API_KEY` and review which media will leave the device before enabling it.

## License

This product is based on Vidu S3.

Use and redistribution are subject to the [license](LICENSE), [notices](NOTICE) and [third-party terms](THIRD_PARTY_NOTICES.md). The EU, UK, US and South Korea require separate written authorization. Review commercial terms, use media you have rights to process and retain AI-generated labels. [Modifications](MODIFICATIONS.md)

## T8star

[Bilibili](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix/) · [Hugging Face](https://huggingface.co/t8star) · [Free gallery](https://www.openzhenzhen.com)<br>
[Online AI apps](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121) · [ComfyUI bundle](https://pan.quark.cn/s/264edb7e36bd) · [API](https://api.seedance.nz/sign-up?aff=5f4w)
