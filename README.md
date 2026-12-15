# Speaker Separation

简体中文 · [English](README.en.md)

## 简介

从音频或视频中分离各位说话人的声音，输出保留原始时间轴的独立音轨和发言时间表。

**主要功能**

- 从音频或视频中按说话人分轨
- 保留每位说话人的发言时间和编号
- 以 JSON 输出对话轮次

<a name="catalog"></a>

[查看全部 3 个节点及接线图](#ports)

## 示例

<details>
<summary>按说话人拆分访谈音轨</summary>

相关节点　[自动说话人分离](#node-1)

![按说话人拆分访谈音轨](docs-cn/art/workflow.svg)

![自动说话人分离 接线图](docs-cn/art/node-001.svg)

</details>

## ComfyUI 工作流

在画布上添加 [自动说话人分离](#node-1)。

将多人访谈拆成独立音轨，每条音轨保留原始时间位置。对照发言时间表逐人试听，就能单独调整音量，或把指定说话人的片段送去转写。

[从 WAV 录音中分离说话人 · JSON](workflows/speaker_separation.json) · [说话人分离的 API 输入示例 · JSON](workflows/speaker_separation.api.json)

<a name="install"></a>

## 安装

先安装 [ComfyUI](https://github.com/Comfy-Org/ComfyUI) 和 `comfy-cli`，将 CLI 指向提供此版本的 Registry。

```bash
comfy node install comfyui-speaker-separation-offline@1.0.4 --mode local --no-deps --exit-on-fail
```

`--no-deps` 会跳过依赖安装，运行时使用镜像和包中已有的依赖。重启 ComfyUI 后，双击画布搜索 `自动说话人分离`。

参考环境为 Linux x86_64、Python 3.12 和 ComfyUI 0.48.1。

<a name="ports"></a>

## 参数与接线图

<a name="node-1"></a>

<details>
<summary>自动说话人分离</summary>

工作流标识 `AutomaticSpeakerSeparation`　·　菜单 `音频/说话人分离`

![自动说话人分离 · 接线图](docs-cn/art/node-001.svg)

| 方向 | 端口或参数 | 数据类型 | 说明或取值 |
|:---|:---|:---|:---|
| 必填 | `media_file` | `STRING` | 文本 |
| 输出 1 | `人物音轨` | `AUDIO` | 列表 |
| 输出 2 | `人物编号` | `STRING` | 列表 |
| 输出 3 | `结果JSON` | `STRING` | 文本 |

可作为工作流执行终点。

</details>

<a name="node-2"></a>

<details>
<summary>说话人分离结果</summary>

工作流标识 `SpeakerSeparationResult`　·　菜单 `音频/说话人分离`

![说话人分离结果 · 接线图](docs-cn/art/node-002.svg)

| 方向 | 端口或参数 | 数据类型 | 说明或取值 |
|:---|:---|:---|:---|
| 必填 | `separation` | `SPEAKER_SEPARATION_RESULT` | — |

可作为工作流执行终点。

</details>

<a name="node-3"></a>

<details>
<summary>说话人及背景分离</summary>

工作流标识 `SpeakerSeparationProcess`　·　菜单 `音频/说话人分离`

![说话人及背景分离 · 接线图](docs-cn/art/node-003.svg)

| 方向 | 端口或参数 | 数据类型 | 说明或取值 |
|:---|:---|:---|:---|
| 必填 | `source` | `AUDIO,STRING` | 接线输入 |
| 输出 1 | `SPEAKER_SEPARATION_RESULT` | `SPEAKER_SEPARATION_RESULT` | — |

</details>

---

[打包说明](PACKAGING.md)

<a name="original"></a>

<details>
<summary>展开查看原有文档、来源与版本说明</summary>

# comfyui-speaker-separation-offline

Offline-ready, memory-guarded ComfyUI custom node pack (`comfyui-speaker-separation`) prepared for air-gapped deployments and memory-bounded containers.

## Offline & Stability Hardening

- **Preflight RAM/VRAM OOM protection (`_offline_memory.py`)**: Guards large (`>= 64 MiB`) tensor allocations, concatenations, upscales, and batch repeats (`0` call sites) via ComfyUI `comfy.memory_management.check_cpu_allocation` (with cgroup v2/v1 fallback) and GPU free VRAM checks.
- **Zero startup/runtime pip installs**: Removed `install.py` / `requirements.txt` (`dependencies = []` in `pyproject.toml`) and neutralized `1` runtime pip call(s).
- **Offline-first model loading**: Enforced `local_files_only=True` on `4` HuggingFace loader/download call(s) (overridable via `COMFYUI_OFFLINE_ALLOW_DOWNLOAD=1`).
- **CPU-only & headless safety**: Guarded `0` `torch.cuda.empty_cache()` call(s) and `0` top-level `PromptServer.instance` reference(s).
- **Public sanitization**: 剔除125MB Pod虚拟环境与软链+脱敏Dockerfile+缺配明确报错(SPEAKER_SEPARATION_RUNTIME).
- **Built-in offline fallbacks**: none required.

## 必填配置项与缺省报错说明（Required Configuration）

本仓库公开化时已彻底清除内网地址与密钥默认值；运行时若以下必填项未配置，节点将直接抛出明确报错并指出缺失的环境变量/参数名：

| 配置项（环境变量 / 节点参数） | 说明 | 示例 / 备注 |
| --- | --- | --- |
| `SPEAKER_SEPARATION_RUNTIME` | 指向包含 `.multi-venv`/`.diar-venv`/`.background-venv` 与 `models/` 的运行目录（原 125MB Pod 虚拟环境与模型软链已剔除） | 通过 `speaker_runtime/install_runtime.py --model-root <models/speaker-separation>` 初始化或挂载 |
| `SPEAKER_CORRNET_ASSETS` | 可选背景分离 CorrNet 模型目录 | 默认 `<runtime>/models/corrnet` |


</details>
