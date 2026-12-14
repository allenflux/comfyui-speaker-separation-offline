# speaker separation

从音频或视频中分离各位说话人的声音，输出保留原始时间轴的独立音轨和发言时间表。后续可以按说话人转写、配音或单独调整音量。

[节点索引](#catalog)　·　[打包说明](PACKAGING.md)　·　[原版说明](#original)

## 使用示例

```mermaid
flowchart LR
    A["载入多人访谈录音"] --> B["自动识别说话人"] --> C["分离各自的音轨"] --> D["对照时间表逐人试听"]
    style A fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    style B fill:#ede9fe,stroke:#8b5cf6,color:#4c1d95
    style C fill:#ede9fe,stroke:#8b5cf6,color:#4c1d95
    style D fill:#ccfbf1,stroke:#0d9488,color:#134e4a
```

## 安装与定位

接口参考版本 **1.0.4**　·　**3** 个节点　·　部署基线 **Linux x86_64 / Python 3.12 / ComfyUI 0.48.1**

在已配置对应 Registry 的 ComfyUI 环境中，使用以下命令安装指定版本。`--no-deps` 会跳过依赖安装，运行时使用镜像和包内提供的依赖。

```bash
comfy node install comfyui-speaker-separation-offline@1.0.4 --mode local --no-deps --exit-on-fail
```

重启 ComfyUI 后，在画布上双击并搜索 **自动说话人分离**。导入 API 工作流时，用下表中的 `class_type` 核对节点标识。

<a name="catalog"></a>

## 节点索引

点击节点名查看接线图。蓝色表示必填项，橙色表示可选项，绿色表示输出。`COMBO` 表示下拉选择。端口较多时，图中每组展示前四项，完整顺序见图下方的表格。

| 节点接线图 | 工作流 class_type | 必填 / 可选 | 输出类型 |
|:---|:---|---:|:---|
| [自动说话人分离](#node-1) | `AutomaticSpeakerSeparation` | 1 / 0 | `AUDIO` · `STRING` |
| [说话人分离结果](#node-2) | `SpeakerSeparationResult` | 1 / 0 | 执行终点 |
| [说话人及背景分离](#node-3) | `SpeakerSeparationProcess` | 1 / 0 | `SPEAKER_SEPARATION_RESULT` |

<a name="node-1"></a>

### 自动说话人分离

工作流标识 `AutomaticSpeakerSeparation`　·　菜单 `音频/说话人分离`

```mermaid
flowchart LR
    N["自动说话人分离"]
    A["media_file · STRING"] -->|必填| N
    N -->|输出| Z["人物音轨 · AUDIO<br/>人物编号 · STRING<br/>结果JSON · STRING"]
    style N fill:#ede9fe,stroke:#8b5cf6,color:#4c1d95
    style A fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    style Z fill:#ccfbf1,stroke:#0d9488,color:#134e4a
```

| 方向 | 端口或参数 | 数据类型 | 说明或取值 |
|:---|:---|:---|:---|
| 必填 | `media_file` | `STRING` | 文本 |
| 输出 1 | `人物音轨` | `AUDIO` | 列表 |
| 输出 2 | `人物编号` | `STRING` | 列表 |
| 输出 3 | `结果JSON` | `STRING` | 文本 |

可作为工作流执行终点。

<a name="node-2"></a>

### 说话人分离结果

工作流标识 `SpeakerSeparationResult`　·　菜单 `音频/说话人分离`

```mermaid
flowchart LR
    N["说话人分离结果"]
    A["separation · SPEAKER_SEPARATION_RESULT"] -->|必填| N
    N --> Z["执行终点"]
    style N fill:#ede9fe,stroke:#8b5cf6,color:#4c1d95
    style A fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    style Z fill:#ccfbf1,stroke:#0d9488,color:#134e4a
```

| 方向 | 端口或参数 | 数据类型 | 说明或取值 |
|:---|:---|:---|:---|
| 必填 | `separation` | `SPEAKER_SEPARATION_RESULT` | — |

可作为工作流执行终点。

<a name="node-3"></a>

### 说话人及背景分离

工作流标识 `SpeakerSeparationProcess`　·　菜单 `音频/说话人分离`

```mermaid
flowchart LR
    N["说话人及背景分离"]
    A["source · AUDIO STRING"] -->|必填| N
    N -->|输出| Z["SPEAKER_SEPARATION_RESULT"]
    style N fill:#ede9fe,stroke:#8b5cf6,color:#4c1d95
    style A fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    style Z fill:#ccfbf1,stroke:#0d9488,color:#134e4a
```

| 方向 | 端口或参数 | 数据类型 | 说明或取值 |
|:---|:---|:---|:---|
| 必填 | `source` | `AUDIO,STRING` | 接线输入 |
| 输出 1 | `SPEAKER_SEPARATION_RESULT` | `SPEAKER_SEPARATION_RESULT` | — |

<a name="original"></a>

## 原版说明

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
