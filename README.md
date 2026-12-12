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
