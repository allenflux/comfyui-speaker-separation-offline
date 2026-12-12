# Packaging & Hardening Summary — `comfyui-speaker-separation-offline`

| Field | Value |
| --- | --- |
| Package Name | `comfyui-speaker-separation-offline` |
| Version | `1.0.2` |
| PublisherId | `thirdparty` |
| Python Files Modified | `5` / `27` |
| OOM Preflight Call Sites Guarded | `0` |
| HuggingFace Calls Hardened (`local_files_only=True`) | `4` |
| Runtime `pip` Calls Neutralized | `1` |
| `torch.cuda.empty_cache()` Guarded | `0` |
| Public Sanitization | 剔除125MB Pod虚拟环境与软链+脱敏Dockerfile+缺配明确报错(SPEAKER_SEPARATION_RUNTIME) |
| Non-Runtime Bloat / Venv Files Stripped | `6` |
| Syntax Check (`compile` all `.py`) | **PASS** (`0` compiled) |
| Strict Public Safety Scan (text + binary) | **PASS** (0 internal domains/IPs/secrets) |

## 本轮复核（2026-12-12）

- Hugging Face 本地模型缺失时提示配置路径、文件、缓存与修复步骤，保留原异常类型。
- ZIP 候选版本为 `1.0.2`。包内有目标镜像生成的节点清单。完整工作流、GPU 和 OOM 验收等待实测。
