# Speaker Separation

[简体中文](README.md) · English

## About

Separate speakers in a recording into individual tracks aligned to the original timeline, with timestamps for each speaker’s turns.

**Features**

- Separate speaker tracks from audio or video
- Speaker IDs and timestamps for each turn
- Structured dialogue turns in JSON

<a name="catalog"></a>

[Browse all 3 nodes and wiring diagrams](#ports)

## Examples

<details>
<summary>Separate interview audio by speaker</summary>

Nodes · [自动说话人分离](#node-1)

![Separate interview audio by speaker (Chinese diagram)](docs-cn/art/workflow.svg)

![自动说话人分离 wiring diagram](docs-cn/art/node-001.svg)

</details>

## ComfyUI workflow

Start with [自动说话人分离](#node-1).

1. Load a recorded interview.
2. Identify the speakers automatically.
3. Separate their audio tracks.
4. Check each track against the timestamps.

[Separate speakers in a WAV recording · JSON](workflows/speaker_separation.json) · [Speaker separation in API format · JSON](workflows/speaker_separation.api.json)

<a name="install"></a>

## Installation

Install [ComfyUI](https://github.com/Comfy-Org/ComfyUI) and `comfy-cli`, then configure the CLI to use the registry that hosts this version.

```bash
comfy node install comfyui-speaker-separation-offline@1.0.4 --mode local --no-deps --exit-on-fail
```

`--no-deps` skips dependency installation. The package uses the libraries in the image and the bundle. Restart ComfyUI, double-click the canvas and search for `自动说话人分离`.

Reference environment · Linux x86_64 · Python 3.12 · ComfyUI 0.48.1

<a name="ports"></a>

## Parameters and wiring

<a name="node-1"></a>

<details>
<summary>自动说话人分离</summary>

Workflow ID `AutomaticSpeakerSeparation` · Menu `音频/说话人分离`

![自动说话人分离 · wiring diagram](docs-cn/art/node-001.svg)

| Direction | Port or parameter | Type | Values or description |
|:---|:---|:---|:---|
| Required | `media_file` | `STRING` | Text |
| Output 1 | `人物音轨` | `AUDIO` | List |
| Output 2 | `人物编号` | `STRING` | List |
| Output 3 | `结果JSON` | `STRING` | Text |

This node can serve as a workflow output.

</details>

<a name="node-2"></a>

<details>
<summary>说话人分离结果</summary>

Workflow ID `SpeakerSeparationResult` · Menu `音频/说话人分离`

![说话人分离结果 · wiring diagram](docs-cn/art/node-002.svg)

| Direction | Port or parameter | Type | Values or description |
|:---|:---|:---|:---|
| Required | `separation` | `SPEAKER_SEPARATION_RESULT` | — |

This node can serve as a workflow output.

</details>

<a name="node-3"></a>

<details>
<summary>说话人及背景分离</summary>

Workflow ID `SpeakerSeparationProcess` · Menu `音频/说话人分离`

![说话人及背景分离 · wiring diagram](docs-cn/art/node-003.svg)

| Direction | Port or parameter | Type | Values or description |
|:---|:---|:---|:---|
| Required | `source` | `AUDIO,STRING` | Connected input |
| Output 1 | `SPEAKER_SEPARATION_RESULT` | `SPEAKER_SEPARATION_RESULT` | — |

</details>

---

[Packaging](PACKAGING.md) · [Original documentation](README.md#original)
