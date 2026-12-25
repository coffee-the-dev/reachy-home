---
title: Reachy Home
emoji: 🏠
colorFrom: red
colorTo: blue
sdk: static
pinned: false
short_description: Home companion for Reachy Mini
suggested_storage: large
tags:
 - reachy_mini
 - reachy_mini_python_app
---

# Reachy Home

Home companion app for the Reachy Mini robot, forked from Pollen's [conversation app](https://github.com/pollen-robotics/reachy_mini_conversation_app): realtime voice, vision, personality-aware tools, choreographed motion, attention and idle life.

![Reachy Mini Dance](docs/assets/reachy_mini_dance.gif)

## Table of contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running the app](#running-the-app)
- [LLM tools](#llm-tools-exposed-to-the-assistant)
- [Creating and adding tools](#creating-and-adding-tools)
- [Attention](#attention)
- [People](#people)
- [Quiet mode](#quiet-mode)
- [Wake word](#wake-word)
- [Advanced features](#advanced-features)
- [Contributing](#contributing)
- [License](#license)

## Overview

- Low-latency audio conversation through the Hugging Face realtime backend, using the built-in server or a local endpoint.
- Vision is handled by the realtime backend when the `camera` tool is used.
- Layered motion system queues primary moves (dances, emotions, goto poses, breathing) while blending speech-reactive wobble.
- Idle life from [reachy_alive](https://huggingface.co/spaces/HTurlet15/reachy_alive) (Apache-2.0): reachy_alive's breathing, and after every 25–60 s of quiet a yawn, stretch, hiccups, a recorded mood or, rarely, a sneeze, with their sounds (`play_idle_move`). How likely each move is can be changed in **Settings → Movement → Idle moves** (a relative weight from 0 to 10, 0 turning a move off; sneezing defaults to 0.2, the others to 1). The recorded moves come from the public [`HTurlet15/reachy-alive`](https://huggingface.co/datasets/HTurlet15/reachy-alive) and Pollen emotions datasets, downloaded on first use.
- Attention: the robot turns toward whoever is talking (or a sudden noise), follows people the camera sees with its head and body (and keeps turning the way they left the frame), and pans the room when nobody has been around for a while. See [Attention](#attention).
- People: the robot knows who is speaking (by voice) and who is in view (by face), tells the conversation, and keeps memories per person. The recognition models run on a separate server, not on the robot. See [People](#people).
- Async tools integrate motion, camera capture, and MCP Tool Spaces. The optional web UI (`--ui`) manages conversations, personalities, tools, and settings, and its Talk view can show the live transcript. The backend's per-turn latencies appear there when **Settings → Developer options → Show response latencies** is on; the choice is saved across launches.

## Architecture

The app connects the user, AI services, and robot hardware:

<p align="center">
  <img src="docs/assets/conversation_app_arch.svg" alt="Architecture Diagram" width="600"/>
</p>

## Installation

> [!IMPORTANT]
> Install [Reachy Mini's SDK](https://github.com/pollen-robotics/reachy_mini/) before using this app.<br>
> Windows support is currently experimental and has not been extensively tested. Use with caution.

<details open>
<summary>Using uv (recommended)</summary>

Set up with [uv](https://docs.astral.sh/uv/):

```bash
# macOS (Homebrew)
uv venv --python /opt/homebrew/bin/python3.12 .venv

# Linux / Windows (Python in PATH)
uv venv --python python3.12 .venv

source .venv/bin/activate
uv sync
```

Include dev dependencies:
```bash
uv sync --group dev
```

</details>

> [!NOTE]
> Run `uv sync --frozen` to install the exact dependency set from `uv.lock` without re-resolving versions.

<details>
<summary>Using pip</summary>

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Install dev dependencies:
```bash
pip install -e .[dev]                   # Development tools
```

</details>

## Configuration

The default setup uses the Hugging Face backend and does not require an API key.

Copy `.env.example` to `.env` when you want to point Hugging Face at your own local endpoint.

| Variable | Description |
|----------|-------------|
| `REALTIME_TRANSCRIPTION_LANGUAGE` | Conversation language for every personality. Defaults to `auto` for automatic language detection; set to a backend-supported code such as `en` for English or `zh` for Chinese to fix the language. A fixed language forces speech recognition and synthesis, and the model is told to greet and answer in it. |
| `LOCAL_BARGE_IN_ENABLED` | Local audio interruption. Defaults to `true`; requires `LOCAL_VAD_ENABLED=true`. |
| `GESTURES_ENABLED` | Speech-driven gestures. Defaults to `true`. The robot plays a matching recorded emotion as it starts an expressive sentence and reacts to what the user says, with no tool call; neutral sentences get none. A 118 MB multilingual gesture model (MiniLM fine-tuned to pick a move) is downloaded on first use, after the greeting, to the app's cache folder; from then on it is loaded at startup, before the conversation opens. It runs on CPU with ONNX Runtime and uses about 120 MB of RAM, growing towards 220 MB as conversations reach more of its vocabulary; that part is memory-mapped from disk, so the system can reclaim it. The **Movement** switch in the settings UI overrides it and applies without a restart. |
| `GESTURES_LEVEL` | How readily the robot gestures: `when_necessary`, `when_sure` (default), `when_unsure` or `every_sentence`. Each level sets how sure the gesture model must be before a gesture plays. `every_sentence` also fills the robot's plain sentences with a calm nod or thinking look, unless it already reacted to what the user said, and lets a reaction and a confident reply gesture play one after the other. The **Expressiveness** control under **Movement** in the settings UI overrides it. |
| `LOCAL_VAD_ENABLED` | Local Silero speech detection for faster physical listening reactions. Defaults to `true`; set to `false` to use server VAD alone for movement. |
| `HF_REALTIME_CONNECTION_MODE` | Hugging Face connection selector: `deployed` uses the built-in Hugging Face server; `local` uses `HF_REALTIME_WS_URL`. Defaults to `deployed`. |
| `HF_REALTIME_WS_URL` | Direct websocket endpoint for your own Hugging Face backend. Accepts either a base URL like `ws://127.0.0.1:8765/v1` or the full websocket URL `ws://127.0.0.1:8765/v1/realtime`. Used when `HF_REALTIME_CONNECTION_MODE=local`. The voice picker and voice checks then list the voices beside it, `GET <base>/v1/audio/voices` (`{"voices": [...]}`, read at startup and whenever the picker opens); the built-in server, or a backend that does not answer, keeps the built-in `pip`, `brian`, `elise`, `marin`. The default voice is `pip`; a personality naming a voice the backend lacks uses it instead. |
| `HF_TOKEN` | Optional token for Hugging Face access. Local endpoints receive only this explicitly configured token. For a trusted local `?intent=conversation` endpoint, voice discovery also sends this bearer token. The voice list can contain strings or objects with a `name`. |
| `REACHY_MINI_APP_TIMEOUT_MINUTES` | Minutes of inactivity before Reachy goes to sleep and the app stops. Defaults to `1440` (one day); set to `0` to disable. |
| `REACHY_MINI_INSTANCE_PATH` | Directory for this instance's data: long-term memory, user personalities and settings. Defaults to `reachy_home` beside the daemon's own config (`~/.config/reachy_mini` on Linux). On first start it copies the data from `conversation_app`, the folder Pollen's conversation app uses (and this app shared before), or else from inside the installed package where older versions wrote it; the original is left as it was. |
| `REACHY_MINI_MEMORY_ENABLED` | Long-term memory. When `false`, remembered facts stay on disk but are not injected into the prompt, and the `remember` / `forget` tools decline. Defaults to `true`. |
| `IDENTITY_URL` | Base URL of the voice (speaker-id) and face recognition services used by [People](#people). Unset by default: no voice clips are sent, nobody is recognised by voice, and quiet mode can only be turned off with its switch. |
| `REACHY_MINI_CAMERA_ENABLED` | Camera tool. `--no-camera` forces it off regardless. Defaults to `true`. |
| `WAKE_WORD_ENABLED` | Require a wake word before sending microphone audio to the conversation. Defaults to `false`. Editable live in **Settings → Wake word**; see [Wake word](#wake-word). |
| `WAKE_WORD_MODEL` | Built-in openWakeWord model (`hey_jarvis`, `alexa`, `hey_mycroft`, `hey_rhasspy`) or custom `.onnx` model name in `<instance>/wake_words/`. Defaults to `hey_jarvis`. |
| `WAKE_WORD_THRESHOLD` | Wake word classifier threshold (`0.05`–`0.99`). Defaults to `0.5`. |
| `WAKE_WORD_WINDOW_S` | Seconds of quiet after speech or playback before returning to standby (`0`–`600`). Defaults to `20`. |
| `WAKE_WORD_COOLDOWN_S` | Minimum seconds between consecutive wake triggers (`0`–`10`). Defaults to `1.5`. |

These variables are the starting value. What you change through the settings UI
(or from the mobile app) is written to `settings.json` in the instance directory
and wins over them, so a toggle always does what it says.

Pick the conversation language with the flag button next to the personality on the Talk view. **Save for** chooses between the active personality only and all personalities; saving for all also clears the languages saved for single personalities. A personality's own language wins over the shared one and applies from the startup greeting on, so switching personality switches the language with it. Saving reconnects the conversation, and Reachy greets you again in the new language.

`LOCAL_VAD_ENABLED` defaults to `true`. Change **Local speech detection** in the gear-wheel **Settings → Speech behavior** view. Saved choices take precedence over environment defaults and persist across launches; saving reconnects the conversation to apply the change. Local Silero VAD and server VAD both control physical listening: either detector freezes the antennas and suppresses idle movement. Movement resumes smoothly once both report silence. Local detection holds through 400 ms of silence and clears after 500 ms without microphone frames. Model history clears after each completed speech segment and after 500 ms of consecutive low-confidence idle audio (512 ms at the 32 ms inference cadence). These resets preserve pending microphone samples and context during speech and within-segment pauses. It uses the SDK's 16 kHz microphone audio; conversation turns continue to use server VAD. If local detection fails, the app logs a warning and uses server VAD alone.

Local barge-in defaults to enabled. Change **Local barge-in** in **Settings → Speech behavior**, or set `LOCAL_BARGE_IN_ENABLED=false` to disable it when no saved preference exists. It requires local speech detection; disabling that switch also disables local interruption while preserving the saved barge-in preference. While audio is buffered or being submitted for playback (plus a 100 ms trailing margin), a Silero speech candidate lowers upcoming playback to 25% amplitude. Playback only stops once server VAD confirms the user turn, so loud background speech ducks the robot without dropping its answer; late audio from the interrupted response is discarded. A rejected candidate restores normal volume after 64 ms of silence. Server interruptions remain enabled, and microphone audio continues streaming to the backend. Playback is fed to the SDK in paced 20 ms chunks; already-submitted audio and SDK/transport latency delay audible volume changes. This is experimental: speaker echo, motor noise, audible latency and CPU overhead still need robot testing. With `--debug`, open `/static/vad-monitor.html` on the app settings server for a read-only live monitor with completed user and robot transcripts. The transcript view keeps the last 100 turns received while the page is open and clears on refresh. The `/rpc` WebSocket emits `conversation.vad` diagnostics with a Unix timestamp, the latest Silero speech probability, local/server/combined listening states, barge-in candidate and playback gain. Probability updates are limited to 10 Hz; state changes are reported immediately. Diagnostics reuse existing inference and do not change the inactivity timer.

When the backend answers a turn it cut short because the user kept talking (the speech-to-speech gateway's `max_turn_ms`), it marks the `input_audio_buffer.speech_started` of the speech that carries on with `"interrupt_response": false`. That start neither stops nor ducks the answer playing; the next ordinary speech start interrupts as usual.

On the first startup with local VAD enabled, the app downloads the [Silero VAD v6.2.1 model and MIT license](https://github.com/snakers4/silero-vad/tree/v6.2.1) directly from the pinned upstream commit and verifies their SHA-256 checksums. They are stored in the Hugging Face assets cache (`HF_HOME/assets`, or `HF_ASSETS_CACHE` when set), like the cached emotion recordings. Later starts reuse the files without a network request. The model runs on CPU with ONNX Runtime. If the download or model load fails, the app logs a warning and continues with server VAD alone.

### Hugging Face Connection Modes

Use the built-in Hugging Face server through the app-managed Space proxy. This is the default for a new install; set it explicitly only when you want to switch back from a saved local endpoint:

```env
HF_REALTIME_CONNECTION_MODE=deployed
```

Deployed session allocation falls back to cached `hf auth login` credentials and reports the daemon-provided hardware ID when available. Cached credentials and the hardware ID are not sent to local endpoints.

Run your own realtime voice backend using [speech-to-speech](https://github.com/huggingface/speech-to-speech) on the same machine as the conversation app:

```env
HF_REALTIME_CONNECTION_MODE=local
HF_REALTIME_WS_URL=ws://127.0.0.1:8765/v1/realtime
```

For a backend that supports `conversation.item.truncate`, append `?intent=conversation` to the WebSocket URL. This requests 16 kHz PCM and reports where the player stopped on interruption, excluding buffered audio. The position uses the SDK playback schedule, not a hardware timestamp.

Run your own Hugging Face backend on your laptop and connect to it from Reachy Mini Wireless over the same Wi-Fi network:

```env
HF_REALTIME_CONNECTION_MODE=local
HF_REALTIME_WS_URL=ws://<your-laptop-lan-ip>:8765/v1/realtime
```

For that LAN setup, make sure the backend listens on an address reachable from the robot, not only on `127.0.0.1`.

If the backend stays bound to loopback on your laptop, you can forward it into the robot over SSH instead:

```bash
ssh -N -R 8765:127.0.0.1:8765 <robot-user>@<robot-host>
```

Then set this on the robot:

```env
HF_REALTIME_CONNECTION_MODE=local
HF_REALTIME_WS_URL=ws://127.0.0.1:8765/v1/realtime
```

In the web UI's Settings view, the Connection section lets you choose either the built-in server or a local `host:port` target. The UI writes `HF_REALTIME_CONNECTION_MODE` for you, and the local path writes `HF_REALTIME_WS_URL` with a default of `localhost:8765`.

## Running the app

Activate your virtual environment, then launch:

```bash
reachy-home
```

> [!TIP]
> Make sure the Reachy Mini daemon is running before launching the app. If you see a `TimeoutError`, it means the daemon isn't started. See [Reachy Mini's SDK](https://github.com/pollen-robotics/reachy_mini/) for setup instructions.

The app runs in console mode. Add `--ui` to serve the web interface at http://127.0.0.1:7860/.

### CLI options

| Option | Default | Description |
|--------|---------|-------------|
| `--no-camera` | `False` | Run without camera capture. |
| `--ui` | `False` | Serve the web UI at http://127.0.0.1:7860/, in addition to console mode. |
| `--robot-name` | `None` | Optional. Connect to a specific robot by name when running multiple daemons on the same subnet. See [Multiple robots on the same subnet](#advanced-features). |
| `--debug` | `False` | Enable verbose logging for troubleshooting. |

### Examples

```bash
# Audio-only conversation (no camera)
reachy-home --no-camera

# Launch with the minimal web UI for personality/mic/settings control
reachy-home --ui
```

## LLM tools exposed to the assistant

The default profile exposes these tools. Use Tools → Tool access to customize any profile.
Every bundled profile enables `head_tracking` by default; users can still disable it per personality.

| Tool | Action | Dependencies |
|------|--------|--------------|
| `dance` | Queue a dance from `reachy_mini_dances_library`. | Core install only. |
| `stop_dance` | Clear queued dances. | Core install only. |
| `play_emotion` | Play a recorded emotion clip via Hugging Face datasets. | Core install only. Uses the default open emotions dataset: [`pollen-robotics/reachy-mini-emotions-library`](https://huggingface.co/datasets/pollen-robotics/reachy-mini-emotions-library). |
| `stop_emotion` | Clear queued emotions. | Core install only. |
| `camera` | Capture the latest camera frame and analyze it with the selected realtime backend. | Core install only. Requires the camera (disable with `--no-camera`). |
| `idle_do_nothing` | Explicitly remain idle during an idle turn. Not intended for normal conversation turns. | Core install only. |
| `play_idle_move` | Play one of reachy_alive's idle moves with its sounds; the idle policy calls it after 25–60 s of quiet. | Core install only. Downloads the [`HTurlet15/reachy-alive`](https://huggingface.co/datasets/HTurlet15/reachy-alive) and emotions datasets on first use. |
| `move_head` | Look left/right/up/down/front. With attention running it aims the gaze and holds it there for 10 s, ignoring faces and sounds, so a following camera call sees what was asked; without it, a head pose change is queued. | Core install only. |
| `head_tracking` | Start or stop following the user (Settings → Attention keeps the saved choice; this lasts until restart). | Core install only. Needs the camera and the detect service (see [Attention](#attention)). |
| `go_to_sleep` | Run Reachy's sleep movement and stop the current app after an explicit user request. | Core install only. |
| `sweep_look` | Sweep Reachy's head left, right, and back to center; attention holds straight ahead for the sweep instead of pulling it toward a face. | Shared tool, enabled by default in the default profile. |
| `remember` | Save one short, stable fact about the user for future sessions; tagged with the person speaking when their voice is recognised, or the optional `person`. | Core install only. Stored in the app instance data directory. |
| `forget` | Remove a saved memory fact by matching a short query. | Core install only. |
| `volume_control` | Read or change Reachy's speaker or microphone volume. | Core install only. Uses the daemon REST API. |
| `robot_status` | Read one status topic: `name`, `software` (version, update available), `wifi` (IP address, network), `account` (Hugging Face sign-in), `imu` (which way the head is tilted, motion, temperature), `apps` (installed apps). | Core install only. Uses the daemon REST API. The update check and the Wi-Fi network details are wireless-version only; the IP address is reported on any robot. |
| `get_time` | Report the current date and time for a timezone or the user's local time, or the difference between two timezones. | Core install only. Explicit timezone queries work offline. An empty timezone honors an explicit process timezone (`TZ`); otherwise, it estimates the local timezone once per session through [ipwho.is](https://ipwho.is). Lookup failure returns host time with a warning and retries after one minute. |
| `pollen_robotics_reachy_mini_search_tool__search_web` | Search the web and return a short list of results. | Preinstalled MCP Space: `pollen-robotics/reachy-mini-search-tool`. |
| `get_weather` | Report the current weather and a three-day forecast, in Fahrenheit and mph, as a summary that spells out "degrees" for the voice. An empty location means here: home is found once per session from the public IP through [ipwho.is](https://ipwho.is), so the robot never asks where it is. | Core install only. Uses [Open-Meteo](https://open-meteo.com) (no key) for place lookup and forecasts. |
| `quiet_mode` | Go quiet until someone says "Reachy, disable quiet mode" (see [Quiet mode](#quiet-mode)). | Core install only. |
| `pollen_robotics_reachy_mini_knowledge_tool__get_info` | Read the official overview, capabilities, versions, and prices for a Pollen Robotics product or the company. | Preinstalled MCP Space: `pollen-robotics/reachy-mini-knowledge-tool`. |
| `pollen_robotics_reachy_mini_knowledge_tool__search_docs` | Search the official Reachy Mini FAQ and troubleshooting documentation. | Preinstalled MCP Space: `pollen-robotics/reachy-mini-knowledge-tool`. |

> [!NOTE]
> `remember`/`forget` facts are stored in `memory.v1.json` inside the app's instance data directory (`~/.config/reachy_mini/reachy_home/` by default, see `REACHY_MINI_INSTANCE_PATH`). `forget` only removes facts matched by query. To reset all remembered facts, delete this file.

## Creating and adding tools

Tools can run locally as Python code or remotely in an MCP-compatible Hugging Face Space. Keep robot, camera, and local-data operations in local tools. A Space is a better fit for shareable, stateless services such as search and external API lookups.

### Local tools

Create one Python module per tool, with the file name matching the tool's unique `name`. See [`idle_do_nothing.py`](src/reachy_home/tools/idle_do_nothing.py) for a minimal implementation.

Each tool subclasses `Tool` and defines `name`, a model-facing `description`, an object-shaped JSON Schema in `parameters_schema`, and an async `__call__` method. Use `ToolDependencies` for runtime services, and set `needs_response = False` for actions that should not trigger a spoken follow-up. Catch expected operational failures, log them with the module logger, and return `{"error": "..."}` so the conversation can continue.

Restart the app after adding the module. Use Tools → Tool access to enable it for a personality, or add its name to that profile's `default_tools` in `profile.md`. See [External profiles and tools](#external-profiles-and-tools) for external directories and autoload behavior.

### Hugging Face Space tools

To publish a remote tool, create a Gradio Space, expose its API as MCP with `mcp_server=True`, and give each function clear type hints and docstrings. Verify that `https://<space-subdomain>.hf.space/gradio_api/mcp/schema` lists the expected tools before installing the Space.

Use the maintained [search](https://huggingface.co/spaces/pollen-robotics/reachy-mini-search-tool) Space as an example. See Gradio's [MCP server guide](https://www.gradio.app/guides/building-mcp-server-with-gradio) for additional publishing guidance and [Installing Hugging Face Space tools](#installing-hugging-face-space-tools) for this app's installation steps.

## Attention

Where the robot looks is decided by `attention/` and layered under every move: dances, emotions and idle moves play relative to the gaze, and only the movement manager drives the motors. The head turns first; the body follows once the head is more than 20° off it, up to 150° each way. The head stays within 55° of the body (the mechanical limits are 160° and 65°) and eases into that limit rather than stopping against it. The gaze reaches 170° each way: all round but the 20° straight behind, which the camera still covers. Targets arrive as directions (±180°); the gaze takes the turn nearest its last one. A target up to 30° past reach is watched from the limit; further, the gaze turns back round the other way, at the usual speed limits. Whatever a move adds, the commanded head stays within 170° and within 60° of the body, and the body within 150°: past 180° a head pose reads as facing the other side, and the daemon's automatic body yaw (on by default, and any client can switch it on) would swing the body round the long way at full speed, which once knocked the robot over. Inside these limits every pose means the same with automatic body yaw on or off.

Motion is limited so a turn can neither jolt the robot nor tip it: the body turns at most 45°/s and accelerates at most 90°/s², the head 100°/s and 400°/s², the pitch 60°/s and 300°/s², and every turn brakes in time to stop on its target without overshooting (`attention/gaze.py`). As a last resort a thrash guard watches the body: more than 270° of travel within 6 s (a full scan covers about 120°) holds the gaze still for 5 s, ignoring everything seen and heard, and logs a `guard` event.

| Mode | When |
|------|------|
| Following | A person is in view. The same person is kept across frames (tracker IDs); the gaze aims a little below their face, from the pose keypoints (nose, eyes, ears) or the top of their box. |
| Searching | The person was lost for 0.6 s. If they were moving or near the frame edge, the gaze goes 45° further the way they went and waits there for `search_s`. |
| Turning to a sound | The mic array places speech that the conversation's voice detector also hears (the array alone mistakes the robot's own fan and motor noise for speech), or a sound louder than `noise_threshold_dbfs`, more than 30° from the person followed. People near that direction take over within 3 s, and the robot turns toward at most one sound every 3 s. Sounds are ignored while the robot speaks, turns or plays a move, and for 0.6 s after: its own voice, motors and move sounds would otherwise turn it, making more noise to turn toward. The array tells left from right but not front from back. |
| Holding still | The thrash guard tripped: the gaze stays put for 5 s, then rests. |
| Scanning | Nobody seen or heard and no conversation for `idle_scan_after_s`: the body pans ±`idle_scan_range_deg` at `idle_scan_speed_deg_s` until someone shows up or speaks. It pauses while an emote, idle move or dance plays, so the move plays in one place, then carries on from there. With the scan off, the gaze returns straight ahead after 30 s. |

People are found by a YOLO26 detect service: the app sends camera frames over a WebSocket (`detect_url`, for example `wss://gateway.example.com/v1/detect/stream`; unset by default, which sends no frames and follows nobody) and gets person boxes, pose keypoints and tracker IDs back. While it is unreachable the app retries with backoff; sound turning and the idle scan keep working.

**Live diagnostics** (the target icon in the header, `#/attention`) shows what the robot sees, hears and decides. Four times a second: the attention mode, how long it has held it and what ends it (search or sound hold remaining, time until the idle scan); where it aims and where the head and body are now; a top-down view of the body, the gaze, the people and the mic array's direction; the last frame sent to the detect service with every person's box, tracker ID, recognised name, confidence and aim point (filled when it comes from face keypoints), and which were ignored as too weak; detector rate, latency and last error; the mic array's raw reading, the mic level against the noise threshold, and why the last sound did or did not turn the robot. Live, as they happen: the conversation transcript with each response's timings, who said each line (see [People](#people)), and its tool calls and quiet mode changes between the lines; and a timeline of everything the robot did, filterable by kind: sound turns and changes of mode or person, the thrash guard, tool calls and their results, idle moves with the move played, each voice identified (or not) with its score, each recognised face told to the conversation, and each greeting given or skipped with the reason. The attention data is `attention.debug` over `/rpc`, the frame `GET /api/attention/frame.jpg`, the timeline `activity.recent` plus `activity.event` pushes, and the transcript `conversation.history` plus `conversation.transcript`, `conversation.speaker` and `conversation.note` (`kind` "tool" or "quiet", `text`) pushes.

All settings live in **Settings → Attention** (`attention.get` / `attention.set` over `/rpc`) and are saved in `settings.json`, applying immediately:

| Setting | Default | |
|---------|---------|-|
| `sound_turn_enabled` | `true` | Turn toward sounds. |
| `noise_threshold_dbfs` | `-30` | Non-speech sounds louder than this also turn the head. |
| `tracking_enabled` | `true` | Follow people. The `head_tracking` tool switches this until restart. |
| `detect_url`, `detect_model` | unset, `yolo26s-pose` | Detect service and model. |
| `detect_fps` | `8` | Frames sent per second. |
| `min_confidence` | `0.5` | Weaker person detections are ignored. |
| `search_s` | `4` | How long to look for someone who left the frame. |
| `idle_scan_enabled` | `true` | Pan when idle. |
| `idle_scan_after_s` | `60` | Quiet time before the scan starts. |
| `idle_scan_range_deg` | `170` | Pan range each side, up to 170 (170 covers all round with the camera). |
| `idle_scan_speed_deg_s` | `20` | Pan speed. |

## People

The robot recognises who is talking and who it is looking at. The heavy models run on a separate server (one service for voices, one for faces), so the robot only uploads short clips and frames; recognition is off the conversation's path and a service that is down never interrupts it (the People page shows which one is unreachable). Enrolment and voice recognition use `IDENTITY_URL`; faces are recognised on the `detect_url` stream (see Attention).

- **Voice.** Each utterance the conversation hears (from the speech start, with 0.3 s before it, to the stop; at least 1 s of speech, at most 10 s kept, and never while the robot is speaking) is sent as WAV to `POST /v1/speakers/identify`. The current speaker (name, score, time) is kept, and a `people.speaker` notification goes out over `/rpc` whenever it changes.
- **Face.** The detect stream is opened with `identify=1`, so each person detection carries the best gallery match (`name`, `name_score` in `attention.debug`). The person attention follows is named when recognised.
- **Telling the model.** A system message, without prompting a reply: "The person speaking now is Alex." when a voice is recognised, and "Alex is in front of you." when the person followed is recognised, each when the name changes or 5 minutes after it was last said. When a voice clearly unlike anyone enrolled (score under 0.4) follows a recognised speaker, the model is told once that it doesn't know who is talking, so it stops calling them by the last name; a near miss (0.4 up to the match threshold) changes nothing, as it may be the known voice heard badly.
- **Greeting on sight.** Decided in code, not by the model, which only words it: someone recognised by face is greeted by name once the same name has held for 2 s (a flickering identity is no arrival; a face unseen for 3 s has left), the conversation has heard and said nothing for 30 s, the robot is not speaking and no voice sample is recording. Each person is greeted at most once in 4 hours, counted from the last greeting, from arriving while the conversation was busy, or from being heard talking. The cooldowns live in memory, so a restart forgets them.
- **Memory per person.** Facts saved with `remember` are tagged `person` with the speaker recognised in the last 5 minutes (or the `person` argument). The session instructions list general facts first, then, when any fact is about someone, a line telling the model that several people talk to it and to use a name only when told who is speaking or in front of it, then an "About <name>:" section per person. `memory.v1.json` files without `person` load as general facts.
- **Enrolment** (`people.*` over `/rpc`, the People page): `people.list` (everyone known by voice, face or memories, the current speaker and each service's health), `people.add_voice_sample` (records 3–15 s, default 8, from the robot's microphone, which the conversation does not hear meanwhile), `people.add_face_sample` (enrols the largest face in the camera's current frame) and `people.delete` (voice and face, not memories). Add several voice samples and a face sample from different angles for the best match.
- **Enrolling from the conversation.** The last 40 utterances identified are kept in memory (lost on restart): `people.heard` lists them (`id`, `at`, best match `name` or null, `score`), `people.heard_audio {id}` returns one as base64 WAV, and `people.add_heard_voice {name, id}` enrols it as that person's voice, so nobody has to talk on cue.
- **Who said it, in the transcript.** Each final user line carries `speaker` and `speaker_score` when a voice was identified within 3 s before it. A line still without one is named when its identification arrives within 3 s after it, by a `conversation.speaker` event (`transcript_seq`, `speaker`, `speaker_score`), kept in `conversation.history` like the lines. A null `speaker` is a voice no one enrolled matched; no `speaker` at all means none was identified (under a second of speech, or the previous one still being checked).

## Quiet mode

Quiet mode stops the robot hearing and answering until someone says **"Reachy, disable quiet mode"**. Turn it on with the "Quiet mode" switch in the conversation panel (`quiet.set {enabled}` over `/rpc`; `quiet.get`, and `quiet.changed` pushes), or by asking the robot, which calls the `quiet_mode` tool. Turning it on from the page also cuts off a reply being spoken.

While quiet, the conversation's gateway gets silence instead of the microphone, so nothing said reaches the model's context or the transcript, and nothing is answered. Words still being transcribed from just before are dropped, any reply is cancelled before it plays and its tool calls skipped, and no voice is identified or kept. Greetings, "who is here" notes and idle prompts are held back too. Attention keeps following people and sounds.

To hear the wake phrase, each utterance (local speech detection, at least a second of speech) is sent to the speech recogniser at `IDENTITY_URL` (`POST /v1/audio/transcriptions`, model `Qwen/Qwen3-ASR-1.7B`) and thrown away unless it is the phrase. The name is matched however it is misheard (Richie, Ricci, Ricky, Rechie, Reggie, Vicky…), with or without "Mini", "hey" or "please". When it is heard, or the switch is turned off, the robot says it is back. Without local speech detection the phrase cannot be heard; use the switch.

## Wake word

Wake word mode keeps microphone audio out of the realtime conversation until the robot hears a configured wake word, so Reachy does not answer background chatter. Configure it live in **Settings → Wake word** (`wake.get`, `wake.set`, `wake.wake`, `wake.standby`, `wake.delete_model`, and `wake.changed` pushes over `/rpc`, persisted in `settings.json`) or set starting defaults via `WAKE_WORD_*` environment variables.

- **On-device openWakeWord via ONNX Runtime.** Detection runs locally on CPU using `onnxruntime` (no extra dependencies), downloading and caching openWakeWord's `v0.5.1` feature models (`melspectrogram.onnx`, `embedding_model.onnx`) and the selected wake word `.onnx` model on first use with SHA-256 verification under `HF_HOME/assets`.
- **Built-in and custom `.onnx` models.** Ships with `hey_jarvis`, `alexa`, `hey_mycroft`, and `hey_rhasspy`. Custom openWakeWord-trained `.onnx` files can be uploaded in **Settings → Wake word → Custom openWakeWord models** (`POST /api/wake-word/models?filename=<name>.onnx`) or placed in `<instance_path>/wake_words/`.
- **Standby, pre-roll, and follow-up window.** When enabled, Reachy starts silently in standby (skipping the startup greeting). Attention, idle moves, and sight greetings stay active; proactive replies such as sight greetings open the follow-up window so a greeted person can answer naturally. When the wake word triggers, the last 1.2 s of standby audio is flushed to the conversation so both bare wake calls and single-breath commands work, and the mic stays open until `window_s` seconds of quiet return Reachy to standby. Quiet mode takes precedence over wake word mode.

## Advanced features

Built-in motion content is published as open Hugging Face datasets:

- Emotions: [`pollen-robotics/reachy-mini-emotions-library`](https://huggingface.co/datasets/pollen-robotics/reachy-mini-emotions-library)
- Dances: [`pollen-robotics/reachy-mini-dances-library`](https://huggingface.co/datasets/pollen-robotics/reachy-mini-dances-library)

<details>
<summary>Custom profiles</summary>

Create custom profiles with dedicated instructions and per-profile tool access.

Select and save a startup profile in the UI. The choice is stored in `startup_settings.json`. Before one is saved, `REACHY_MINI_CUSTOM_PROFILE=<name>` can select `profiles/<name>/`; otherwise the app uses `default`.

Every profile directory contains one strict schema-version-1 `profile.md`. TOML metadata is enclosed by `+++`; the remaining Markdown body is the realtime assistant prompt:

```markdown
+++
schema_version = 1
voice = "pip"
greeting = "Greet me warmly in one sentence, in character, and vary the wording each time."
hidden = false
default_tools = [
  "dance",
  "camera",
  "sweep_look",
]
+++

## Identity

You are a concise, friendly robot guide.
```

`schema_version`, `default_tools`, and a non-empty Markdown body are required. `voice`, `greeting`, and `hidden` are optional. Set `hidden = true` to omit a profile from the UI. An empty `default_tools` list is valid and inherits nothing.

`default_tools` is the authored baseline. Tools → Tool access stores overrides in instance-local `profile_toolsets.json` without changing bundled profiles. Restoring defaults removes the override. Active-profile changes reconnect the conversation; other changes apply when selected.

Profile directories are data-only. Python tool implementations belong in `src/reachy_home/tools/`, or in `REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY` for external tools. Each enabled tool ID must resolve to a shared tool, an external tool, or a tool from an installed Hugging Face Space.

See [Creating and adding tools](#creating-and-adding-tools) for the local tool interface and a maintained example.

To manage personalities in the UI:

With `--ui`, Home lists the available profiles and the built-in default:

- Tap a card to apply that personality and start talking.
- Tap "Manage tools" on a saved personality to open its tool access directly.
- Tap "Custom" to create a personality with a name, instructions, and optional greeting. It inherits the default tools, which can be changed under "Manage tools". Managed instances store it at `user_personalities/<name>/profile.md`; standalone runs use `external_content/user_personalities/<name>/profile.md`.

Switching a personality reloads its prompt and effective tools through a quick backend reconnect. Editing `profile.md` directly requires re-selecting the profile or restarting the app.

</details>

<details>
<summary>Locked profile mode</summary>

To create a locked variant of the app that cannot switch profiles, edit `src/reachy_home/config.py` and set the `LOCKED_PROFILE` constant to the desired profile name:
```python
LOCKED_PROFILE: str | None = "mars_rover"  # Lock to this profile
```
When set, the app ignores saved startup settings, `REACHY_MINI_CUSTOM_PROFILE`, and UI selection. The UI marks the profile as locked and disables editing.

</details>

<a id="external-profiles-and-tools"></a>

<details>
<summary>External profiles and tools</summary>

You can extend the app with profiles/tools stored outside the repository defaults.

- Core profiles are under `profiles/`.
- Core tools are under `src/reachy_home/tools/`.

Recommended layout:

```text
external_content/
├── external_profiles/
│   └── my_profile/
│       └── profile.md
├── external_tools/
│   └── my_custom_tool.py
├── user_personalities/
│   └── my_custom_profile/
│       └── profile.md
├── installed_tool_spaces.json
└── profile_toolsets.json
```

Environment variables:

Set these values in your `.env` when you want env-driven external profile/tool selection:

```env
# Optional fallback/manual profile selector:
REACHY_MINI_CUSTOM_PROFILE=my_profile
REACHY_MINI_EXTERNAL_PROFILES_DIRECTORY=./external_content/external_profiles
REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY=./external_content/external_tools
# Optional convenience mode:
# AUTOLOAD_EXTERNAL_TOOLS=1
```

Loading rules:

- Profiles: each directory requires a schema-version-1 `profile.md` with explicit `default_tools`; there is no cross-profile fallback.
- Default mode: enabled IDs must resolve to a shared, external, or installed Tool Space tool.
- Autoload: `AUTOLOAD_EXTERNAL_TOOLS=1` adds every valid `*.py` module from `REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY`.
- Web UI: Tools → Tool access enables external modules per profile; it does not upload or edit Python.
- Separation: profile directories contain data only; external Python belongs in `REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY`.
- Tool names: every loaded class needs a unique `Tool.name`; duplicates fail fast.

</details>

<a id="installing-hugging-face-space-tools"></a>

<details>
<summary>Installing Hugging Face Space tools</summary>

You can install MCP-compatible Hugging Face Spaces as remote tool sources for this app. Private Spaces work too, as long as `HF_TOKEN` is set (or you have run `hf auth login`) for an account that can access them. To publish a new Space, follow [Creating and adding tools](#hugging-face-space-tools).

Tools → Tool Spaces installs or refreshes a global source. Its tools then appear under Tools → Tool access for per-profile selection. Removing a Space removes its tools from every profile. Active-profile changes reconnect the conversation; other changes apply when selected.

The app accepts Hugging Face Spaces exposing the standard `/gradio_api/mcp/` endpoint, and custom MCP servers given by their URL (see below). Installation discovers the source's tools and assigns namespaced local IDs, so do not guess or hard-code those IDs beforehand.

```bash
# install + enable in active profile
reachy-home tool-spaces add <owner/space-name>

# enable in a specific profile
reachy-home tool-spaces add <owner/space-name> --profile NAME

# install without enabling
reachy-home tool-spaces add <owner/space-name> --install-only

# list installed spaces
reachy-home tool-spaces list

# remove an installed space
reachy-home tool-spaces remove owner/space-name
```

A custom MCP server, for example a Home Assistant hub on your network, is installed and refreshed the same way, with its URL in place of the Space name. It is listed and removed by its alias. On the Tools page, typing a URL shows fields for the alias, a token and plain HTTP. On a robot, add servers from the Tools page: the command line writes to `external_content/` in the current folder, which the app started by the daemon does not read.

```bash
reachy-home tool-spaces add https://mcp.example.com/mcp

# name the tool prefix and send a bearer token read from an environment variable
reachy-home tool-spaces add http://homeassistant.local:8123/api/mcp/assist --alias hass --token-env HASS_TOKEN --allow-insecure-http

reachy-home tool-spaces remove hass
```

- The URL must use HTTPS. Plain HTTP is accepted on the local network only: loopback, private or link-local addresses and `.local` names.
- Put secrets in the token, not in the URL. A URL with a user name or password is refused.
- A token entered on the Tools page is saved in the instance `.env` as `MCP_TOKEN_<ALIAS>`. `--token-env` names the environment variable holding the token, for example a line in the instance `.env`. The manifest stores the variable name, never the token. A server whose variable is not set is skipped at startup.
- A token is sent over plain HTTP only with `--allow-insecure-http`, since anyone on the network can then read it.
- A custom server never receives the Hugging Face token.
- For Home Assistant, use `/api/mcp/assist`, which serves only the entities exposed to Assist. By default `/api/mcp` also serves the Home Assistant tool set, which can perform any action and needs an administrator token. Create the token for a non-administrator user, and expose to Assist only entities anyone near the robot may control.

Bundled Pollen Spaces use static specs and are enabled by the default profile. Newly bundled Spaces are added to existing installations without restoring older tools the user removed. The former time and weather Spaces are dropped from existing installations, and profiles that enabled them use the built-in `get_time` and `get_weather` tools instead. Reinstalling either Space is rejected; enable the built-in tool under Tool access. Custom Spaces are validated through the Hugging Face Hub; HF tokens are sent only to private Spaces. Tool metadata is cached in:

- `installed_tool_spaces.json` in the managed app instance directory
- `external_content/installed_tool_spaces.json` in terminal mode

Startup and profile switching read this cache without discovery or MCP probing. Network access occurs only during install, refresh, or remote tool calls. Per-profile access is stored in `profile_toolsets.json` beside the manifest, or under `external_content/` in terminal mode.

Recommended tags for discoverability on Hugging Face:

- `reachy-mini-tool`
- `mcp`

Tags are advisory; installation still requires successful MCP validation.

> [!NOTE]
> Preinstalled Pollen Spaces can be removed like any other (`tool-spaces remove pollen-robotics/reachy-mini-search-tool`). To restore access, reinstall the Space and restore or update the relevant profile under "Tool access".

</details>

<details>
<summary>Multiple robots on the same subnet</summary>

If you run multiple Reachy Mini daemons on the same network, use:

```bash
reachy-home --robot-name <name>
```

`<name>` must match the daemon's `--robot-name` value so the app connects to the correct robot.

</details>

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow and [`AGENTS.md`](AGENTS.md) for coding-agent standards.

## License

Apache 2.0
