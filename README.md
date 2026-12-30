# Atlas voice

**Build your own room assistant you can interrupt.** Say "Hey Atlas", talk naturally, and talk over it when you've heard enough. The wake word runs on your Pi, so no audio leaves it until you say it.

No Pi? You can still help: the tests need no microphone or API key. See [CONTRIBUTING.md](CONTRIBUTING.md).

A "Hey Atlas" voice assistant for a Raspberry Pi and a USB speakerphone. A local
wake word opens a full-duplex OpenAI Realtime conversation (`gpt-realtime`,
voice `cedar`) with barge-in: talk over it and it stops at once. It also has
timers and clock-time reminders, spoken volume control, short follow-ups across
wakes, and optional hooks for your own server (memory, web search, calendar)
and a local notes index.

While Atlas is asleep, microphone audio never leaves the Pi. Only after a wake
does the conversation stream audio to OpenAI, starting with about 160 ms of
audio from around the wake phrase so the request isn't clipped.

There is also an experimental mode that calls a ChatGPT voice chat instead of
the Realtime API: see [argon/README.md](argon/README.md).

## Setup on a fresh Pi

Tested on a Raspberry Pi 5 (8 GB) with 64-bit Raspberry Pi OS (trixie) and an
EMEET USB speakerphone. A Pi 4 and any USB speakerphone (or a USB mic plus a
speaker) should work.

1. Flash 64-bit Raspberry Pi OS (trixie or newer; the pinned packages need
   Python 3.12+) with Raspberry Pi Imager, turn on SSH, and
   plug in the speakerphone.
2. Get the code and install it:

       git clone https://github.com/FieldHacker/atlas-voice.git ~/atlas-voice
       cd ~/atlas-voice
       ./install.sh

3. Find your audio device with `.venv/bin/python audio/device.py` (it lists
   the devices, then records 5 seconds and plays them back) and put its index
   (or part of its name) in `ATLAS_AUDIO_DEVICE`. To test a specific device,
   run `ATLAS_AUDIO_DEVICE=2 .venv/bin/python audio/device.py` with its
   index. Without a setting, the test uses the system defaults.
4. Put your OpenAI API key in `~/.config/atlas/atlas.env` (made from
   `atlas.env.example`; see Configuration below for everything else).
5. Start it and watch the log:

       sudo systemctl enable --now atlas-room
       journalctl -u atlas-room -f

6. Say "Hey Atlas". The Realtime API is billed per minute of audio on your
   OpenAI account.

Later updates: `./update.sh` (deploys `origin/main`, rolls back if the
service doesn't stay up).

## How a conversation runs

1. `main.py` starts `wakeword/listener.py`. openWakeWord scores 80 ms chunks
   against `models/hey_atlas.onnx`. Meanwhile a Realtime session is opened in
   advance ("warm") so waking doesn't wait on the network.
2. On a wake, the listener closes its mic stream and the conversation opens its
   own mic and speaker streams (audio device 0, mic 16 kHz, speaker 48 kHz).
3. Audio streams to Realtime. Semantic turn detection decides when the user has
   finished. Replies play in 20 ms frames, so speaking over Atlas stops it
   almost at once.
4. Tool calls run off the receive loop, so Atlas keeps listening while a tool
   works. Memory, web search, connected data and calendar go to the optional
   core server through `core_client.py`; timers, volume and the clock run on
   the Pi.
5. After a quiet listen window (8 s, longer after a question, shorter after
   "thanks" or "bye") the conversation ends, a fresh session is warmed, and
   the wake word listens again.

## Code map

| Module | Role |
|---|---|
| `wakeword/listener.py` | Wake word loop, warm-session refresh, background memory sync. |
| `conversation_runtime.py` | Everything Atlas presents to Realtime: settings, the tool list, the instructions, the session configuration, and the warm session. |
| `duplex_runtime.py` | The conversation loop. It reads its settings and audio streams from the runtime module it's given. |
| `conversation.py` | Shared constants, the memory, web, connected-data and clock tools, and the local memory cache. |
| `conversation_behavior.py` | Pure helpers: listen-window choice, adaptive speaker gain, audio levels, transcript ordering. |
| `followup.py` | Keeps the last few turns in memory for a few minutes so a new wake can follow up on them. |
| `volume_control.py` | The spoken volume level (1-10) and how it scales speaker gain. |
| `timers.py` | Countdown timers and clock-time reminders: scheduling, saving across restarts, and the chime. |
| `brain_search.py` | Searches a copy of the Second Brain's passage index on the Pi, for the `search_brain` tool. |
| `brain_inbox.py` | Saves notes the user asks for ("note that...") to a file another machine can collect, for the `note_to_brain` tool. |
| `core_client.py` | Client for the core server, plus the one-time import of the old local memory file. |

`audio/` holds two manual microphone test scripts that the service does not use.

## Configuration

Settings are environment variables for the `atlas-room` service, read from
`~/.config/atlas/atlas.env` (see `deploy/atlas-room.service`).

| Variable | Default | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | (required) | Read by the OpenAI SDK. |
| `ATLAS_AUDIO_DEVICE` | `0` | Sound device index or part of its name, for both mic and speaker. |
| `ATLAS_REALTIME_MODEL` | `gpt-realtime` | OpenAI Realtime model. |
| `ATLAS_VOICE` | `cedar` | Realtime voice. |
| `ATLAS_WAKE_MODEL` | `models/hey_atlas.onnx` | openWakeWord model file. |
| `ATLAS_CORE_URL` | (none) | Optional core server, e.g. `http://<core address>:8766`. Without it, memory falls back to the local cache and other core tools are unavailable. |
| `ATLAS_CORE_TOKEN` | (none) | Bearer token the core server expects. |
| `ATLAS_CORE_CONNECT_TIMEOUT` | `4` | Seconds to reach the core before treating it as offline. |
| `ATLAS_CORE_TIMEOUT` | `50` | Seconds to wait for a tool's answer. Keep it above the core's 45 s `connected_data` limit. |
| `ATLAS_CORE_RETRY_SECONDS` | `30` | After the core gives no response, calls fail fast for this long. |
| `ATLAS_WAKE_THRESHOLD` | `0.18` | Wake score needed; lower is more sensitive. |
| `ATLAS_WAKE_REARM_SECONDS` | `0.25` | Ignore window after the listener (re)starts. |
| `ATLAS_WAKE_HANDOFF_CHUNKS` | `2` | 80 ms chunks of wake audio handed to the conversation. |
| `ATLAS_SEMANTIC_VAD_EAGERNESS` | `medium` | `low`, `medium`, `high` or `auto`. |
| `ATLAS_TRANSCRIPTION_MODEL` | `gpt-transcribe` | Transcribes the user's speech; the listen-window choice uses it. |
| `ATLAS_FOLLOWUP_SECONDS` | `180` | How long after a conversation a new wake still gets its last few turns, so "what about tomorrow?" works. `0` turns it off. Kept in memory only. |
| `ATLAS_FOLLOWUP_MAX_TURNS` | `6` | How many recent turns are carried over. |
| `ATLAS_IDLE_NORMAL_SECONDS` | `8.0` | Listen window after an ordinary reply. |
| `ATLAS_IDLE_QUESTION_SECONDS` | `24.0` | After Atlas asks a question. |
| `ATLAS_IDLE_CONTINUE_SECONDS` | `30.0` | After "wait", "hold on", "one more thing". |
| `ATLAS_IDLE_TERMINAL_SECONDS` | `1.5` | After "that's all", "bye", a short "thanks". |
| `ATLAS_IDLE_BUSY_LIMIT_SECONDS` | `60.0` | Longest a stalled tool or reply can hold a conversation open. |
| `ATLAS_BARGE_IN_ECHO_GUARD_SECONDS` | `0.20` | Mic audio dropped at the start of each reply, against echo. |
| `ATLAS_DEFAULT_OUTPUT_GAIN` | `0.78` | Starting speaker gain. |
| `ATLAS_MIN_OUTPUT_GAIN` / `ATLAS_MAX_OUTPUT_GAIN` | `0.28` / `1.00` | Range for gain that follows how loudly the user speaks. |
| `ATLAS_TIMER_RING_SECONDS` | `15` | How long a finished timer or due reminder rings while Atlas is asleep. Saying "Hey Atlas" stops it sooner. |
| `ATLAS_CLOCK_SYNC_WAIT_SECONDS` | `300` | After a boot, how long to wait for the clock to sync before restoring saved timers anyway. |
| `ATLAS_UPDATE_SETTLE_SECONDS` | `20` | How long `update.sh` watches the service after a deploy. |
| `ATLAS_BRAIN_ARMS` | (none) | Arms of the Second Brain that Atlas may search and speak from, comma-separated (`Builds, Fitness`), or `*` for all. Without it, `search_brain` is not offered. |
| `ATLAS_BRAIN_INDEX` | `~/.config/atlas/brain-index.json` | The Second Brain index that `search_brain` reads. |
| `ATLAS_BRAIN_INBOX` | (off) | `1` offers `note_to_brain`, so Atlas can take notes for the Second Brain when asked. |
| `ATLAS_BRAIN_INBOX_FILE` | `~/.config/atlas/brain-inbox.jsonl` | Where those notes wait to be collected. |

## Timers and reminders

"Set a timer for ten minutes" starts a countdown; "remind me at 3 to call home"
sets a reminder for a clock time in the Pi's local time zone, up to 31 days
ahead. Both run on the Pi, so they work without a core server.

When one is due during a conversation, a chime plays and Atlas mentions it.
While Atlas is asleep it rings for `ATLAS_TIMER_RING_SECONDS`. Atlas can't
speak without a wake, so for a reminder say "Hey Atlas" and it tells you the
message (for up to two hours after it rang). A reminder that came due while the
Pi was off is mentioned at the next wake.

The Pi has no battery-backed clock, so after a boot its time can be wrong until
it syncs over the network. Saved timers are restored only once the clock has
synced (or after `ATLAS_CLOCK_SYNC_WAIT_SECONDS`), and new reminders are refused
until then; duration timers still work.

## Second Brain search

"What did I decide about the wake word?" makes Atlas call `search_brain` with a
few keywords. It searches the passages of a "Second Brain": a personal notes index
(notes and imported ChatGPT chats, each prompt with its answer). Atlas answers from the
best few, with the date each note last changed, and searches again with other
words if they miss.

The search runs on the Pi, over a copy of the index the Second Brain builder
writes with `--index brain-index.json`. It works without a core server. Copy the
file to `~/.config/atlas/brain-index.json` after each Second Brain update; a new
copy is picked up on the next search, with no restart. Without it, Atlas says
it can't search the notes yet.

It is off until you turn it on. Passages Atlas reads go to OpenAI Realtime
with the rest of the conversation, so sharing is
explicit and scoped. `ATLAS_BRAIN_ARMS` in the service's environment lists the
arms Atlas may search and speak from, such as `Builds, School, Fitness`, or `*`
for every arm. Arms left out are never searched or named. Without the setting,
the tool is not offered to Realtime and the index isn't even read. To revoke it,
remove the setting and restart the service.

Ranking is BM25 over passages, with words matched at the start of words, like prefix search. At most two passages come from one
note, and each is cut to about 600 characters around the match. Only those
passages go into the conversation. Anything that looks like a credential (API
keys, tokens, passwords, card and account numbers) is replaced with `[hidden]`
first, and Atlas is told never to read it out.

## Second Brain notes

"Note that the printer needs a new nozzle" or "add to my brain that the lab
is closed Friday" makes Atlas call `note_to_brain`. The note is appended as one
JSON line (an id, the local time with its offset, the text and an optional
title) to `~/.config/atlas/brain-inbox.jsonl`, and Atlas confirms only once the
line is on disk.

Another machine can copy that file over SSH and file each note it hasn't seen
for review, keeping track of the ids it has fetched; the file here is only ever
appended to.

It is off until `ATLAS_BRAIN_INBOX=1` is set in the service's environment, and
it's separate from `ATLAS_BRAIN_ARMS`: taking notes doesn't let Atlas read the
Second Brain. Atlas takes a note only when asked. "Remember that..." about
the user still goes to memory. A note that mentions a password, passcode, key,
token, card or account number, or holds anything `search_brain` would hide, is
refused rather than saved, using the same blocked terms as memory.

## Files on the Pi

All under `~/.config/atlas/`, outside the repo, readable only by the service
user:

- `memory_cache.json`: the local copy of memories. It's searched when the core
  is unreachable, and up to 12 entries go into the session prompt.
- `timers.json`: running timers' and reminders' deadlines (and reminder messages),
  so a restart or deploy doesn't lose them.
- `room_settings.json`: the spoken volume level, kept across restarts.
- `brain-index.json`: the Second Brain index for `search_brain`, copied from
  wherever you build it. It holds the full text of the notes. Never commit it.
- `brain-inbox.jsonl`: notes dictated for the Second Brain, waiting to be
  collected. Never commit it.
- `memory_pending.json`: memory changes made while the core was unreachable.
  They are sent at startup and after each conversation.
- `memory.json` and its `.progress`, `.migrated` and `.legacy` companions: the
  old room-only memory file and the state of its one-time import into the core.
  Entries the core refuses stay only in `memory.json.legacy`.

## Deploying

`update.sh` deploys `origin/main` to the checkout it lives in. It runs
`git reset --hard`, installs `requirements.txt` into `.venv`, restarts
`atlas-room`, and rolls back if the service doesn't stay up for
`ATLAS_UPDATE_SETTLE_SECONDS` without restarts. Exit codes:

| Code | Meaning |
|---|---|
| 0 | Updated, or already current |
| 1 | The update failed (install or health) and the previous version was restored |
| 2 | The rollback failed too; repair by hand |
| 3 | Refused: this checkout has local edits, local commits, or untracked files the update would overwrite |

**Anything merged to `main` reaches the Pi** the next time `update.sh` runs.

## Tests

    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
    PYTHONPATH=. .venv/bin/python -m unittest discover -s tests

The tests never open the audio device or call OpenAI or the core. Some modules
import `sounddevice`, which needs the PortAudio library (`libportaudio2`) even
just to import.

## Known limits

- One device is used for both mic and speaker.
- Without a core server, memory works from the local cache only, and the web
  search, connected data and calendar tools answer that they are unavailable.
- A tool the user has talked over still finishes in the background, because it
  can't be stopped mid-call.
- Atlas is asked to say a short "let me check" before slow core tools, but that
  depends on the model following the prompt; nothing plays a sound if it doesn't.

## The core server (optional)

Memory, web search, connected accounts and calendar are served by a separate
"core" over HTTP, so you can plug in your own. The Pi calls
`POST {ATLAS_CORE_URL}/tool` with JSON `{"name": ..., "arguments": {...}}` and
`Authorization: Bearer {ATLAS_CORE_TOKEN}`, and expects a JSON object back.
Tool names and argument schemas are the ones in `conversation.py` and
`conversation_runtime.py`. See `AGENTS.md` for the error rules and
`tests/test_core_client.py` for examples.

## License

MIT, see [LICENSE](LICENSE).
