# ChatGPT call mode ("Argon", experimental)

An alternative to the Realtime API mode: the wake word starts a ChatGPT voice call with one of your
own ChatGPT chats (the original setup calls a ChatGPT assistant named Argon) on the room
speakerphone. Calls use your ChatGPT plan instead of API credits. It drives your own signed-in
ChatGPT tab in a browser on the Pi, so it breaks if ChatGPT's page changes; treat it as experimental.

"Hey Argon" starts the call (until you train `models/hey_argon.onnx`, the wake word is "Hey Atlas").
"Hey Argon" again ends the call, and so do 3 minutes with nobody talking or 30 minutes in all.

**No pause after the wake word.** Say it all in one breath: "Hey Argon, what's due tomorrow and add
it to my list". From the wake word on, the mic is buffered. `mic_bridge.js`, injected into the chat
page, hands the call a stream that first plays that buffer, then switches to the live mic (with
the browser's echo cancellation). Pauses longer than 160 ms in the buffer are dropped so the call
catches up, and the switch happens at a pause. Turn it off with `"carry_over": false`.

**Ring.** After the wake chime, if you've stopped talking and the call hasn't connected yet, a
soft ring plays until it does (`"ring": false` to turn off).

**Timers, on the Pi.** "Hey Argon, set a timer for ten minutes", "...cancel the timer", "...how
long is left on the timer". Recognized offline by Vosk (`commands.py`); when it hears a timer
request it hangs up the call and handles it, confirming out loud with espeak-ng if installed (a
chime otherwise). A finished timer rings for a minute; "Hey Argon" stops it. Timers survive a
restart (`~/.config/atlas/argon-timers.json`). Without Vosk, everything goes to Argon as before.

OpenAI has no API for dots, so `argon_call.py` keeps Chromium open on Argon's chat in the Pi's
desktop session (no monitor needed) and presses the Call button the way a person would, with real
mouse events over Chrome's local debugging port. If ChatGPT's page changes, run
`argon_call.py buttons` and fix `call_patterns` or `end_patterns` in the settings file.

It replaces the Realtime voice (`atlas-room`) while it runs, because atlas-room holds the speakerphone's mic
directly. The wake word here reads the mic through PipeWire, so Chromium can share it during a call.

## Setup

Needs Raspberry Pi OS with the desktop (it can run headless with autologin), PipeWire and Chromium.
After the main `install.sh`, put `{"url": "<your ChatGPT chat link>"}` in `~/.config/atlas/argon.json`,
run `argon/install.sh`, sign in (below), then switch modes (below). Run
`loginctl enable-linger $USER` once so the user service starts at boot.

## Files on the Pi

- `argon/argon_call.py` (+ `commands.py`, `mic_bridge.js`) in this repo, run by its venv (openwakeword, numpy, websockets, vosk).
- `~/.local/share/vosk/vosk-model-small-en-us-0.15/`: the speech model for timers.
- `~/.config/systemd/user/argon-call.service` (user service).
- `~/.config/atlas/argon.json`: `{"url": "<your ChatGPT chat link>"}` plus any overrides of `DEFAULTS`.
- `~/.config/atlas/argon-browser/`: the browser profile with the ChatGPT sign-in. Never copy it anywhere.

## Switching

Argon mode:

    sudo systemctl disable --now atlas-room
    systemctl --user enable --now argon-call

Back to Realtime:

    systemctl --user disable --now argon-call
    sudo systemctl enable --now atlas-room

While Argon mode is on, `update.sh` restarts atlas-room, which takes the mic back. Switch again
after an update.

## Signing in (once)

From another computer, open a tunnel with `ssh -N -L 9222:127.0.0.1:9222 <user>@<pi-address>`, then
open `chrome://inspect` (or `edge://inspect`). The Pi's ChatGPT tab is listed under Remote Target; "inspect" shows it live and passes
clicks and typing through. Sign in there. The debugging port only listens on the Pi's 127.0.0.1.

Logs: `journalctl --user -u argon-call -f`. Test without the wake word: `argon_call.py call`, then
`argon_call.py end`. State: `argon_call.py status`.
