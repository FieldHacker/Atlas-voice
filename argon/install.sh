#!/bin/bash
# Installs or updates the ChatGPT call mode. Run ../install.sh first, then from the repo folder:
#   argon/install.sh
set -e
DIR=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p ~/.config/systemd/user ~/.config/atlas
sed "s|@DIR@|$DIR|g" "$DIR/argon/argon-call.service" > ~/.config/systemd/user/argon-call.service
systemctl --user daemon-reload
# Offline speech recognition for local timers (Vosk, ~40 MB model). Skipped quietly if it fails.
"$DIR/.venv/bin/pip" install -q vosk || echo "vosk not installed: timers are off"
VOSK=~/.local/share/vosk/vosk-model-small-en-us-0.15
if [ ! -d "$VOSK" ]; then
  mkdir -p ~/.local/share/vosk
  curl -fsSL -o /tmp/vosk-model.zip https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip &&
    python3 -c "import zipfile; zipfile.ZipFile('/tmp/vosk-model.zip').extractall('$HOME/.local/share/vosk')" &&
    rm -f /tmp/vosk-model.zip || echo "Vosk model download failed: timers are off"
fi
[ -f ~/.config/atlas/argon.json ] || { echo 'Put {"url": "<your ChatGPT chat link>"} in ~/.config/atlas/argon.json first.'; exit 1; }
if systemctl --user is-active -q argon-call; then systemctl --user restart argon-call; echo "argon-call updated and restarted"; exit 0; fi
"$DIR/.venv/bin/python" "$DIR/argon/argon_call.py" open
"$DIR/.venv/bin/python" "$DIR/argon/argon_call.py" status
