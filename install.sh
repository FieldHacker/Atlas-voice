#!/bin/bash
# Installs Atlas on a Raspberry Pi (64-bit Raspberry Pi OS). Run from the repo folder as your normal user:
#   ./install.sh
set -e
DIR=$(cd "$(dirname "$0")" && pwd)
if ! command -v python3 >/dev/null 2>&1; then
  echo "Error: Atlas requires Python 3.12 or newer, but python3 was not found." >&2
  exit 1
fi
if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)'; then
  echo "Error: Atlas requires Python 3.12 or newer (found $(python3 -V 2>&1))." >&2
  exit 1
fi
sudo apt-get update
sudo apt-get install -y python3-venv python3-dev libportaudio2 git
python3 -m venv "$DIR/.venv"
"$DIR/.venv/bin/pip" install -U pip
"$DIR/.venv/bin/pip" install -r "$DIR/requirements.txt"
mkdir -p ~/.config/atlas && chmod 700 ~/.config/atlas
if [ ! -f ~/.config/atlas/atlas.env ]; then
  cp "$DIR/atlas.env.example" ~/.config/atlas/atlas.env
  chmod 600 ~/.config/atlas/atlas.env
  echo "Created ~/.config/atlas/atlas.env: put your OpenAI API key in it."
fi
sed -e "s|@USER@|$USER|g" -e "s|@DIR@|$DIR|g" -e "s|@HOME@|$HOME|g" "$DIR/deploy/atlas-room.service" |
  sudo tee /etc/systemd/system/atlas-room.service >/dev/null
sudo systemctl daemon-reload
echo
echo "Installed. Next:"
echo "  1. Edit ~/.config/atlas/atlas.env (OPENAI_API_KEY, ATLAS_AUDIO_DEVICE)"
echo "  2. sudo systemctl enable --now atlas-room"
echo "  3. journalctl -u atlas-room -f   (then say \"Hey Atlas\")"
