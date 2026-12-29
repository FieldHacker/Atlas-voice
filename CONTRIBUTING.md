# Contributing

Thanks for helping. You don't need a Raspberry Pi, a microphone or an OpenAI key to run the tests.

## Set up (Linux, Python 3.12 or newer)

```bash
git clone https://github.com/FieldHacker/atlas-voice   # or your fork
cd atlas-voice
sudo apt-get install libportaudio2
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
PYTHONPATH=. .venv/bin/python -m unittest discover -s tests
```

## Before you change code

Read [AGENTS.md](AGENTS.md): it has the priorities, the privacy rules and how the audio and Realtime loops must behave. The code map is in the [README](README.md#code-map).

## Pull requests

One change per pull request, with a test. Say whether you tried it on real hardware (which Pi and speakerphone) or only ran the tests. AI-assisted changes are fine if you've run them and say so. Never commit keys, recordings or your own memory files.
