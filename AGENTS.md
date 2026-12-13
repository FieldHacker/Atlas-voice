# Atlas room hub rules

## Product priority

1. Reliability
2. Conversational latency
3. Natural voice interaction
4. Maintainability
5. Features

One feature per pull request, each with its own tests.

## Deploying is merging

`update.sh` deploys `origin/main` to a Pi, so on a Pi that runs it, anything
merged to `main` goes live in the room. Work on a branch and open a pull
request. `update.sh` refuses (exit 3) when the Pi's checkout has local work;
never work around that by discarding it.

## Privacy and secrets

- While Atlas is asleep, microphone audio must never leave the Pi. Only the
  short wake pre-roll and the conversation after a wake are sent to OpenAI.
- Never put `OPENAI_API_KEY`, `ATLAS_CORE_TOKEN` or any other credential in
  code, logs, tests or commits.
- Memory and settings live in `~/.config/atlas/` on the device and are never
  committed. Memory must refuse secrets (passwords, passcodes, keys, tokens,
  card and bank numbers); keep the blocked-term list in step with the core server.

## Runtime boundaries

- The Realtime receive loop must never block. Speaker playback and tool calls
  run in their own tasks, so barge-in and transcripts are handled while Atlas
  speaks or a tool works.
- Request a follow-up response only after the response that called the tool
  has finished. Requesting it while another response is active collides with
  that response.
- The conversation opens the audio device only after the wake listener has
  closed it, and closes it before the listener re-opens it.
- `conversation_runtime.py` is the one place that defines what Atlas presents
  to Realtime (tools, instructions, session settings). `duplex_runtime.py` runs
  the conversation with the runtime it is given. Change them directly; do not
  reintroduce startup patches that replace functions on another module.

## The core server contract

The Pi calls `POST {ATLAS_CORE_URL}/tool` with `{"name", "arguments"}` and a
bearer token. Tool names and argument schemas are the ones in
`conversation.py` and `conversation_runtime.py`; change both sides together.

- A `200` reply is the tool's answer, including `{"ok": false}` refusals.
- No reply, `401`/`403`, `5xx` or a non-JSON body means "core unavailable".
  Memory falls back to the local cache and changes are queued for later.
- A tool must fail in isolation: a broken or slow core never stops a basic
  conversation.

## Tests

- Run `PYTHONPATH=. python -m unittest discover -s tests` before every push.
- Tests must never open the real audio device or call OpenAI or the core. Use
  fake streams, a scripted Realtime connection and a local fake core, as the
  existing tests do.
- Add a focused test for every behaviour change. For a bug fix, first show the
  test failing on the old code.
- Update `README.md` when behaviour, configuration or deployment changes.
