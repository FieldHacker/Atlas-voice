"""Things said right after "Hey Argon" that the Pi handles itself, without Argon: timers.

"Hey Argon, set a timer for ten minutes" / "cancel the timer" / "how long is left on the timer".
Speech is recognized on the Pi by Vosk (small English model, offline). Without Vosk or its model,
everything goes to Argon as before. Timers are saved, so a service restart doesn't lose them.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
import wave
from pathlib import Path

TIMERS = Path.home() / '.config/atlas/argon-timers.json'
# A partial transcript matching this means the request is for the Pi, not Argon.
LOCAL = re.compile(r'\b(set|start|make|cancel|stop|clear|delete)\b.*\btimers?\b|\btimer for\b|'
                   r'\b(second|minute|hour)s? timer\b|\btimer\b.*\b(left|remaining)\b|\bhow (long|much).*\btimer\b')

ONES = {w: i for i, w in enumerate('zero one two three four five six seven eight nine ten eleven twelve thirteen '
                                     'fourteen fifteen sixteen seventeen eighteen nineteen'.split())}
ONES.update(a=1, an=1)
TENS = {w: 10 * i for i, w in enumerate('_ _ twenty thirty forty fifty sixty seventy eighty ninety'.split()) if i > 1}
UNITS = {'second': 1, 'minute': 60, 'hour': 3600}


def seconds_in(text):
    """'an hour and a half' -> 5400, 'ten minutes' -> 600, '1 minute 30 seconds' -> 90; 0 if none."""
    total, num, last, skip = 0.0, None, 0, -1
    words = text.lower().replace('-', ' ').split()
    for i, w in enumerate(words):
        if i == skip:
            continue
        unit = UNITS.get(w.rstrip('s'))
        if w.isdigit():
            num = (num or 0) + int(w)
        elif w in TENS or w in ONES:
            num = (num or 0) + TENS.get(w, ONES.get(w))
        elif w == 'hundred' and num:
            num *= 100
        elif w == 'half':
            if i + 1 < len(words) and words[i + 1] in ('a', 'an'):   # "half an hour"
                num, skip = 0.5, i + 1
            elif last:                                            # "an hour and a half"
                total += last / 2
                num = None
        elif unit:
            total += (1 if num is None else num) * unit
            num, last = None, unit
        elif w not in ('and', 'for', 'of'):
            num = None
    return int(total)


def spoken(seconds):
    parts = []
    for name, size in (('hour', 3600), ('minute', 60), ('second', 1)):
        n, seconds = divmod(seconds, size)
        if n:
            parts.append(f"{n} {name}{'s' if n != 1 else ''}")
    return ' and '.join(parts) or '0 seconds'


def tone(path, notes, dur=0.12, gap=0.0, vol=0.3, rate=24000):
    """Write a short WAV of the given notes (Hz; 0 is a pause) once, and return its path."""
    path = Path(path)
    if not path.exists():
        import numpy as np
        t = np.arange(int(dur * rate)) / rate
        fade = np.minimum(1, np.minimum(t, t[::-1]) * 80)

        def note(n):
            hz = n if isinstance(n, tuple) else (n,)
            return sum(np.sin(2 * np.pi * f * t) for f in hz) / len(hz) * fade if n else 0 * t

        parts = [np.concatenate([note(n), np.zeros(int(gap * rate))]) for n in notes]
        with wave.open(str(path), 'wb') as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes((np.concatenate(parts) * vol * 32767).astype('<i2').tobytes())
    return str(path)


def play(path):
    try:
        return subprocess.Popen(['pw-play', path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return None


def say(text, log=print):
    """Speak through espeak-ng (or spd-say) if the Pi has one, else just a chime."""
    log(f'say: {text}')
    for cmd in (['espeak-ng', '-s', '165', text], ['spd-say', '-w', text]):
        if shutil.which(cmd[0]):
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
    play(tone(f'/tmp/argon-ok-{os.getuid()}.wav', [660, 880]))


class Loop:
    """Plays a WAV over and over until stopped (or for at most `limit` seconds)."""

    def __init__(self, path, limit=60.0):
        self.path, self.limit, self.stop_at, self.proc = path, limit, 0.0, None
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        end = time.monotonic() + self.limit
        while not self.stop_at and time.monotonic() < end:
            self.proc = play(self.path)
            if not self.proc:
                return
            self.proc.wait()
        self.stop_at = self.stop_at or time.monotonic()

    def stop(self):
        self.stop_at = time.monotonic()
        if self.proc and self.proc.poll() is None:
            self.proc.kill()

    @property
    def on(self):
        return not self.stop_at


class Timers:
    def __init__(self, log=print, ring_s=60.0):
        self.log, self.ring_s, self.alarm = log, ring_s, None
        self.ends = []
        try:
            self.ends = [e for e in json.loads(TIMERS.read_text()) if e > time.time() - 300]
        except (OSError, ValueError):
            pass
        self.bell = tone(f'/tmp/argon-alarm-{os.getuid()}.wav', [(880, 1320), 0, (880, 1320), 0, 0, 0], dur=0.15, vol=0.35)
        threading.Thread(target=self._watch, daemon=True).start()

    def _save(self):
        TIMERS.parent.mkdir(parents=True, exist_ok=True)
        TIMERS.write_text(json.dumps(self.ends))

    def _watch(self):
        while True:
            time.sleep(0.5)
            due = [e for e in self.ends if e <= time.time()]
            if due:
                self.ends = [e for e in self.ends if e > time.time()]
                self._save()
                self.log('timer done: ringing')
                self.alarm = Loop(self.bell, self.ring_s)

    @property
    def ringing(self):
        return bool(self.alarm and self.alarm.on)

    def silence(self):
        if self.alarm:
            self.alarm.stop()

    def handle(self, text):
        """Act on a local request's transcript. Returns what to say."""
        text = text.lower()
        left = sorted(e - time.time() for e in self.ends)
        if re.search(r'\b(cancel|stop|clear|delete)\b', text):
            n = len(self.ends)
            self.ends = []
            self._save()
            return 'Timer cancelled.' if n == 1 else f'{n} timers cancelled.' if n else 'There is no timer running.'
        if re.search(r'\b(left|remaining|how long|how much)\b', text):
            if not left:
                return 'There is no timer running.'
            return ', and '.join(f'{spoken(int(s))} left' for s in left) + '.'
        secs = seconds_in(text)
        if not secs:
            return 'How long? Say, Hey Argon, set a timer for ten minutes.'
        self.ends.append(time.time() + secs)
        self._save()
        return f'Timer set for {spoken(secs)}.'


class Recognizer:
    """Vosk on the audio after the wake word. None-safe: `make` returns None if Vosk isn't installed."""

    @staticmethod
    def make(model_dir, log=print):
        try:
            from vosk import KaldiRecognizer, Model, SetLogLevel
        except ImportError:
            log('no vosk: local commands (timers) are off')
            return None
        if not Path(model_dir).exists():
            log(f'no Vosk model at {model_dir}: local commands (timers) are off')
            return None
        SetLogLevel(-1)
        model = Model(str(model_dir))
        return lambda: Recognizer(KaldiRecognizer(model, 16000))

    def __init__(self, rec):
        self.rec, self.text, self.final = rec, '', False

    def feed(self, data):
        """Returns the transcript so far; sets .final once the speaker paused at the end of a phrase."""
        if self.rec.AcceptWaveform(data):
            self.text = (self.text + ' ' + json.loads(self.rec.Result()).get('text', '')).strip()
            self.final = bool(self.text)
            return self.text
        return (self.text + ' ' + json.loads(self.rec.PartialResult()).get('partial', '')).strip()
