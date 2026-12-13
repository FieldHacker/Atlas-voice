#!/usr/bin/env python3
"""Hey Argon -> a ChatGPT voice call with Argon, on the room speakerphone.

Runs on the Atlas Pi as the user service `argon-call`, in place of atlas-room (only one of them can
own the wake word). It keeps Chromium open on Argon's chat in the Pi's desktop session (no monitor
needed) and, on "Hey Argon", presses Argon's Call button the way a person would. "Hey Argon" during
a call presses End, and so does a long silence or the call time limit.

Settings: ~/.config/atlas/argon.json, merged over DEFAULTS below. Only "url" (Argon's chat link) is
required. Run with atlas-room's venv, which has openwakeword, numpy and websockets:
  argon_call.py            the service
  argon_call.py open       start the browser on Argon's chat (to sign in once)
  argon_call.py call|end   press Call or End once, to test without the wake word
  argon_call.py buttons    list the page's buttons, to fix call_patterns or end_patterns
  argon_call.py status     browser, page, sign-in and call state

The browser's debugging port listens on 127.0.0.1 only. To sign in from the PC, tunnel it
(ssh -N -L 9222:127.0.0.1:9222 atlas) and open edge://inspect: the Pi's tab is listed under Remote
Target, and "inspect" shows the page live and passes your clicks and typing through.
"""
from __future__ import annotations

import base64
import json
import os
import queue
import subprocess
import sys
import time
import urllib.request
import threading
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import commands  # noqa: E402

BRIDGE = (Path(__file__).resolve().parent / 'mic_bridge.js').read_text()

HOME = Path.home()
CONFIG = HOME / '.config/atlas/argon.json'
CHROME_LOG = HOME / '.cache/atlas/argon-chromium.log'
DEFAULTS = {
    'url': '',
    'chromium': '/usr/bin/chromium',
    'profile': str(HOME / '.config/atlas/argon-browser'),
    'port': 9222,
    'wake_model': str(Path(__file__).resolve().parent.parent / 'models/hey_argon.onnx'),  # falls back to hey_atlas.onnx
    'wake_threshold': 0.18,
    # Matched in order against each visible button's aria-label, title or text (case-insensitive).
    'call_patterns': [r'^(start )?(a )?(voice )?call( argon)?$', r'^call\b', r'start voice', r'voice mode'],
    'end_patterns': [r'^end( the)?( voice)?( call)?$', r'hang ?up', r'leave call', r'end voice', r'stop voice'],
    'silence_hangup_s': 180,   # end a call after this long with nobody talking in the room
    'speech_rms': 500,         # mic level (int16 RMS) that counts as someone talking
    'max_call_min': 30,
    'chime': True,
    'carry_over': True,        # play what was said right after the wake word into the call (no pause)
    'ring': True,              # soft ring while the call connects, once nobody is talking
    'connect_timeout_s': 15,
    'vosk_model': str(HOME / '.local/share/vosk/vosk-model-small-en-us-0.15'),   # for local timers
    'timer_ring_s': 60,
    'extra_args': [],          # more Chromium flags, if ever needed
}
RATE, CHUNK = 16000, 1280      # openWakeWord takes 16 kHz audio in 80 ms chunks
SIGN_IN = ('Sign in once from another computer: run  ssh -N -L 9222:127.0.0.1:9222 <user>@<pi-address>  and open '
           'chrome://inspect (or edge://inspect). Under Remote Target, click "inspect" on the ChatGPT tab and sign in '
           'through the live view.')

# Finds the first visible button matching one of the patterns (or, with no patterns, lists all names).
FIND = r'''(pats => {
  const res = pats.map(p => new RegExp(p, 'i'));
  const els = [...document.querySelectorAll('button,[role="button"]')];
  const name = el => (el.getAttribute('aria-label') || el.getAttribute('title') || el.innerText || '').trim().replace(/\s+/g, ' ');
  const shown = el => { const r = el.getBoundingClientRect(), s = getComputedStyle(el);
    return r.width > 1 && r.height > 1 && s.visibility !== 'hidden' && s.display !== 'none' && !el.disabled; };
  if (!res.length) return els.filter(shown).map(name).filter(Boolean);
  for (const re of res) for (const el of els) {
    const n = name(el);
    if (n && re.test(n) && shown(el)) {
      el.scrollIntoView({block: 'center'});
      const r = el.getBoundingClientRect();
      return {name: n, x: r.left + r.width / 2, y: r.top + r.height / 2};
    }
  }
  return null;
})(%s)'''


def log(msg):
    print(time.strftime('%H:%M:%S'), msg, flush=True)


def load_config():
    cfg = dict(DEFAULTS)
    if CONFIG.exists():
        cfg.update(json.loads(CONFIG.read_text()))
    return cfg


class Tab:
    """One Chrome DevTools Protocol connection, to a page or to the browser."""

    def __init__(self, ws_url):
        from websockets.sync.client import connect
        self.ws = connect(ws_url, max_size=None, open_timeout=5)
        self.n = 0

    def send(self, method, timeout=10.0, **params):
        self.n += 1
        self.ws.send(json.dumps({'id': self.n, 'method': method, 'params': params}))
        end = time.monotonic() + timeout
        while True:
            msg = json.loads(self.ws.recv(timeout=max(0.1, end - time.monotonic())))
            if msg.get('id') == self.n:
                if 'error' in msg:
                    raise RuntimeError(f"{method}: {msg['error'].get('message')}")
                return msg.get('result', {})

    def eval(self, js):
        result = self.send('Runtime.evaluate', expression=js, returnByValue=True, awaitPromise=True)
        return result.get('result', {}).get('value')

    def find(self, patterns):
        return self.eval(FIND % json.dumps(patterns))

    def click(self, x, y):
        # Real input events, the same as a mouse click, so the page treats it as the user's own.
        self.send('Input.dispatchMouseEvent', type='mouseMoved', x=x, y=y)
        for kind in ('mousePressed', 'mouseReleased'):
            self.send('Input.dispatchMouseEvent', type=kind, x=x, y=y, button='left', clickCount=1)

    def close(self):
        self.ws.close()


def desktop(env):
    """Point env at the Pi's desktop session (labwc on Wayland, no monitor needed); returns Chromium's flags.

    The socket name is taken from a running desktop program's environment, since it isn't always wayland-0."""
    uid = os.getuid()
    for _ in range(60):   # at boot, wait for the desktop session
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit() or int(proc.name) == os.getpid():
                continue
            try:
                if proc.stat().st_uid != uid:
                    continue
                pairs = (proc / 'environ').read_bytes().decode(errors='replace').split('\0')
            except OSError:
                continue
            penv = dict(kv.split('=', 1) for kv in pairs if '=' in kv)
            runtime, display = penv.get('XDG_RUNTIME_DIR', f'/run/user/{uid}'), penv.get('WAYLAND_DISPLAY')
            if display and Path(runtime, display).exists():
                env.update(XDG_RUNTIME_DIR=runtime, WAYLAND_DISPLAY=display)
                if penv.get('DBUS_SESSION_BUS_ADDRESS'):
                    env['DBUS_SESSION_BUS_ADDRESS'] = penv['DBUS_SESSION_BUS_ADDRESS']
                return ['--ozone-platform=wayland']
        runtime = env.setdefault('XDG_RUNTIME_DIR', f'/run/user/{uid}')
        sockets = sorted(p.name for p in Path(runtime).glob('wayland-*') if not p.name.endswith('.lock'))
        if sockets:
            env['WAYLAND_DISPLAY'] = sockets[0]
            return ['--ozone-platform=wayland']
        if Path('/tmp/.X11-unix/X0').exists():
            env.setdefault('DISPLAY', ':0')
            return ['--ozone-platform=x11']
        time.sleep(1)
    raise RuntimeError('no desktop session found (no Wayland socket and no X display)')


class Browser:
    def __init__(self, cfg):
        self.cfg = cfg
        self.base = f"http://127.0.0.1:{cfg['port']}"

    def _json(self, path, method='GET'):
        req = urllib.request.Request(self.base + path, method=method)
        with urllib.request.urlopen(req, timeout=3) as resp:
            return json.loads(resp.read() or b'null')

    def up(self):
        try:
            return self._json('/json/version')
        except (OSError, ValueError):
            return None

    def start(self):
        if self.up():
            return
        env = dict(os.environ)
        flags = [] if any(a.startswith('--headless') for a in self.cfg['extra_args']) else desktop(env)
        Path(self.cfg['profile']).mkdir(parents=True, exist_ok=True)
        args = [self.cfg['chromium'], f"--user-data-dir={self.cfg['profile']}", *flags,
                f"--remote-debugging-port={self.cfg['port']}", '--remote-debugging-address=127.0.0.1',
                '--autoplay-policy=no-user-gesture-required',
                '--disable-backgrounding-occluded-windows', '--disable-renderer-backgrounding',
                '--password-store=basic', '--no-first-run', '--no-default-browser-check',
                '--disable-session-crashed-bubble', '--noerrdialogs', '--start-maximized',
                *self.cfg['extra_args'], self.cfg['url']]
        CHROME_LOG.parent.mkdir(parents=True, exist_ok=True)
        log(f"starting Chromium ({' '.join(flags) or 'headless'}, log {CHROME_LOG})")
        with open(CHROME_LOG, 'ab') as out:
            subprocess.Popen(args, env=env, stdout=out, stderr=out, start_new_session=True)
        for _ in range(60):
            if self.up():
                break
            time.sleep(0.5)
        else:
            raise RuntimeError(f'Chromium did not start; see {CHROME_LOG}')
        browser = Tab(self.up()['webSocketDebuggerUrl'])
        try:   # let chatgpt.com use the microphone without asking
            browser.send('Browser.grantPermissions', origin='https://chatgpt.com', permissions=['audioCapture'])
        finally:
            browser.close()

    def tab(self):
        """Argon's chat, opened (and the browser started) if needed."""
        self.start()
        url = self.cfg['url']
        key = url.split('/dots/')[-1].split('~')[0] if '/dots/' in url else url
        pages = [t for t in self._json('/json/list') if t.get('type') == 'page']
        page = next((t for t in pages if key in t.get('url', '')), None)
        if page:
            return Tab(page['webSocketDebuggerUrl'])
        if pages:
            tab = Tab(pages[0]['webSocketDebuggerUrl'])
            tab.send('Page.navigate', url=url)
        else:
            tab = Tab(self._json('/json/new?' + url, method='PUT')['webSocketDebuggerUrl'])
        for _ in range(40):   # wait for the page to load
            time.sleep(0.25)
            if tab.eval('document.readyState') == 'complete':
                break
        return tab

    def press(self, which, wait=6.0, tab=None):
        """Click the Call or End button. Returns the button's name, or None if it never showed up."""
        own = tab is None
        tab = tab or self.tab()
        try:
            tab.send('Page.bringToFront')
            end = time.monotonic() + wait
            while True:
                hit = tab.find(self.cfg[f'{which}_patterns'])
                if hit:
                    tab.click(hit['x'], hit['y'])
                    return hit['name']
                if time.monotonic() > end:
                    return None
                time.sleep(0.25)
        finally:
            if own:
                tab.close()

    def showing(self, which):
        tab = self.tab()
        try:
            return bool(tab.find(self.cfg[f'{which}_patterns']))
        finally:
            tab.close()


def chime(ok=True):
    """Two short rising notes (or falling ones when something failed), through PipeWire."""
    path = Path(f"/tmp/argon-chime-{'ok' if ok else 'fail'}-{os.getuid()}.wav")
    if not path.exists():
        import numpy as np
        notes = (660, 880) if ok else (440, 330)
        t = np.arange(int(0.09 * 24000)) / 24000
        fade = np.minimum(1, np.minimum(t, t[::-1]) * 60)
        tone = np.concatenate([np.sin(2 * np.pi * f * t) * fade for f in notes]) * 0.3
        with wave.open(str(path), 'wb') as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes((tone * 32767).astype('<i2').tobytes())
    try:
        subprocess.Popen(['pw-play', str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as exc:
        log(f'chime: {exc}')


def attempt(what, fn, *args, **kwargs):
    """Run a browser step; on failure log it and return None, so the wake word keeps listening."""
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        log(f'{what} failed: {exc}')
        return None


RING = commands.tone(f'/tmp/argon-ring-{os.getuid()}.wav', [(440, 480), (440, 480), 0, 0, 0, 0], dur=0.35, gap=0.15, vol=0.12)


def mic(out):
    """Room audio in 80 ms chunks into the queue `out`, read through PipeWire so the browser can use the
    mic at the same time. Runs in its own thread, so nothing is lost while the main loop waits on the
    browser. Puts None if pw-record stops."""
    proc = subprocess.Popen(['pw-record', '--rate', str(RATE), '--channels', '1', '--format', 's16', '-'],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        while True:
            data = proc.stdout.read(CHUNK * 2)
            if len(data) < CHUNK * 2:
                log(f"pw-record stopped: {proc.stderr.read().decode(errors='replace').strip()[:200]}")
                break
            out.put(data)
    finally:
        proc.kill()
        out.put(None)


class Handoff:
    """From the wake word until the call has the live mic. Buffers what's said after "Hey Argon",
    plays it into the call as soon as the page opens the mic (mic_bridge.js), dropping pauses to
    catch up, then hands the call the live mic. Rings softly while waiting, once nobody is talking."""

    def __init__(self, cfg, browser):
        self.cfg, self.browser = cfg, browser
        self.tab, self.ring, self.pending = None, None, []
        self.begun, self.next_poll, self.t0 = time.monotonic(), 0.0, None
        self.sent, self.quiet, self.run = 0.0, 0, 0

    def call(self):
        self.tab = self.browser.tab()
        if self.cfg['carry_over']:
            self.tab.eval(BRIDGE)
            self.tab.eval('window.__argon && (window.__argon.ready = false, window.__argon.armed = true)')
        return self.browser.press('call', tab=self.tab)

    def connected(self):
        if self.cfg['carry_over']:
            return self.tab.eval('!!(window.__argon && window.__argon.ready)')
        return bool(self.tab.find(self.cfg['end_patterns']))

    def feed(self, data, loud):
        """Takes each mic chunk. Returns True once finished (the call has the live mic, or gave up)."""
        now = time.monotonic()
        if self.ring and self.ring.on:
            loud = False   # the ring itself, not speech
        self.quiet = 0 if loud else self.quiet + 1
        self.pending.append((data, loud))
        if self.t0 is None:
            if self.cfg['ring'] and not self.ring and self.quiet >= 8:
                self.ring = commands.Loop(RING, self.cfg['connect_timeout_s'])
            if now < self.next_poll:
                return False
            self.next_poll = now + 0.2
            if not self.connected():
                if now - self.begun > self.cfg['connect_timeout_s']:
                    log('the call never opened the mic: what was said before it connected is lost')
                    return self.close()
                return False
            self.t0 = now
            if self.ring:
                self.ring.stop()
            if not self.cfg['carry_over']:
                return self.close()
        out = []
        for chunk, was_loud in self.pending:
            self.run = 0 if was_loud else self.run + 1
            if self.run > 2 and self.sent - (now - self.t0) > 0.1:
                continue   # behind: drop pauses longer than 160 ms
            out.append(chunk)
            self.sent += CHUNK / RATE
        self.pending = []
        if out:
            self.tab.eval(f"window.__argon.push('{base64.b64encode(b''.join(out)).decode()}')")
        behind = self.sent - (now - self.t0)
        if behind <= 0.12 or (behind < 0.6 and self.quiet >= 3) or now - self.t0 > 30:
            self.tab.eval('window.__argon.goLive()')
            log(f'carried {self.sent:.1f}s into the call ({now - self.begun:.1f}s after the wake word); live mic now')
            return self.close()
        return False

    def close(self):
        if self.ring:
            self.ring.stop()
        if self.tab:
            attempt('closing the page connection', self.tab.close)
        return True


def run(cfg):
    import numpy as np
    from openwakeword.model import Model

    wake = Path(cfg['wake_model'])
    if not wake.exists():   # until hey_argon.onnx is trained, keep the old "Hey Atlas" model
        wake = wake.with_name('hey_atlas.onnx')
    model = Model(wakeword_model_paths=[str(wake)])
    key = wake.stem
    browser = Browser(cfg)
    browser.tab().close()   # open Argon's chat now, so a wake only has to press Call
    timers = commands.Timers(log, cfg['timer_ring_s'])
    recognizer = commands.Recognizer.make(cfg['vosk_model'], log)
    chunks = queue.Queue()
    threading.Thread(target=mic, args=(chunks,), daemon=True).start()
    in_call, started, last_voice, next_check, ignore_until = False, 0.0, 0.0, 0.0, 0.0
    handoff = listen = None
    woke, local = 0.0, False
    log("listening for 'Hey Argon'")
    while (data := chunks.get()) is not None:
        audio = np.frombuffer(data, dtype=np.int16)
        now = time.monotonic()
        score = float(model.predict(audio).get(key, 0.0))
        loud = float(np.sqrt(np.mean(audio.astype(np.float32) ** 2))) > cfg['speech_rms']
        if listen:   # is the request after the wake word one the Pi handles itself?
            text = listen.feed(data)
            if not local and commands.LOCAL.search(text):
                local = True
                log(f'local request ("{text}"): not calling Argon')
                if handoff:
                    handoff.close()
                    handoff = None
                if in_call:
                    attempt('hanging up', browser.press, 'end', wait=2)
                    in_call = False
            if local and (listen.final or now - woke > 10):
                reply = timers.handle(text)
                threading.Thread(target=commands.say, args=(reply, log), daemon=True).start()
                listen, local = None, False
            elif not local and now - woke > 6:
                listen = None
        if handoff and handoff.feed(data, loud):
            handoff = None
        if in_call:
            if loud:
                last_voice = now
            reason = ('nobody talking' if now - last_voice > cfg['silence_hangup_s'] else
                      'time limit' if now - started > cfg['max_call_min'] * 60 else None)
            if reason:
                log(f'ending the call ({reason})')
                attempt('hanging up', browser.press, 'end', wait=2)
                in_call = False
                continue
            if now >= next_check and not handoff:
                next_check = now + 2
                if not attempt('checking the call', browser.showing, 'end'):
                    log('call ended')
                    in_call = False
        if score < cfg['wake_threshold'] or now < ignore_until:
            continue
        ignore_until = now + 2.0
        if timers.ringing:
            log('Hey Argon: timer alarm off')
            timers.silence()
            continue
        if in_call:
            log('Hey Argon during the call: hanging up')
            if cfg['chime']:
                chime()
            if handoff:
                handoff.close()
                handoff = None
            attempt('hanging up', browser.press, 'end', wait=2)
            in_call = False
            continue
        log(f'Hey Argon ({score:.2f}): calling Argon')
        if cfg['chime']:
            chime()
        woke, local = now, False
        listen = recognizer() if recognizer else None
        handoff = Handoff(cfg, browser)
        name = attempt('calling', handoff.call)
        if name:
            log(f'pressed "{name}" {time.monotonic() - now:.1f}s after the wake word')
            in_call, started, last_voice, next_check = True, now, now, now + 5
        else:
            log('no Call button found (signed out, or ChatGPT changed: run "argon_call.py buttons")')
            handoff.close()
            handoff = None
            chime(ok=False)
    raise RuntimeError('microphone stopped')


def status(cfg):
    browser = Browser(cfg)
    version = browser.up()
    print('browser:', version['Browser'] if version else 'not running')
    if not version:
        return
    tab = browser.tab()
    try:
        page = None
        for _ in range(5):   # the page may still be loading or redirecting
            try:
                page = tab.eval("({url: location.href, title: document.title, signedOut: /\\/auth\\/|log-?in/i.test(location.pathname)"
                                " || [...document.querySelectorAll('button,a')].some(e => /^(log in|sign up)$/i.test((e.innerText || '').trim()))})")
            except RuntimeError:
                page = None
            if page:
                break
            time.sleep(1)
        if not page:
            print('page: not answering')
            return
        print('page:', page['url'], '|', page['title'])
        print('signed in:', 'no' if page['signedOut'] else 'looks like it')
        print('call button:', tab.find(cfg['call_patterns']) or 'not found')
        print('in a call:', bool(tab.find(cfg['end_patterns'])))
    finally:
        tab.close()


def main(argv):
    cfg = load_config()
    if not cfg['url']:
        sys.exit(f'Put Argon\'s chat link in {CONFIG}, like {{"url": "https://chatgpt.com/dots/..."}}')
    cmd = argv[1] if len(argv) > 1 else 'run'
    if cmd == 'run':
        run(cfg)
    elif cmd == 'open':
        Browser(cfg).tab().close()
        print(SIGN_IN)
    elif cmd in ('call', 'end'):
        print(Browser(cfg).press(cmd) or f'no {cmd} button found')
    elif cmd == 'buttons':
        tab = Browser(cfg).tab()
        print('\n'.join(tab.find([]) or []))
        tab.close()
    elif cmd == 'status':
        status(cfg)
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    main(sys.argv)
