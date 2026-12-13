// Injected into Argon's chat by argon_call.py. When armed, the next microphone request the page makes
// (pressing Call) gets a stream that first plays what the user said right after "Hey Argon" (pushed in by
// argon_call.py as 16 kHz PCM), then switches to the live microphone. So they never have to pause after
// the wake word. Unarmed, the page gets the real microphone untouched.
(() => {
  if (window.__argon || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return;
  const md = navigator.mediaDevices;
  const realGUM = md.getUserMedia.bind(md);
  const A = window.__argon = {armed: false, ready: false, live: false, pushed: 0};
  md.getUserMedia = async (constraints) => {
    const real = await realGUM(constraints);
    if (!A.armed || !constraints || !constraints.audio || !real.getAudioTracks().length) return real;
    A.armed = false;
    const ctx = new AudioContext();
    ctx.resume();
    const dest = ctx.createMediaStreamDestination();
    // The live mic keeps the browser's own echo cancellation, applied at capture.
    const live = ctx.createGain();
    live.gain.value = 0;
    ctx.createMediaStreamSource(new MediaStream(real.getAudioTracks())).connect(live).connect(dest);
    let at = 0;   // when the next pushed clip starts, on ctx's clock
    A.push = (b64) => {
      const bytes = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
      const pcm = new Int16Array(bytes.buffer, 0, bytes.length >> 1);
      if (!pcm.length || A.live) return;
      const buf = ctx.createBuffer(1, pcm.length, 16000);
      const ch = buf.getChannelData(0);
      for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768;
      const node = ctx.createBufferSource();
      node.buffer = buf;
      node.connect(dest);
      at = Math.max(at, ctx.currentTime + 0.03);
      node.start(at);
      at += buf.duration;
      A.pushed += buf.duration;
    };
    // Fade the live mic in once the pushed clips have played out.
    A.goLive = () => {
      const t = Math.max(at, ctx.currentTime);
      live.gain.setValueAtTime(0, t);
      live.gain.linearRampToValueAtTime(1, t + 0.05);
      A.live = true;
    };
    A.lag = () => Math.max(0, at - ctx.currentTime);
    const track = dest.stream.getAudioTracks()[0];
    const stop = track.stop.bind(track);
    track.stop = () => { stop(); real.getTracks().forEach(t => t.stop()); ctx.close(); A.ready = A.live = false; };
    A.ready = true;
    return new MediaStream([track, ...real.getVideoTracks()]);
  };
})();
