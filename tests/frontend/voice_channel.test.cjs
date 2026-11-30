const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const html = require('./stand_source.cjs');

function section(start, end) {
  const a = html.indexOf(start);
  const b = html.indexOf(end, a);
  assert.ok(a >= 0 && b > a);
  return html.slice(a, b);
}

test('disconnect discards partial utterance and stale socket cannot affect new connection', async () => {
  let aborts = 0;
  let reconnects = 0;
  class FakeWebSocket {
    static OPEN = 1;
    constructor() { this.readyState = 1; }
    send() {}
    close() {}
  }
  const context = vm.createContext({
    WebSocket: FakeWebSocket, console, setTimeout, clearTimeout, setInterval, clearInterval,
    voice: { ws: null, ready: false, pingTimer: null },
    app: { voiceOut: true, ending: false }, UI_BUILD: 'test',
    WS_OPEN_TIMEOUT_MS: 5000, WS_READY_TIMEOUT_MS: 10000, WS_HEARTBEAT_INTERVAL_MS: 15000,
    heartbeatTick: () => {},
    voiceUrl: () => 'ws://example/ws/call',
    voiceSend: () => true, setChannelLabel: () => {}, refreshLiveView: () => {},
    updateMicButton: () => {}, handleVoiceMessage: () => {}, inCall: () => true, showStatus: () => {},
    abortUtterance: () => { aborts++; }, reconnectVoice: () => { reconnects++; },
  });
  vm.runInContext(section('    function openWsChannel(', '    function handleVoiceMessage('), context);
  const opening = context.openWsChannel('123');
  const ws = context.voice.ws;
  ws.onopen();
  ws.onmessage({ data: JSON.stringify({ t: 'ready', call_id: '1' }) });
  await opening;
  assert.equal(context.voice.ready, true);
  ws.onclose({ code: 1006, reason: '' });
  assert.equal(context.voice.ready, false);
  assert.equal(aborts, 1);
  assert.equal(reconnects, 1);
  const next = { readyState: 1 };
  context.voice.ws = next;
  context.voice.ready = true;
  ws.onclose({ code: 1006, reason: '' });
  assert.equal(context.voice.ws, next);
  assert.equal(context.voice.ready, true);
  assert.equal(aborts, 1);
});

test('audio frames are not buffered or sent while the channel is not ready', () => {
  let converted = 0;
  const context = vm.createContext({
    micListening: () => false,
    floatToInt16: () => { converted++; },
  });
  vm.runInContext(section('    function onAudioFrame(', '    /* =========================================================\n       Композер'), context);
  context.onAudioFrame(new Float32Array(32));
  assert.equal(converted, 0);
});

test('capture opens even while Bluetooth audio context is temporarily suspended', async () => {
  const nodes = [];
  const sizes = [];
  const ctx = {
    state: 'suspended', sampleRate: 8000, destination: {},
    createGain: () => ({ gain: {}, connect() {}, disconnect() {} }),
    createMediaStreamSource: () => ({ connect() {}, disconnect() {} }),
    createScriptProcessor: (size) => {
      sizes.push(size);
      const node = { connect() {}, disconnect() {} };
      nodes.push(node);
      return node;
    },
  };
  const track = { muted: true, readyState: 'live', addEventListener() {} };
  const stream = { getAudioTracks: () => [track] };
  const context = vm.createContext({
    app: { mode: 'asr' }, performance,
    capture: { processor: null, openingPromise: null, ctx: null }, captureEpoch: 0,
    micStream: { stream: null }, ctx, stream,
    micTracksLive: s => s === stream, audioContextUsable: () => true,
    disconnectCaptureNodes: () => {}, ensureAudioContext: async () => ctx,
    acquireMic: async () => stream, tryResumeAudioContext: async () => {},
    captureWanted: () => true, stopCaptureIfIdle: () => {},
    standMic: { keep: false }, renderStandMic: () => {},
    createSharedMeter: () => ({}), updateAsrUi: () => {}, audioDebug: () => {},
    createCaptureProcessor: async (c, size) => ({ node: c.createScriptProcessor(size), kind: 'script' }),
    setTimeout: () => 0, Date, console,
  });
  vm.runInContext(section('    async function ensureCaptureOpen()', '    async function openCallMic(opts)'), context);
  const result = await context.ensureCaptureOpen();
  assert.equal(result.ctx, ctx);
  assert.equal(result.coldOpen, true);
  assert.equal(context.capture.processor, nodes[0]);
  assert.deepEqual(sizes, [512]);
  context.micStream.stream = stream;
  const again = await context.ensureCaptureOpen();
  assert.equal(again.coldOpen, false);
  assert.equal(nodes.length, 1);
  context.capture.processor = null;
  context.micStream.stream = null;
  ctx.sampleRate = 48000;
  await context.ensureCaptureOpen();
  assert.deepEqual(sizes, [512, 2048]);
});

test('cancelled pending microphone request does not block reopening or replace new stream', async () => {
  let resolveOld;
  let resolveNew;
  let opens = 0;
  let stopped = false;
  const oldTrack = { readyState: 'live', stop: () => { stopped = true; } };
  const newTrack = { readyState: 'live', label: 'test', getSettings: () => ({}), addEventListener() {} };
  const oldStream = { getAudioTracks: () => [oldTrack], getTracks: () => [oldTrack] };
  const newStream = { getAudioTracks: () => [newTrack], getTracks: () => [newTrack] };
  const context = vm.createContext({
    captureEpoch: 0, capture: { openingPromise: null },
    micStream: { stream: null, streamPromise: null }, mic: {}, app: {},
    setTimeout, clearTimeout, console, audioDebug: () => {},
    micGetUserMediaWithRetry: () => new Promise(resolve => {
      opens++;
      if (opens === 1) resolveOld = resolve;
      else resolveNew = resolve;
    }),
    micTracksLive: stream => Boolean(stream), renderMicHint: () => {},
    disconnectCaptureNodes: () => {}, releaseMic: () => {},
    updateMicButton: () => {}, updateAsrUi: () => {},
  });
  vm.runInContext(section('    async function acquireMic()', '    function releaseMic()'), context);
  vm.runInContext(section('    function teardownCapture()', '    function stopCaptureIfIdle()'), context);
  const first = context.acquireMic();
  context.teardownCapture();
  const second = context.acquireMic();
  assert.equal(opens, 2);
  resolveNew(newStream);
  assert.equal(await second, newStream);
  resolveOld(oldStream);
  await assert.rejects(first, /захват отменён/);
  assert.equal(stopped, true);
  assert.equal(context.micStream.stream, newStream);
});

test('microphone processing is optional and is enabled by default', () => {
  let stored = 'standard';
  const context = vm.createContext({ localStorage: { getItem: () => stored } });
  vm.runInContext(section('    function micAudioConstraints()', '    async function requestMicPermission()'), context);
  let settings = context.micAudioConstraints();
  assert.equal(settings.echoCancellation, true);
  assert.equal(settings.noiseSuppression, true);
  assert.equal(settings.autoGainControl, true);
  stored = 'raw';
  settings = context.micAudioConstraints();
  assert.equal(settings.channelCount, 1);
  assert.equal(settings.echoCancellation, false);
  assert.equal(settings.noiseSuppression, false);
  assert.equal(settings.autoGainControl, false);
});

test('TTS playback errors are not mistaken for a successful interruption', async () => {
  for (const name of ['AbortError', 'NotSupportedError', 'NotAllowedError']) {
    const context = vm.createContext({
      speechSeq: 1, speaker: {}, console,
      URL: { createObjectURL: () => 'blob:test', revokeObjectURL: () => {} },
      Audio: class { play() { return Promise.reject({ name, message: 'test' }); } removeAttribute() {} load() {} remove() {} },
      document: { body: { appendChild() {} } },
      mediaErrorText: () => '',
    });
    vm.runInContext(section('    function playViaElement(', '    async function playServerAudio('), context);
    const result = await context.playViaElement({}, 'audio/wav');
    assert.equal(result.ok, false, name);
    assert.match(result.reason, new RegExp(name));
    assert.equal(context.speaker.finish, null);
  }
});

test('an explicitly cancelled playback remains interrupted', async () => {
  let rejectPlay;
  const context = vm.createContext({
    speechSeq: 1, speaker: {}, console,
    URL: { createObjectURL: () => 'blob:test', revokeObjectURL: () => {} },
    Audio: class { play() { return new Promise((resolve, reject) => { rejectPlay = reject; }); } removeAttribute() {} load() {} remove() {} },
    document: { body: { appendChild() {} } },
    mediaErrorText: () => '',
  });
  vm.runInContext(section('    function playViaElement(', '    async function playServerAudio('), context);
  const playing = context.playViaElement({}, 'audio/wav');
  context.speechSeq++;
  rejectPlay({ name: 'AbortError', message: 'cancelled' });
  const result = await playing;
  assert.equal(result.ok, true);
  assert.equal(result.interrupted, true);
});

test('call starts microphone immediately in parallel with the voice channel', async () => {
  const actions = [];
  let resolveSocket;
  const context = vm.createContext({
    app: { micEnabled: false },
    voice: { reconnectTimer: null },
    ui: { phoneInput: { value: '+79990000001', focus() {} } },
    micStream: { readyMs: 0 }, performance, clearTimeout, console,
    closePopover: () => {}, abortUtterance: () => {}, closeCallMic: () => {}, stopSpeech: () => {},
    syncPhonePresetsActive: () => {}, clearTranscript: () => {}, startCallTimer: () => {},
    refreshLiveView: () => {}, record: () => {}, addCallStartPending: () => ({}),
    setBusy: () => {}, showStatus: () => {}, warmServer: () => {},
    prepareAudioContextSync: () => actions.push('prepare'),
    unlockAudio: () => actions.push('unlock'),
    openCallMic: ({ allowPrompt }) => {
      assert.equal(allowPrompt, true);
      assert.equal(context.app.micEnabled, true);
      actions.push('microphone');
      return Promise.resolve();
    },
    openWsChannel: () => {
      actions.push('websocket');
      return new Promise(resolve => { resolveSocket = resolve; });
    },
  });
  vm.runInContext(section('    async function startCall()', '    // Завершает звонок'), context);
  const starting = context.startCall();
  assert.deepEqual(actions, ['prepare', 'unlock', 'microphone', 'websocket']);
  resolveSocket();
  await starting;
});

test('a failed voice channel disables the automatically started microphone', async () => {
  let closedWithMicOn = null;
  const context = vm.createContext({
    app: { micEnabled: false }, voice: { reconnectTimer: null },
    ui: { phoneInput: { value: '+79990000001', focus() {} } }, micStream: { readyMs: 0 },
    performance, clearTimeout, console,
    closePopover: () => {}, abortUtterance: () => {},
    closeCallMic: () => { closedWithMicOn = context.app.micEnabled; },
    stopSpeech: () => {}, syncPhonePresetsActive: () => {}, clearTranscript: () => {},
    startCallTimer: () => {}, stopCallTimer: () => {}, refreshLiveView: () => {},
    record: () => {}, addCallStartPending: () => ({}), setBusy: () => {}, showStatus: () => {},
    warmServer: () => {}, prepareAudioContextSync: () => {}, unlockAudio: () => {},
    openCallMic: () => Promise.resolve(), openWsChannel: () => Promise.reject(new Error('offline')),
    closeVoiceChannel: () => {}, resetAudioContext: () => {},
  });
  vm.runInContext(section('    async function startCall()', '    // Завершает звонок'), context);
  await context.startCall();
  assert.equal(context.app.micEnabled, false);
  assert.equal(closedWithMicOn, false);
  assert.equal(context.app.sessionActive, false);
});

test('PCM resampling preserves phase across buffers at common input rates', () => {
  const context = vm.createContext({ Float32Array, Number, Math, Error });
  vm.runInContext(section('    function resample(', '    function percentileOf('), context);
  function convert(samples, from, chunkSize) {
    const state = { total: 0, nextPos: 0, history: null };
    const output = [];
    for (let i = 0; i < samples.length; i += chunkSize) {
      output.push(...context.resample(samples.subarray(i, i + chunkSize), from, 16000, state));
    }
    return output;
  }
  for (const from of [8000, 16000, 44100, 48000]) {
    const samples = Float32Array.from({ length: from }, (_, i) => Math.sin(2 * Math.PI * 1000 * i / from));
    const whole = convert(samples, from, samples.length);
    const chunks = convert(samples, from, 173);
    assert.equal(whole.length, 16000, `rate ${from}`);
    assert.equal(chunks.length, whole.length);
    for (let i = 0; i < whole.length; i++) {
      assert.ok(Number.isFinite(chunks[i]));
      assert.ok(Math.abs(whole[i] - chunks[i]) < 1e-6, `rate ${from}, sample ${i}`);
    }
  }
});

test('resampling attenuates frequencies above the output Nyquist frequency', () => {
  const context = vm.createContext({ Float32Array, Number, Math, Error });
  vm.runInContext(section('    function resample(', '    function percentileOf('), context);
  function amplitude(freq) {
    const samples = Float32Array.from({ length: 48000 }, (_, i) => Math.sin(2 * Math.PI * freq * i / 48000));
    const state = { total: 0, nextPos: 0, history: null };
    const output = context.resample(samples, 48000, 16000, state).subarray(100);
    return Math.sqrt(output.reduce((sum, x) => sum + x * x, 0) / output.length);
  }
  const pass = amplitude(1000), stop = amplitude(11000);
  assert.ok(pass > 0.6 && pass < 0.8, `passband RMS ${pass}`);
  assert.ok(stop / pass < 0.03, `stopband RMS ${stop}`);
});

test('failed or congested audio sends abort the utterance instead of completing a truncated phrase', () => {
  let now = 5000;
  const sent = [];
  const socket = { readyState: 1, bufferedAmount: 0, send(x) { sent.push(x); }, close() {} };
  const ui = { status: { textContent: '' } };
  const context = vm.createContext({
    WebSocket: { OPEN: 1 }, WS_MAX_AUDIO_BUFFER_BYTES: 256 * 1024,
    SAMPLE_RATE: 16000, MIN_AUDIO_SEC: 0.3, MAX_UTTERANCE_MS: 20000,
    voice: { ws: socket }, ui, console,
    performance: { now: () => now }, Date,
    micStream: { streaming: false, sentBytes: 0, voicedMs: 0, preroll: [], prerollBytes: 0, sendBlockedUntil: 0, sendError: '' },
    showStatus: text => { ui.status.textContent = text; }, setVoiceState() {},
    micListening: () => true, floatToInt16: frame => new Int16Array(frame), pushPreroll() {},
  });
  vm.runInContext(section('    function voiceSend(payload)', '    function setVoiceState('), context);
  vm.runInContext(section('    function failAudioSend(', '    /* =========================================================\n       Композер'), context);
  const controls = () => sent.filter(x => typeof x === 'string').map(x => JSON.parse(x).t);
  context.startUtterance();
  context.micStream.lastVoicePerf = 4700;
  context.onAudioFrame(new Int16Array(5000));
  context.endUtterance();
  assert.deepEqual(controls(), ['speech_start', 'utterance_end']);
  const endFrame = JSON.parse(sent.find(x => typeof x === 'string' && JSON.parse(x).t === 'utterance_end'));
  assert.equal(endFrame.latency_id, 1);
  assert.equal(context.voice.latencies.get(1).lastVoice, 4700);
  assert.equal(context.voice.latencies.get(1).endedAt, 5000);
  sent.length = 0;
  now += 2000;
  context.micStream.preroll = [new Int16Array(20)];
  socket.bufferedAmount = 256 * 1024;
  context.startUtterance();
  assert.deepEqual(controls(), ['speech_start', 'abort']);
  assert.equal(context.micStream.streaming, false);
  assert.match(ui.status.textContent, /повторите фразу/);
  sent.length = 0;
  now += 2000;
  socket.bufferedAmount = 0;
  context.startUtterance();
  socket.bufferedAmount = 256 * 1024;
  context.onAudioFrame(new Int16Array(20));
  context.endUtterance();
  assert.deepEqual(controls(), ['speech_start', 'abort']);
});

test('heartbeat detects a confirmed pong server that stops responding and ignores background pauses', () => {
  let now = 0, sends = 0, aborts = 0, reconnects = 0, closes = 0;
  const document = { hidden: false };
  const socket = { abandoned: false, close: () => closes++ };
  const voice = { ws: socket, ready: true, pingTimer: null };
  const context = vm.createContext({
    voice, app: { ending: false }, document, console, clearInterval,
    performance: { now: () => now }, WS_HEARTBEAT_INTERVAL_MS: 15000, WS_HEARTBEAT_TIMEOUT_MS: 60000,
    inCall: () => true, voiceSend: () => { sends++; return true; },
    abortUtterance: () => aborts++, setChannelLabel() {}, showStatus() {}, reconnectVoice: () => reconnects++,
  });
  vm.runInContext(section('    function recoverStalledVoice(', '    function openWsChannel('), context);
  let beat = { supported: false, sentAt: null, lastTick: null };
  for (now = 15000; now <= 150000; now += 15000) context.heartbeatTick(socket, beat);
  assert.equal(reconnects, 0, 'no forced timeout until server has confirmed pong support');
  assert.equal(sends, 10);
  beat.supported = true;
  context.heartbeatTick(socket, beat);
  for (let i = 0; i < 4; i++) { now += 15000; context.heartbeatTick(socket, beat); }
  assert.equal(reconnects, 1);
  assert.equal(closes, 1);
  assert.equal(aborts, 1);
  const next = { abandoned: false, close() {} };
  voice.ws = next;
  voice.ready = true;
  beat = { supported: true, sentAt: null, lastTick: null };
  now = 0;
  context.heartbeatTick(next, beat);
  document.hidden = true;
  now = 15000;
  context.heartbeatTick(next, beat);
  document.hidden = false;
  now = 105000;
  context.heartbeatTick(next, beat);
  assert.equal(reconnects, 1, 'background gap must not cause timeout');
  assert.equal(beat.sentAt, now);
});

test('audio player is attached while playing and removed after completion', async () => {
  let last, revoked = 0;
  class FakeAudio {
    constructor() { last = this; this.isConnected = false; }
    play() { assert.equal(this.isConnected, true); return Promise.resolve(); }
    removeAttribute() {}
    load() {}
    remove() { this.isConnected = false; }
  }
  const context = vm.createContext({
    speechSeq: 1, speaker: {}, console, Audio: FakeAudio,
    URL: { createObjectURL: () => 'blob:test', revokeObjectURL: () => revoked++ },
    document: { body: { appendChild: el => { el.isConnected = true; } } },
    mediaErrorText: () => '',
  });
  vm.runInContext(section('    function playViaElement(', '    async function playServerAudio('), context);
  const result = context.playViaElement({}, 'audio/wav');
  assert.equal(last.isConnected, true);
  last.onended();
  assert.equal((await result).ok, true);
  assert.equal(last.isConnected, false);
  assert.equal(revoked, 1);
});

test('starting a new speech settles the previous speech as interrupted', async () => {
  let begins = 0, ends = 0;
  const speaker = { finish: null };
  const context = vm.createContext({
    speechSeq: 0, speaker, app: { ttsSpeaker: null }, window: {}, console,
    stopSpeechWatchdog() {}, releaseSpeaker() {}, beginSpeaking: () => begins++, endSpeaking: () => ends++,
    playServerAudio: () => new Promise(resolve => { speaker.finish = resolve; }),
    speakWithBrowser: () => { throw new Error('unexpected browser fallback'); },
  });
  vm.runInContext(section('    async function speak(reply, customLabel)', '    /* =========================================================\n       Переключение режимов'), context);
  const old = context.speak({ audio_b64: 'old' });
  const next = context.speak({ audio_b64: 'new' });
  assert.equal((await old).interrupted, true);
  assert.equal(begins, 2);
  assert.equal(ends, 0, 'old speech must not end the new speech');
  speaker.finish({ ok: true });
  assert.equal((await next).ok, true);
  assert.equal(ends, 1);
});

test('late ASR result does not overwrite a newer result', async () => {
  const requests = [], history = [];
  let result = '';
  const asr = { recording: true, pending: false, recognition: null, chunks: [new Int16Array(6000)], resultRevision: 1 };
  const context = vm.createContext({
    asr, SAMPLE_RATE: 16000, MIN_AUDIO_SEC: 0.3, app: { cfg: { asr: 'test' } }, performance, Blob, console,
    stopAsrCapture: () => { asr.recording = false; },
    setAsrResult: text => { result = text; }, addAsrHistory: text => history.push(text),
    api: () => new Promise(resolve => requests.push(resolve)),
  });
  vm.runInContext(section('    async function stopAsrAndSend()', '    function startBrowserAsr()'), context);
  const first = context.stopAsrAndSend();
  asr.resultRevision++;
  asr.recording = true;
  asr.chunks = [new Int16Array(6000)];
  const second = context.stopAsrAndSend();
  requests[1]({ text: 'новый' });
  await second;
  requests[0]({ text: 'старый' });
  await first;
  assert.equal(result, 'новый');
  assert.deepEqual(history, ['новый']);
});

test('TTS stopped while a request is pending does not play its late response', async () => {
  let resolveRequest, plays = 0, status = '';
  const context = vm.createContext({
    speechSeq: 0, ui: { ttsInput: { value: 'тест' }, ttsPlayLabel: { textContent: '' } },
    app: { ttsSpeaker: null },
    unlockAudio() {}, showTtsStatus: text => { status = text; }, stopSpeech() {},
    postJson: body => body, addTtsHistory() {},
    api: () => new Promise(resolve => { resolveRequest = resolve; }),
    speak: () => { plays++; return Promise.resolve({ ok: true }); },
  });
  vm.runInContext(section('    let ttsPlaying = false;', '    function addTtsHistory('), context);
  const pending = context.playTts();
  await context.playTts();
  resolveRequest({ audio_b64: 'late', audio_mime: 'audio/wav' });
  await pending;
  assert.equal(plays, 0);
  assert.equal(status, 'Остановлено');
});

test('starting a new ASR probe invalidates a previous result before requesting microphone access', async () => {
  const asr = { recording: false, pending: false, recognition: null, resultRevision: 4 };
  const context = vm.createContext({
    asr, app: { cfg: { asr: 'cloudru' } }, micSupported: false,
    window: { isSecureContext: true }, setAsrResult() {},
  });
  vm.runInContext(section('    async function startAsr()', '    function stopAsrCapture()'), context);
  await context.startAsr();
  assert.equal(asr.resultRevision, 5);
});

test('text interruption fades playback while sending barge and text immediately', () => {
  const calls = [];
  const context = vm.createContext({
    app: { speaking: true }, voice: { generation: 3, turn: 5 }, speechSeq: 2,
    speaker: { el: null, source: null, quietWavSeq: -1 }, ArrayBuffer, DataView, setTimeout,
    inCall: () => true, composerLocked: () => false,
    speechPlayedMs: () => 1234,
    stopSpeechWatchdog: () => calls.push('watchdog'),
    fadeOutSpeech: ms => calls.push(['fade', ms]),
    endSpeaking: () => { calls.push('ended'); context.app.speaking = false; },
    voiceSend: event => { calls.push(event.t); return true; },
    abortUtterance: () => calls.push('abort'),
    addBubble: () => calls.push('bubble'),
    setVoiceState: state => calls.push(state),
  });
  vm.runInContext(section('    function quietCutDelay(', '    function fadeOutSpeech('), context);
  vm.runInContext(section('    function sendText(text)', '    /* =========================================================\n       Непрерывный захват'), context);
  context.sendText(' привет ');
  assert.deepEqual(calls, ['watchdog', ['fade', 240], 'ended', 'barge', 'abort', 'bubble', 'text', 'thinking']);
  assert.equal(context.voice.generation, 4);
  assert.equal(context.speechSeq, 3);
  calls.length = 0;
  context.sendText('следующая');
  assert.deepEqual(calls, ['abort', 'bubble', 'text', 'thinking']);
});

test('quiet cut uses valid PCM data and rejects malformed or unsupported WAV', () => {
  const context = vm.createContext({ ArrayBuffer, DataView });
  vm.runInContext(section('    function quietCutDelay(', '    function fadeInterruptionAtPause('), context);
  function wav() {
    const rate = 16000, frames = rate, bytes = new ArrayBuffer(44 + frames * 2), v = new DataView(bytes);
    function tag(offset, value) { for (let i = 0; i < 4; i++) v.setUint8(offset + i, value.charCodeAt(i)); }
    tag(0, 'RIFF'); v.setUint32(4, bytes.byteLength - 8, true); tag(8, 'WAVE');
    tag(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
    v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
    tag(36, 'data'); v.setUint32(40, frames * 2, true);
    for (let i = 0; i < frames; i++) v.setInt16(44 + i * 2, (i >= 3200 && i < 4160) ? 0 : 10000, true);
    return bytes;
  }
  const bytes = wav();
  assert.equal(context.quietCutDelay(bytes, 0), 200);
  assert.equal(context.quietCutDelay(bytes, 400), 720);
  // Тишина 30 мс внутри слова недостаточна; берём следующую паузу 70 мс.
  const altered = new DataView(bytes);
  for (let i = 0; i < 16000; i++) {
    const silent = (i >= 3200 && i < 3680) || (i >= 8000 && i < 9120);
    altered.setInt16(44 + i * 2, silent ? 0 : 10000, true);
  }
  assert.equal(context.quietCutDelay(bytes, 0), 500);
  assert.equal(context.quietCutDelay(new ArrayBuffer(10), 0), null);
  new DataView(bytes).setUint16(22, 2, true);
  assert.equal(context.quietCutDelay(bytes, 0), null);
});

test('delayed quiet cut never stops a newer player', () => {
  const timers = [], fades = [];
  const old = { currentTime: 1 };
  const context = vm.createContext({
    speaker: { el: old, source: null, quietWav: {}, quietWavSeq: 5 }, speechSeq: 5,
    quietCutDelay: () => 120, speechPlayedMs: () => 1000,
    stopSpeechWatchdog: () => {}, fadeOutSpeech: ms => fades.push(ms),
    setTimeout: callback => timers.push(callback),
  });
  vm.runInContext(section('    function fadeInterruptionAtPause(', '    function fadeOutSpeech('), context);
  context.fadeInterruptionAtPause(240);
  assert.equal(context.speechSeq, 6);
  assert.equal(timers.length, 1);
  context.speechSeq++;
  context.speaker.el = { currentTime: 0 };
  timers[0]();
  assert.deepEqual(fades, []);
  context.speaker.el = old;
  context.speaker.quietWavSeq = context.speechSeq;
  context.fadeInterruptionAtPause(240);
  timers[1]();
  assert.deepEqual(fades, [80]);
});

test('voice interruption starts listening immediately and leaves delayed audio stop isolated', () => {
  const calls = [], timers = [];
  const old = { currentTime: 1.2 };
  const context = vm.createContext({
    app: { speaking: true }, voice: { generation: 2, turn: 5 }, speechSeq: 7,
    speaker: { el: old, source: null, quietWav: {}, quietWavSeq: 7 },
    micStream: { streaming: false, lastVoiceAt: 0 }, Date,
    quietCutDelay: () => 500, speechPlayedMs: () => 1200,
    stopSpeechWatchdog: () => calls.push('watchdog'),
    fadeOutSpeech: ms => calls.push(['fade', ms]),
    endSpeaking: () => { calls.push('ended'); context.app.speaking = false; },
    voiceSend: event => { calls.push(event.t); return true; },
    record: () => calls.push('record'), setVoiceState: state => calls.push(state),
    startUtterance: () => calls.push('start-audio'),
    setTimeout: (callback, delay) => { timers.push({ callback, delay }); },
  });
  vm.runInContext(section('    function fadeInterruptionAtPause(', '    function fadeOutSpeech('), context);
  vm.runInContext(section('    function softBarge()', '    function voiceUrl()'), context);
  context.softBarge();
  assert.deepEqual(calls, ['watchdog', 'ended', 'barge', 'record', 'listening', 'start-audio']);
  assert.equal(timers[0].delay, 500);
  assert.equal(context.voice.generation, 3);
  timers[0].callback();
  assert.deepEqual(calls.at(-1), ['fade', 80]);
});

test('voice interruption retains 150ms fallback without Cloud.ru WAV', () => {
  const fades = [];
  const context = vm.createContext({
    speaker: { el: null, source: null, quietWavSeq: -1 }, speechSeq: 4,
    speechPlayedMs: () => 100, stopSpeechWatchdog() {},
    fadeOutSpeech: ms => fades.push(ms), setTimeout,
  });
  vm.runInContext(section('    function fadeInterruptionAtPause(', '    function fadeOutSpeech('), context);
  context.fadeInterruptionAtPause(150);
  assert.deepEqual(fades, [150]);
});

test('pipeline displays configured speech and language models', () => {
  const context = vm.createContext({ app: { cfg: {}, ttsSpeaker: 'voice' } });
  vm.runInContext(section('    function formatPipelineLine(', '    function addCallStartPending('), context);
  const line = context.formatPipelineLine({
    dialog: 'cloudru', llm_model: 'example/llm', asr: 'cloudru',
    asr_model: 'example/asr', tts: 'cloudru', tts_model: 'example/tts', crm: 'off',
  });
  assert.match(line, /llm \(настроено\): example\/llm/);
  assert.match(line, /example\/asr/);
  assert.match(line, /example\/tts \(voice\)/);
  assert.doesNotMatch(line, /резерв/);
});


test('bot message metadata shows the configured LLM without a header', () => {
  const context = vm.createContext({
    app: { cfg: { llm_model: 'openai/gpt-oss-120b', tts_model: 'GigaChat/SaluteSpeech' },
           ttsSpeaker: 'Bab-Freespeech', voiceOut: true },
    canBrowserSpeak: () => false,
  });
  vm.runInContext(section('    function describeVoicing(', '    function logTimings('), context);
  assert.equal(context.describeVoicing({ audio_b64: 'data' }),
    'LLM: gpt-oss-120b · озвучено: GigaChat/SaluteSpeech · Bab-Freespeech');
  context.app.voiceOut = false;
  assert.equal(context.describeVoicing({}), 'LLM: gpt-oss-120b · озвучка выключена');
  context.app.cfg.llm_model = '';
  assert.equal(context.describeVoicing({}), 'озвучка выключена');
});

test('stream plays ordered PCM and ignores stale chunks after completion', async () => {
  const nodes = [];
  const logs = [];
  const voice = { latencies: new Map([[42, { lastVoice: 100, endedAt: 350, turn: 7 }]]) };
  const track = { stop() {} };
  const ctx = {
    state: 'running', currentTime: 1,
    createMediaStreamDestination: () => ({ stream: { getTracks: () => [track] }, disconnect() {} }),
    createBuffer: (_, count, rate) => ({ duration: count / rate, getChannelData: () => new Float32Array(count) }),
    createBufferSource: () => { const n = { connect() {}, disconnect() {}, start(at) { this.at = at; }, stop() {} }; nodes.push(n); return n; },
  };
  class Audio { play() { return Promise.resolve(); } pause() {} removeAttribute() {} load() {} remove() {} }
  const context = vm.createContext({
    console: { info: (...args) => logs.push(args.join(' ')), warn() {} },
    Audio, DataView, Uint8Array, performance: { now: () => 1000 }, setTimeout, clearTimeout, voice,
    atob: x => Buffer.from(x, 'base64').toString('binary'),
    document: { body: { appendChild() {} } },
    app: { ttsSpeaker: '' }, speaker: {}, speechSeq: 0,
    stopSpeechWatchdog() {}, releaseSpeaker() {}, beginSpeaking() {}, endSpeaking() {}, showStatus() {},
    ensureAudioContext: async () => ctx,
  });
  vm.runInContext(section('    let activeTtsStream = null;', '    async function speak(reply,'), context);
  const done = context.speakStreaming({ id: 'a', format: 'pcm16', rate: 24000 }, 42);
  context.receiveTtsChunk({ id: 'a', audio: 'AQA=' });
  context.receiveTtsChunk({ id: 'old', audio: 'AgA=' });
  await new Promise(resolve => setImmediate(resolve));
  context.receiveTtsChunk({ id: 'a', audio: 'AgA=' });
  assert.equal(nodes.length, 2);
  assert.ok(nodes[1].at > nodes[0].at);
  assert.match(logs.join('\n'), /запланированное начало аудио: 1000 мс \(ход 7/);
  assert.match(logs.join('\n'), /ожидание VAD: 250 мс/);
  assert.equal(voice.latencies.size, 0);
  context.finishTtsStream({ id: 'a', ok: true });
  context.receiveTtsChunk({ id: 'a', audio: 'AwA=' });
  assert.equal(nodes.length, 2);
  nodes.forEach(node => node.onended());
  assert.equal((await done).ok, true);
});

test('RAG timing console output contains only duration and turn', () => {
  const logs = [];
  const context = vm.createContext({ console: { info: x => logs.push(x) } });
  vm.runInContext(section('    function logRagTiming(', '    function logTimings('), context);
  context.logRagTiming({ name: 'search_knowledge_base', duration_ms: 123, arguments: { query: 'secret' } }, 3);
  context.logRagTiming({ name: 'search_knowledge_base' }, 3);
  context.logRagTiming({ name: 'get_ticket', duration_ms: 200 }, 3);
  assert.deepEqual(logs, ['[rag] поиск в базе знаний: 123 мс (ход 3)']);
});

test('short interruption sends isolated candidate only after short voice and silence', () => {
  const sent = [];
  const timeout = [];
  const voice = { shortBargeEnabled: true, ready: true, ws: {}, turn: 4 };
  const micStream = { preroll: [new Int16Array(8000)] };
  const context = vm.createContext({
    voice, micStream, app: { ending: false, ended: false }, speechSeq: 7,
    Uint8Array, btoa: raw => Buffer.from(raw, 'binary').toString('base64'),
    voiceSend: msg => { sent.push(msg); return true; }, audioDebug() {},
    setTimeout: cb => { timeout.push(cb); },
  });
  vm.runInContext(section('    function trackShortBarge(', '    function pushPreroll('), context);
  context.trackShortBarge(.03, .014, 1000, 43, false);
  context.trackShortBarge(.03, .014, 1043, 43, false);
  context.trackShortBarge(0, .014, 1345, 43, false);
  assert.equal(sent.length, 1);
  assert.equal(sent[0].t, 'short_barge_check');
  assert.equal(sent[0].turn, 4);
  assert.equal(Buffer.from(sent[0].audio, 'base64').length, 16000);
  assert.equal(voice.shortBargePending.seq, 7);
  context.trackShortBarge(.03, .014, 1400, 43, false);
  assert.equal(voice.shortBargePending, null, 'new speech invalidates pending recognition');
  timeout.forEach(fn => fn());
});

test('sustained speech uses regular barge after 1500 ms', () => {
  let interrupts = 0;
  const voice = { shortBargeEnabled: true, ready: true, ws: {}, turn: 0 };
  const micStream = { preroll: [new Int16Array(2400)] };
  const context = vm.createContext({
    voice, micStream, app: { ending: false }, speechSeq: 2, Uint8Array,
    voiceSend() {}, audioDebug() {}, softBarge: () => { interrupts++; },
  });
  vm.runInContext(section('    function trackShortBarge(', '    function pushPreroll('), context);
  for (let i = 0; i < 14; i++) context.trackShortBarge(.03, .014, 1000 + i * 100, 100, false);
  assert.equal(interrupts, 0);
  context.trackShortBarge(.03, .014, 2400, 100, false);
  assert.equal(interrupts, 1);
  assert.equal(micStream.shortCandidate, null);
});

test('short barge fades only after accepted result and server commit', () => {
  const ws = {};
  const voice = { ws, generation: 0, shortBargePending: { id: 'a', seq: 4, ws } };
  const events = [];
  const context = vm.createContext({
    voice, speechSeq: 4, app: { speaking: true, ending: false, ended: false },
    voiceSend: x => { events.push(x.t); return true; }, audioDebug() {}, console,
    inCall: () => true,
    fadeInterruptionAtPause: () => events.push('fade'),
    endSpeaking: () => events.push('end'), record() {}, setVoiceState: () => {},
  });
  vm.runInContext(section('    function handleShortBargeResult(', '    function handleVoiceMessage('), context);
  context.handleShortBargeResult({ id: 'a', accepted: false });
  assert.deepEqual(events, []);
  voice.shortBargePending = { id: 'b', seq: 4, ws };
  context.handleShortBargeResult({ id: 'b', accepted: true });
  assert.deepEqual(events, ['short_barge_commit']);
  context.handleShortBargeCommitted({ id: 'b' });
  assert.deepEqual(events, ['short_barge_commit', 'fade', 'end']);
  assert.equal(voice.generation, 1);
  voice.shortBargePending = { id: 'old', seq: 3, ws, committing: true };
  context.handleShortBargeCommitted({ id: 'old' });
  assert.equal(events.length, 3);
});

function repeatedBargeHarness(enabled) {
  let now = 2000, duckCount = 0, commits = 0, resumes = 0;
  const voice = { shortBargeEnabled: enabled, ready: true };
  const speaker = { el: { paused: false, currentTime: 1 }, ducked: false };
  const micStream = { openedAt: 0, floorAt: 1, echoFloor: .002, cal: [], diagAt: 2000,
    lastLevelAt: 0, lastBargeAt: 0, bargeMs: 0, bargeStrongMs: 0, duckMs: 0 };
  const context = vm.createContext({
    voice, speaker, micStream, speechSeq: 0, app: { speaking: true }, audioCtx: { state: 'running' },
    UI_BUILD: 'test', performance: { now: () => now }, Date: { now: () => now },
    MIC_SETTLE_MS: 450, SOFT_BARGE_CALIB_MS: 600, BARGE_EARLY_THRESHOLD: .025,
    BARGE_MIN_THRESHOLD: .014, BARGE_WEAK_MIN_THRESHOLD: .011, BARGE_ECHO_FACTOR: 2.5,
    BARGE_WEAK_ECHO_FACTOR: 1.5, SOFT_BARGE_HOLD_MS: 200, SOFT_BARGE_HOLD_WEAK_MS: 350,
    BARGE_GAP_MS: 250, BARGE_TAIL_MS: 300, DUCK_EARLY_COMMIT_MS: 250,
    DUCK_COMMIT_FAST_MS: 300, DUCK_COMMIT_MS: 500, DUCK_SILENCE_MS: 350,
    micListening: () => true, audioDebug() {}, trackShortBarge() {}, speechRemainingMs: () => null,
    percentileOf: () => .002,
    duckSpeech: () => { duckCount++; speaker.ducked = true; speaker.duckStartedAt = now; micStream.lastDuckVoiceAt = now; micStream.duckMs = 0; return true; },
    unduckSpeech: () => { resumes++; speaker.ducked = false; micStream.duckMs = 0; micStream.duckCooldownUntil = now + 700; },
    softBarge: () => { commits++; },
  });
  vm.runInContext(section('    function onMicLevel(', '    // Проверяем завершённую вставку ASR до перебивания.'), context);
  return { level(rms, duration) { now += duration; context.onMicLevel(rms, duration); },
    get commits() { return commits; }, get ducks() { return duckCount; },
    get resumes() { return resumes; }, micStream, speaker };
}

test('short-ASR mode delegates voice to ASR detector without immediately ducking', () => {
  const x = repeatedBargeHarness(true);
  for (let i = 0; i < 8; i++) x.level(.03, 100);
  assert.equal(x.ducks, 0);
  assert.equal(x.commits, 0);
});

test('short-ASR off preserves original fast retry', () => {
  const x = repeatedBargeHarness(false);
  x.level(.03, 100); x.level(.03, 100); x.level(0, 400);
  x.level(.03, 100); x.level(.03, 100);
  assert.equal(x.commits, 1);
});

test('short ASR response arriving after playback still commits without fading old audio', () => {
  const ws = {};
  const voice = { ws, generation: 0, shortBargePending: { id: 'a', seq: 4, ws } };
  const events = [];
  const context = vm.createContext({
    voice, speechSeq: 4, app: { speaking: false, ending: false, ended: false },
    inCall: () => true, voiceSend: x => { events.push(x.t); return true; },
    audioDebug() {}, console, fadeInterruptionAtPause: () => events.push('fade'),
    endSpeaking: () => events.push('end'), record() {}, setVoiceState: () => {},
  });
  vm.runInContext(section('    function handleShortBargeResult(', '    function handleVoiceMessage('), context);
  context.handleShortBargeResult({ id: 'a', accepted: true });
  context.handleShortBargeCommitted({ id: 'a' });
  assert.deepEqual(events, ['short_barge_commit']);
});

test('candidate contains the first voice frame and waits for silence', () => {
  const sent = [];
  const voice = { shortBargeEnabled: true, ready: true, ws: {}, turn: 4 };
  const micStream = { preroll: [new Int16Array(800)], prerollBytes: 1600, streaming: false,
    sendBlockedUntil: 0 };
  const context = vm.createContext({
    voice, micStream, app: { speaking: true, ending: false }, speechSeq: 9,
    speaker: { ducked: false }, SAMPLE_RATE: 16000, PREROLL_MS: 650, PREROLL_DUCK_MS: 1500,
    Uint8Array, btoa: raw => Buffer.from(raw, 'binary').toString('base64'),
    voiceSend: msg => { sent.push(msg); return true; }, audioDebug() {}, setTimeout() {},
    performance: { now: () => 0 }, micListening: () => true,
    floatToInt16: frame => frame,
  });
  vm.runInContext(section('    function trackShortBarge(', '    // Если потеряли хотя бы один фрейм'), context);
  vm.runInContext(section('    function onAudioFrame(', '    /* =========================================================\n       Композер'), context);
  const frame = new Int16Array(640); frame.fill(123);
  context.trackShortBarge(.03, .014, 1000, 40, false); context.onAudioFrame(frame);
  context.trackShortBarge(.03, .014, 1040, 40, false); context.onAudioFrame(frame);
  assert.equal(sent.length, 0);
  for (let i = 0; i < 7; i++) {
    context.trackShortBarge(0, .014, 1080 + i * 40, 40, false);
    context.onAudioFrame(new Int16Array(640));
  }
  assert.equal(sent.length, 0);
  context.trackShortBarge(0, .014, 1360, 40, false);
  assert.equal(sent.length, 1);
  const bytes = Buffer.from(sent[0].audio, 'base64');
  assert.equal(bytes.readInt16LE(1600), 123, 'first voice frame survived');
});

test('separate repeated backchannels do not accumulate into long-barge threshold', () => {
  let interrupts = 0;
  const voice = { shortBargeEnabled: true, ready: true, ws: {}, turn: 0 };
  const micStream = { preroll: [new Int16Array(2400)] };
  const context = vm.createContext({
    voice, micStream, app: { ending: false }, speechSeq: 1, Uint8Array,
    voiceSend() { return true; }, audioDebug() {}, softBarge: () => { interrupts++; },
    btoa: x => Buffer.from(x, 'binary').toString('base64'), setTimeout() {},
  });
  vm.runInContext(section('    function trackShortBarge(', '    function pushPreroll('), context);
  let now = 1000;
  for (let phrase = 0; phrase < 4; phrase++) {
    for (let frame = 0; frame < 4; frame++) {
      now += 100; context.trackShortBarge(.03, .014, now, 100, false);
    }
    now += 200; context.trackShortBarge(0, .014, now, 100, false);
  }
  assert.equal(interrupts, 0);
  assert.ok(micStream.shortCandidate);
});

test('deployment menu displays two shortened valid SHAs safely', () => {
  const elements = Object.fromEntries(['stand-sha', 'author-sha'].map(
    name => ['#cfg-' + name, { textContent: '', title: '' }]));
  const app = { cfg: { deployed_revisions: { stand: 'a'.repeat(40), author: 'b'.repeat(40) } } };
  const context = vm.createContext({ app, $: id => elements[id] });
  vm.runInContext(section('      const revisions = app.cfg.deployed_revisions', '      if (ui.cfgUiBuild)'), context);
  assert.equal(elements['#cfg-stand-sha'].textContent, 'aaaaaaa');
  assert.equal(elements['#cfg-author-sha'].title, 'b'.repeat(40));
  app.cfg.deployed_revisions = { stand: '<invalid>' };
  vm.runInContext('(function(){' + section('      const revisions = app.cfg.deployed_revisions', '      if (ui.cfgUiBuild)') + '})()', context);
  assert.equal(elements['#cfg-stand-sha'].textContent, 'неизвестно');
  assert.equal(elements['#cfg-stand-sha'].title, '');
});



test('phone input limits digits on typing and paste without deleting formatting', () => {
  const context = vm.createContext({});
  vm.runInContext(section('    function limitPhoneDigits(', "    ui.phoneInput.addEventListener('input'"), context);
  assert.equal(context.limitPhoneDigits('+7 (999) 000-00-01123'), '+7 (999) 000-00-01');
  assert.equal(context.limitPhoneDigits('+7 (999) 000-00-01'), '+7 (999) 000-00-01');
});

test('invalid caller phone is blocked before a voice session opens', async () => {
  let message = ''; let opened = false;
  const context = vm.createContext({ ui: { phoneInput: { value: '+7123', focus() {} } },
    showStatus: text => { message = text; }, openWsChannel: () => { opened = true; } });
  vm.runInContext(section('    async function startCall()', '    // Завершает звонок'), context);
  await context.startCall();
  assert.equal(opened, false);
  assert.ok(message.includes('10 цифр'));
});
