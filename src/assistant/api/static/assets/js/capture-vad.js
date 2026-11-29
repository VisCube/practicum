'use strict';

    /* =========================================================
       Непрерывный захват микрофона + VAD + мягкое перебивание

       Микрофон либо включён (и VAD сам нарезает реплики по паузе),
       либо полностью выключен кнопкой.
       ========================================================= */
    const SAMPLE_RATE = 16000;
    const THRESHOLD_SPEECH = 0.008;
    const FLOOR_MAX = 0.012;
    const MIN_SPEECH_MS = 150;
    const PREROLL_MS = 650;
    const PREROLL_DUCK_MS = 1500;
    const MIN_AUDIO_SEC = 0.3;
    const MAX_UTTERANCE_MS = 20000;

    const SOFT_BARGE_CALIB_MS = 600;
    // В первые 600 мс учитываем только достаточно сильный сигнал;
    // обычный порог во время калибровки увеличил бы риск реакции на эхо.
    const BARGE_EARLY_THRESHOLD = 0.025;
    const DUCK_EARLY_COMMIT_MS = 250;
    const MIC_SETTLE_MS = 450;
    const SOFT_BARGE_HOLD_MS = 200;
    const SOFT_BARGE_HOLD_WEAK_MS = 350;
    const BARGE_MIN_THRESHOLD = 0.014;
    const BARGE_WEAK_MIN_THRESHOLD = 0.011;
    const BARGE_ECHO_FACTOR = 2.5;
    const BARGE_WEAK_ECHO_FACTOR = 1.5;

    const DUCK_LEVEL = 0.22;
    const DUCK_FADE_MS = 100;
    const DUCK_COMMIT_MS = 500;
    const DUCK_COMMIT_FAST_MS = 300;
    const DUCK_RESUME_MS = 250;
    const DUCK_SILENCE_MS = 350;
    const DUCK_RETRY_MS = 500;
    const BARGE_TAIL_MS = 300;
    const BARGE_GAP_MS = 250;

    const micStream = {
      stream: null, streamPromise: null,
      pending: false, readyMs: 0, openedAt: 0, speechStartedAt: 0,
      voice: 0,
      floor: 0,
      echoFloor: 0,
      lastVoiceAt: 0,
      lastLevelAt: 0,
      startedAt: 0,
      voicedMs: 0,
      floorAt: 0,
      cal: [],
      bargeMs: 0,
      bargeStrongMs: 0,
      lastBargeAt: 0,
      duckMs: 0,
      lastDuckVoiceAt: 0,
      duckCooldownUntil: 0,
      diagAt: 0,
      streaming: false,
      sentBytes: 0,
      sendBlockedUntil: 0,
      sendError: '',
      preroll: [],
      prerollBytes: 0,
      token: 0,
    };

    const vad = {
      endpointMs: Number(localStorage.getItem('vadEndpointMs') || 500),
    };

    let captureEpoch = 0;

    function floatToInt16(samples) {
      const out = new Int16Array(samples.length);
      for (let i = 0; i < samples.length; i++) out[i] = Math.max(-1, Math.min(1, samples[i])) * 32767;
      return out;
    }

    // Потоковый полосовой ресемплер: сохраняет фазу и историю на границах
    // аудиобуферов. Каузальный FIR (Blackman-windowed sinc), задержка 16
    // входных сэмплов; при понижении частоты подавляет частоты выше Nyquist.
    function resample(samples, from, to, state) {
      if (from === to) return samples;
      if (!Number.isFinite(from) || !Number.isFinite(to) || from <= 0 || to <= 0) {
        throw new Error('Некорректная частота дискретизации');
      }
      const half = 16;
      const ratio = from / to;
      const cutoff = 0.47 * Math.min(1, to / from);
      const history = state.history || new Float32Array(0);
      const combined = new Float32Array(history.length + samples.length);
      combined.set(history);
      combined.set(samples, history.length);
      const base = state.total - history.length;
      const total = state.total + samples.length;
      const output = new Float32Array(Math.ceil(samples.length / ratio) + 2);
      let count = 0;
      // Фаза вычисляется из целого индекса, а не суммированием дробного
      // шага: на 44,1 кГц накопление ошибки может породить лишний сэмпл.
      let outputIndex = state.outputIndex || 0;
      const targetCount = Math.ceil(total * to / from - 1e-9);
      while (outputIndex < targetCount) {
        const pos = outputIndex * ratio;
        const center = pos - half;
        const start = Math.floor(center) - half + 1;
        let sum = 0;
        let norm = 0;
        for (let j = 0; j < 2 * half; j++) {
          const index = start + j;
          const d = center - index;
          const x = Math.PI * 2 * cutoff * d;
          const sinc = Math.abs(x) < 1e-12 ? 1 : Math.sin(x) / x;
          const window = 0.42 + 0.5 * Math.cos(Math.PI * d / half)
            + 0.08 * Math.cos(2 * Math.PI * d / half);
          const weight = 2 * cutoff * sinc * window;
          const offset = index - base;
          if (offset >= 0 && offset < combined.length) sum += combined[offset] * weight;
          norm += weight;
        }
        output[count++] = norm ? sum / norm : 0;
        outputIndex++;
      }
      state.total = total;
      state.outputIndex = outputIndex;
      state.nextPos = outputIndex * ratio;
      state.history = combined.slice(Math.max(0, combined.length - (2 * half + 2)));
      return output.subarray(0, count);
    }

    function percentileOf(values, q) {
      if (!values.length) return 0;
      const sorted = values.slice().sort((a, b) => a - b);
      return sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * q))];
    }

    function rmsOf(samples) {
      let sum = 0;
      for (let i = 0; i < samples.length; i++) sum += samples[i] * samples[i];
      return Math.sqrt(sum / samples.length);
    }

    const isCallMicLive = () => Boolean(capture.processor && micCanOpen() && inCall());
    const isCallMicPending = () => Boolean(micCanOpen() && inCall() && (micStream.pending || capture.openingPromise) && !capture.processor);
    const captureWanted = () => micCanOpen() || (app.mode === 'asr' && (asr.recording || asr.pending));

    /* --- визуальный индикатор уровня на кнопке (rAF) --- */
    function createSharedMeter(ctx, node, sink) {
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 1024;
      analyser.smoothingTimeConstant = 0.3;
      node.connect(analyser);
      analyser.connect(sink);

      const frame = new Float32Array(analyser.fftSize);
      const meter = { analyser, raf: 0, level: 0 };

      const tick = () => {
        if (!meter.analyser) return;
        analyser.getFloatTimeDomainData(frame);
        const rms = rmsOf(frame);
        meter.level = rms > meter.level ? rms : Math.max(rms, meter.level * 0.8);
        const val = Math.min(1, meter.level * 10).toFixed(2);
        if (isCallMicLive() && app.mode === 'call') {
          ui.micBtn.style.setProperty('--level', val);
        } else {
          ui.micBtn.style.removeProperty('--level');
        }
        if (asr.recording && app.mode === 'asr') {
          ui.asrMicBtn.style.setProperty('--level', val);
        } else {
          ui.asrMicBtn.style.removeProperty('--level');
        }
        meter.raf = requestAnimationFrame(tick);
      };
      meter.raf = requestAnimationFrame(tick);

      meter.stop = () => {
        if (meter.raf) cancelAnimationFrame(meter.raf);
        meter.raf = 0;
        meter.analyser = null;
        try { analyser.disconnect(); } catch { /* уже */ }
        ui.micBtn.style.removeProperty('--level');
        ui.asrMicBtn.style.removeProperty('--level');
      };
      return meter;
    }

    function micTracksLive(stream) {
      return Boolean(stream) && stream.getAudioTracks().some((track) => track.readyState === 'live');
    }

    function micErrorTransient(err) {
      if (!err) return false;
      if (['NotReadableError', 'TrackStartError', 'AbortError'].includes(err.name)) return true;
      return /could not start audio source|in use|занят|failed to allocate/i.test(err.message || '');
    }

    async function micGetUserMediaWithRetry() {
      try {
        return await micGetUserMedia();
      } catch (err) {
        if (!micErrorTransient(err)) throw err;
        await new Promise((resolve) => setTimeout(resolve, 500));
        return micGetUserMedia();
      }
    }

    async function acquireMic() {
      if (micTracksLive(micStream.stream)) return micStream.stream;
      if (!micStream.streamPromise) {
        const epoch = captureEpoch;
        // Запрос разрешения может оставаться открытым сколько угодно: не
        // отменяем его по таймеру, пока пользователь принимает решение.
        const opening = micGetUserMediaWithRetry().then((stream) => {
          if (epoch !== captureEpoch) {
            try { stream.getTracks().forEach((t) => t.stop()); } catch { /* уже */ }
            throw new Error('захват отменён');
          }
          mic.permission = 'granted';
          const track = stream.getAudioTracks()[0];
          mic.activeLabel = (track && track.label) || 'без имени';
          const settings = (track && track.getSettings) ? track.getSettings() : {};
          mic.activeSettings = {
            echoCancellation: settings.echoCancellation,
            noiseSuppression: settings.noiseSuppression,
            autoGainControl: settings.autoGainControl,
          };
          audioDebug('[mic] используется: ' + mic.activeLabel
            + ' | выбрано: ' + (mic.label || 'по умолчанию')
            + ' | AEC ' + (settings.echoCancellation ? 'вкл' : 'выкл')
            + ', шумоподавление ' + (settings.noiseSuppression ? 'вкл' : 'выкл')
            + ', автоусиление ' + (settings.autoGainControl ? 'вкл' : 'выкл'));
          if (!mic.denied) renderMicHint('Сейчас используется: ' + mic.activeLabel, false);
          micStream.stream = stream;
          stream.getAudioTracks().forEach((t) => {
            t.addEventListener('ended', () => {
              if (micStream.stream !== stream) return;
              standMic.keep = false;
              standMic.pending = false;
              ++standMic.token;
              app.micEnabled = false;
              closeCallMic();
              stopAsrCapture();
              teardownCapture();
              renderMicHint('Устройство отключено. Подключите его снова в настройках.', true);
              ui.micGrantBtn.hidden = false;
              if (app.sessionActive) showStatus('Микрофон отключён. Подключите его снова в настройках.', true);
              renderStandMic();
            });
          });
          return stream;
        });
        micStream.streamPromise = opening;
        opening.finally(() => {
          if (micStream.streamPromise === opening) micStream.streamPromise = null;
        }).catch(() => {});
      }
      return micStream.streamPromise;
    }

    function releaseMic() {
      const stream = micStream.stream;
      micStream.stream = null;
      mic.activeLabel = '';
      mic.activeSettings = null;
      if (!stream) return;
      try { stream.getTracks().forEach((track) => track.stop()); } catch { /* уже */ }
    }

    function disconnectCaptureNodes() {
      if (capture.meter) { capture.meter.stop(); capture.meter = null; }
      try {
        if (capture.processor) {
          capture.processor.onaudioprocess = null;
          if (capture.processor.port) {
            capture.processor.port.onmessage = null;
            capture.processor.port.close();
          }
          capture.processor.disconnect();
        }
        if (capture.source) capture.source.disconnect();
        if (capture.sink) capture.sink.disconnect();
      } catch { /* уже */ }
      capture.processor = null;
      capture.source = null;
      capture.sink = null;
      capture.ctx = null;
      ui.micBtn.style.removeProperty('--level');
      ui.asrMicBtn.style.removeProperty('--level');
    }

    function teardownCapture() {
      captureEpoch++;
      capture.openingPromise = null;
      // Поздний поток отменённого запроса остановится в acquireMic
      // благодаря проверке captureEpoch.
      micStream.streamPromise = null;
      disconnectCaptureNodes();
      releaseMic();
      updateMicButton();
      updateAsrUi();
    }

    function stopCaptureIfIdle() {
      if (captureWanted() || standMic.keep) return;
      teardownCapture();
      renderStandMic();
    }

    function renderStandMic() {
      // Устройство по-прежнему удерживается между записями, без надписи в шапке.
    }

    async function holdStandMic() {
      if (!micSupported || standMic.pending) return;
      const token = ++standMic.token;
      standMic.keep = true;
      standMic.pending = true;
      renderStandMic();
      prepareAudioContextSync(true);
      try {
        await ensureCaptureOpen();
      } catch (err) {
        if (token === standMic.token) {
          standMic.keep = false;
          stopCaptureIfIdle();
          const message = mic.denied
            ? 'Доступ к микрофону запрещён. Разрешите его в настройках браузера.'
            : 'Не удалось подключить микрофон: ' + (err.message || err.name);
          renderMicHint(message, true);
          ui.micGrantBtn.hidden = false;
          showStatus(message, true);
        }
      } finally {
        if (token === standMic.token) { standMic.pending = false; renderStandMic(); }
      }
    }

    function releaseStandMic() {
      ++standMic.token;
      standMic.keep = false;
      standMic.pending = false;
      app.micEnabled = false;
      abortUtterance(true);
      closeCallMic();
      stopAsrCapture();
      teardownCapture();
      renderStandMic();
    }

    window.addEventListener('pagehide', releaseStandMic);
    window.addEventListener('pageshow', (event) => {
      if (event.persisted && micSupported) holdStandMic();
    });

    // Аудио захватывается в AudioWorklet; пакетирование сохраняет прежний
    // размер фрейма. VAD и передача данных пока работают в основном потоке.
    const workletModules = new WeakMap();
    async function createCaptureProcessor(ctx, bufferSize) {
      if (ctx.audioWorklet && typeof window.AudioWorkletNode === 'function') {
        try {
          let loading = workletModules.get(ctx);
          if (!loading) {
            const code = `
              class MicCaptureProcessor extends AudioWorkletProcessor {
                constructor(options) {
                  super();
                  this.size = options.processorOptions.size;
                  this.frame = new Float32Array(this.size);
                  this.offset = 0;
                }
                process(inputs) {
                  const input = inputs[0] && inputs[0][0];
                  if (!input) return true;
                  let from = 0;
                  while (from < input.length) {
                    const count = Math.min(this.size - this.offset, input.length - from);
                    this.frame.set(input.subarray(from, from + count), this.offset);
                    this.offset += count;
                    from += count;
                    if (this.offset === this.size) {
                      const completed = this.frame;
                      this.frame = new Float32Array(this.size);
                      this.offset = 0;
                      this.port.postMessage(completed, [completed.buffer]);
                    }
                  }
                  return true;
                }
              }
              registerProcessor('mic-capture-v1', MicCaptureProcessor);
            `;
            const url = URL.createObjectURL(new Blob([code], { type: 'application/javascript' }));
            loading = ctx.audioWorklet.addModule(url).finally(() => URL.revokeObjectURL(url));
            workletModules.set(ctx, loading);
            loading.catch(() => { if (workletModules.get(ctx) === loading) workletModules.delete(ctx); });
          }
          await loading;
          const node = new AudioWorkletNode(ctx, 'mic-capture-v1', {
            numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1],
            processorOptions: { size: bufferSize },
          });
          node.onprocessorerror = () => console.error('[mic] ошибка AudioWorklet: перезагрузите страницу');
          audioDebug('[mic diag] обработчик: AudioWorklet, фрейм=' + bufferSize);
          return { node, kind: 'worklet' };
        } catch (err) {
          console.warn('[mic diag] AudioWorklet недоступен, использую ScriptProcessor:', err.name, err.message);
        }
      } else {
        audioDebug('[mic diag] AudioWorklet не поддерживается, использую ScriptProcessor');
      }
      if (typeof ctx.createScriptProcessor !== 'function') {
        throw new Error('Нет доступного обработчика аудио');
      }
      return { node: ctx.createScriptProcessor(bufferSize, 1, 1), kind: 'script' };
    }

    async function ensureCaptureOpen() {
      if (capture.processor && micTracksLive(micStream.stream) && audioContextUsable(capture.ctx)) {
        await tryResumeAudioContext(capture.ctx, 200);
        return { ctx: capture.ctx, coldOpen: false };
      }
      if (capture.openingPromise) return capture.openingPromise;

      const epoch = captureEpoch;
      const started = performance.now();
      const elapsed = () => Math.round(performance.now() - started);
      audioDebug('[mic timing] запрос захвата, режим=' + app.mode);
      const opening = (async () => {
        disconnectCaptureNodes();
        const ctx = await ensureAudioContext(true);
        audioDebug('[mic timing] контекст ' + ctx.state + ', ' + ctx.sampleRate
          + ' Гц, ' + elapsed() + ' мс');
        const stream = await acquireMic();
        const track = stream.getAudioTracks()[0];
        audioDebug('[mic timing] поток открыт: ' + elapsed() + ' мс, muted='
          + Boolean(track && track.muted) + ', ctx=' + ctx.state);
        if (track) track.addEventListener('unmute', () => {
          if (epoch === captureEpoch) audioDebug('[mic timing] unmute: ' + elapsed() + ' мс');
        }, { once: true });
        await tryResumeAudioContext(ctx, 250);
        if (epoch !== captureEpoch || (!captureWanted() && !standMic.keep)) {
          stopCaptureIfIdle();
          throw new Error('захват отменён');
        }

        // Сохраняем прежнюю длительность фреймов для VAD и ASR.
        const bufferSize = ctx.sampleRate <= 12000 ? 512 : ctx.sampleRate <= 24000 ? 1024 : 2048;
        const created = await createCaptureProcessor(ctx, bufferSize);
        const processor = created.node;
        if (epoch !== captureEpoch || (!captureWanted() && !standMic.keep)) {
          if (processor.port) processor.port.close();
          processor.disconnect();
          throw new Error('захват отменён');
        }
        const sink = ctx.createGain();
        sink.gain.value = 0;
        sink.connect(ctx.destination);
        const source = ctx.createMediaStreamSource(stream);
        const meter = createSharedMeter(ctx, source, sink);

        let signalLogged = false;
        let resampler = { total: 0, nextPos: 0, history: null };
        let previousConsumer = '';
        // Только агрегированные уровни, без сохранения или отправки аудио.
        const diagUntil = performance.now() + 15000;
        let diagAt = performance.now();
        let diagFrames = 0;
        let diagNonzero = 0;
        let diagMaxRms = 0;
        const handleAudioFrame = (raw) => {
          if (epoch !== captureEpoch || capture.processor !== processor) return;
          capture.framesSeen++;
          if (capture.framesSeen === 1) {
            audioDebug('[mic timing] первый аудиобуфер: ' + elapsed() + ' мс');
          }
          const callOn = isCallMicLive() && app.mode === 'call';
          const asrOn = asr.recording && app.mode === 'asr';
          const now = performance.now();
          let rms;
          // Измеряем и до записи: иначе нельзя отличить тишину от простоя ASR.
          if (now <= diagUntil || callOn || asrOn) rms = rmsOf(raw);
          if (now <= diagUntil) {
            diagFrames++;
            if (rms > 0) diagNonzero++;
            diagMaxRms = Math.max(diagMaxRms, rms);
            if (!signalLogged && rms > 0) {
              signalLogged = true;
              audioDebug('[mic timing] первый ненулевой входной сигнал (в любом режиме): ' + elapsed() + ' мс');
            }
            if (now - diagAt >= 1000) {
              audioDebug('[mic diag] вход за ' + Math.round(now - diagAt) + ' мс: буферов=' + diagFrames
                + ', ненулевых=' + diagNonzero + ', макс RMS=' + diagMaxRms.toFixed(6)
                + ', режим=' + app.mode + ', звонок=' + callOn + ', ASR=' + asrOn
                + ', ctx=' + ctx.state + ', track=' + (track ? track.readyState + '/muted=' + track.muted : 'нет'));
              diagAt = now;
              diagFrames = 0;
              diagNonzero = 0;
              diagMaxRms = 0;
            }
          }
          const consumer = callOn ? 'call' : asrOn ? 'asr' : '';
          if (consumer !== previousConsumer) {
            resampler = { total: 0, nextPos: 0, history: null };
            previousConsumer = consumer;
          }
          if (!consumer) return;
          const bufMs = raw.length / ctx.sampleRate * 1000;
          const frame = ctx.sampleRate !== SAMPLE_RATE ? resample(raw, ctx.sampleRate, SAMPLE_RATE, resampler) : raw;
          if (callOn) {
            onMicLevel(rms, bufMs);
            onAudioFrame(frame);
          }
          if (asrOn) {
            asr.chunks.push(floatToInt16(frame));
          }
        };
        if (created.kind === 'worklet') {
          processor.port.onmessage = (event) => handleAudioFrame(event.data);
        } else {
          processor.onaudioprocess = (event) => handleAudioFrame(event.inputBuffer.getChannelData(0));
        }
        source.connect(processor);
        processor.connect(sink);

        capture.ctx = ctx;
        capture.sink = sink;
        capture.source = source;
        capture.processor = processor;
        capture.meter = meter;
        capture.openedAt = Date.now();
        capture.framesSeen = 0;
        audioDebug('[mic timing] граф подключён: ' + elapsed() + ' мс, ctx=' + ctx.state);
        setTimeout(() => {
          if (epoch !== captureEpoch || capture.ctx !== ctx || signalLogged) return;
          audioDebug('[mic timing] нет ненулевого сигнала: ' + elapsed() + ' мс, кадров='
            + capture.framesSeen + ', ctx=' + ctx.state + ', track='
            + (track ? track.readyState + '/muted=' + track.muted : 'нет'));
        }, 3000);

        ctx.onstatechange = () => {
          audioDebug('[mic diag] AudioContext: ' + ctx.state + ', от загрузки ' + Math.round(performance.now()) + ' мс');
          if (capture.ctx === ctx && capture.processor && ctx.state !== 'running') {
            tryResumeAudioContext(ctx, 250).then(() => updateAsrUi());
          } else {
            updateAsrUi();
          }
        };
        [350, 800].forEach((delay) => {
          setTimeout(() => {
            if (capture.ctx === ctx && capture.processor && ctx.state !== 'running') {
              tryResumeAudioContext(ctx, 250).then(() => updateAsrUi());
            }
          }, delay);
        });

        standMic.keep = true;
        renderStandMic();
        return { ctx, coldOpen: true };
      })();

      capture.openingPromise = opening;
      try {
        return await opening;
      } finally {
        if (capture.openingPromise === opening) capture.openingPromise = null;
      }
    }

    async function openCallMic(opts) {
      const allowPrompt = Boolean(opts && opts.allowPrompt);
      if (!micSupported) {
        app.micEnabled = false;
        showStatus(window.isSecureContext
          ? 'Браузер не поддерживает захват микрофона.'
          : 'Микрофон доступен только по HTTPS или с localhost.', true);
        return;
      }
      if (isCallMicLive() || micStream.pending) return;
      if (!allowPrompt && !micReadyToOpen()) return;

      const token = ++micStream.token;
      micStream.pending = true;
      updateMicButton();
      const requestedAt = Date.now();
      try {
        const { coldOpen } = await ensureCaptureOpen();
        if (token !== micStream.token || !micCanOpen()) {
          if (token === micStream.token) micStream.pending = false;
          stopCaptureIfIdle();
          updateMicButton();
          return;
        }
        micStream.readyMs = Date.now() - requestedAt;
        micStream.openedAt = coldOpen ? Date.now() : (Date.now() - MIC_SETTLE_MS);
        micStream.pending = false;
        micStream.floor = 0;
        micStream.preroll = [];
        micStream.prerollBytes = 0;
        micStream.lastLevelAt = 0;
        updateMicButton();
        if (inCall() && !app.busy && !app.speaking && voice.state !== 'thinking') {
          setVoiceState('listening');
        }
      } catch (err) {
        if (token !== micStream.token) return;
        micStream.pending = false;
        app.micEnabled = false;
        stopCaptureIfIdle();
        updateMicButton();
        showStatus('Микрофон не запустился: ' + (err.message || err.name), true);
      }
    }

    function closeCallMic() {
      micStream.token++;
      micStream.pending = false;
      micStream.streaming = false;
      micStream.sentBytes = 0;
      micStream.sendBlockedUntil = 0;
      micStream.sendError = '';
      micStream.voicedMs = 0;
      micStream.lastVoiceAt = 0;
      micStream.floor = 0;
      micStream.preroll = [];
      micStream.prerollBytes = 0;
      ui.micBtn.style.removeProperty('--level');
      stopCaptureIfIdle();
      updateMicButton();
    }

    function toggleCallMic() {
      if (!inCall() || app.ending) return;
      if (app.micEnabled || isCallMicLive() || micStream.pending) {
        app.micEnabled = false;
        abortUtterance(true);
        closeCallMic();
        if (!app.statusError) showStatus('');
        return;
      }
      app.micEnabled = true;
      app.statusError = false;
      prepareAudioContextSync(true);
      openCallMic({ allowPrompt: true });
    }

    function updateMicButton() {
      const active = inCall();
      const live = isCallMicLive();
      const pending = isCallMicPending();
      const off = active && !live && !pending;
      ui.micBtn.classList.toggle('rec', live);
      ui.micBtn.classList.toggle('pending', pending);
      ui.micBtn.classList.toggle('off', off);
      if (!live && !pending) ui.micBtn.style.removeProperty('--level');
      refreshComposer();
    }

    /* --- VAD: нарезка реплик по паузе и мягкое перебивание --- */
    function onMicLevel(rms, bufMs) {
      if (!micListening() || performance.now() < micStream.sendBlockedUntil) return;
      micStream.voice = rms;
      const now = Date.now();
      const elapsed = micStream.lastLevelAt ? (now - micStream.lastLevelAt) : 0;
      const frameMs = bufMs > 0 ? bufMs : Math.min(200, Math.max(0, elapsed));
      micStream.lastLevelAt = now;

      // Первые сотни мс после открытия микрофона драйвер и AGC дают щелчок/всплеск —
      // пропускаем переходный процесс, чтобы не срывать первую реплику бота.
      if (micStream.openedAt && now - micStream.openedAt < MIC_SETTLE_MS) return;

      if (app.speaking) {
        // Не начинаем калибровку эхо-фона на тишине, пока <audio> ещё декодирует буфер
        const audioLive = !speaker.el
          || (!speaker.el.paused && speaker.el.currentTime > 0.02)
          || (micStream.speechStartedAt && now - micStream.speechStartedAt > 500);
        if (!audioLive) return;

        if (!micStream.floorAt) {
          micStream.floorAt = now;
          // Первый буфер может уже содержать голос звонящего.
          micStream.echoFloor = Math.min(rms, FLOOR_MAX);
        }
        const calibrating = now - micStream.floorAt < SOFT_BARGE_CALIB_MS;
        const earlyVoice = calibrating && rms > BARGE_EARLY_THRESHOLD;
        if (calibrating && !earlyVoice) {
          micStream.cal.push(rms);
          if (micStream.cal.length > 40) micStream.cal.shift();
          const quiet = percentileOf(micStream.cal, 0.1);
          const loud = Math.max.apply(null, micStream.cal);
          const steady = loud <= quiet * 2.5;
          micStream.echoFloor = Math.max(0.0015,
            steady ? percentileOf(micStream.cal, 0.5) : quiet);
        }
        const strong = Math.max(BARGE_MIN_THRESHOLD, micStream.echoFloor * BARGE_ECHO_FACTOR);
        const weak = Math.max(BARGE_WEAK_MIN_THRESHOLD, micStream.echoFloor * BARGE_WEAK_ECHO_FACTOR);
        if (now - (micStream.diagAt || 0) > 1000) {
          micStream.diagAt = now;
          audioDebug('[barge ' + UI_BUILD + '] микрофон ' + rms.toFixed(3)
            + ' | эхо-фон ' + micStream.echoFloor.toFixed(3)
            + ' | порог слабый ' + weak.toFixed(3) + ', сильный ' + strong.toFixed(3)
            + (speaker.ducked
              ? ' | присел, речи ' + Math.round(micStream.duckMs || 0) + '/' + DUCK_COMMIT_MS + ' мс'
              : ' | удержано ' + Math.round(micStream.bargeMs || 0) + '/' + SOFT_BARGE_HOLD_WEAK_MS + ' мс')
            + ' | аудио ' + (audioCtx ? audioCtx.state : '—'));
        }
        if (voice.shortBargeEnabled) {
          trackShortBarge(rms, weak, now, frameMs, calibrating);
          return;
        }
        if (speaker.ducked) {
          if (rms > weak) {
            micStream.duckMs = (micStream.duckMs || 0) + frameMs;
            micStream.lastDuckVoiceAt = now;
          } else if (voice.shortBargeEnabled && micStream.lastDuckVoiceAt
                     && now - micStream.lastDuckVoiceAt >= 200) {
            // Раздельные короткие вставки не складываются в длинную фразу.
            micStream.duckMs = 0;
          }
          // В режиме коротких вставок длительная речь уже удержана до duck;
          // подтверждаем её ещё 200 мс, не затягивая обычное перебивание.
          const commitMs = voice.shortBargeEnabled ? SOFT_BARGE_HOLD_MS
            : speaker.duckEarly ? DUCK_EARLY_COMMIT_MS
              : speaker.volumeLocked ? DUCK_COMMIT_FAST_MS : DUCK_COMMIT_MS;
          if (micStream.duckMs >= commitMs) {
            micStream.duckMs = 0;
            softBarge();
          } else if (now - (micStream.lastDuckVoiceAt || speaker.duckStartedAt) >= DUCK_SILENCE_MS) {
            unduckSpeech();
          }
          return;
        }
        if (earlyVoice || (!calibrating && rms > weak)) {
          if (earlyVoice) micStream.earlyBarge = true;
          micStream.bargeMs = (micStream.bargeMs || 0) + frameMs;
          micStream.lastBargeAt = now;
          if (earlyVoice || rms > strong) micStream.bargeStrongMs = (micStream.bargeStrongMs || 0) + frameMs;
        } else if (now - (micStream.lastBargeAt || 0)
                   > (voice.shortBargeEnabled ? 180 : BARGE_GAP_MS)) {
          micStream.bargeMs = 0;
          micStream.bargeStrongMs = 0;
          micStream.earlyBarge = false;
        }
        // При включённой проверке коротких вставок сначала дожидаемся более
        // длинной речи: короткое поддакивание не должно даже приглушать бота.
        const holdStrong = voice.shortBargeEnabled ? DUCK_COMMIT_MS : SOFT_BARGE_HOLD_MS;
        const holdWeak = voice.shortBargeEnabled ? DUCK_COMMIT_MS : SOFT_BARGE_HOLD_WEAK_MS;
        if (micStream.bargeStrongMs >= holdStrong || micStream.bargeMs >= holdWeak) {
          const wasEarly = Boolean(micStream.earlyBarge);
          micStream.earlyBarge = false;
          micStream.bargeMs = 0;
          micStream.bargeStrongMs = 0;
          const left = speechRemainingMs();
          if (left !== null && left <= BARGE_TAIL_MS) {
            audioDebug('[barge] до конца ответа ' + Math.round(left) + ' мс — не перебиваю');
            return;
          }
          if (!voice.shortBargeEnabled && now < (micStream.duckCooldownUntil || 0)) {
            audioDebug('[barge] речь продолжается после короткой вставки — уступаю');
            softBarge();
            return;
          }
          if (wasEarly) audioDebug('[barge] раннее перебивание: проверка голоса');
          if (!duckSpeech(wasEarly)) softBarge();
        }
        return;
      }
      micStream.bargeMs = 0;
      micStream.bargeStrongMs = 0;

      // Ограничиваем адаптацию фона сверху и снижаем быстро, а поднимаем медленно
      // только на тихом фоне — иначе множитель *2.2 разгоняет порог сам от себя.
      const speechThr = Math.max(THRESHOLD_SPEECH, Math.min(FLOOR_MAX, micStream.floor) * 2.2);
      const voiced = rms > speechThr;
      // Слово могло закончиться незадолго до конца аудио бота: завершаем
      // проверку по тишине, даже если воспроизведение уже закончилось.
      if (!voiced && voice.shortBargeEnabled && micStream.shortCandidate) {
        trackShortBarge(rms, speechThr, now, frameMs, false);
      }
      if (rms < micStream.floor) {
        micStream.floor = micStream.floor * 0.85 + rms * 0.15;
      } else if (!voiced && !micStream.streaming && rms < THRESHOLD_SPEECH * 1.2) {
        micStream.floor = Math.min(FLOOR_MAX, micStream.floor * 0.98 + rms * 0.02);
      }
      if (voiced) {
        micStream.lastVoiceAt = now;
        micStream.lastVoicePerf = performance.now();
        micStream.voicedMs = (micStream.voicedMs || 0) + frameMs;
        if (!micStream.streaming && micStream.voicedMs >= MIN_SPEECH_MS) startUtterance();
        return;
      }
      if (micStream.streaming) {
        if (now - micStream.lastVoiceAt >= vad.endpointMs) endUtterance();
        return;
      }
      if (now - (micStream.lastVoiceAt || 0) > 400) micStream.voicedMs = 0;
    }

    // Проверяем завершённую вставку ASR до перебивания. Длительная речь
    // остаётся обычным barge, не дожидаясь конца реплики.
    function trackShortBarge(rms, threshold, now, frameMs, calibrating) {
      if (!voice.ready || app.ending || app.ended) return;
      let candidate = micStream.shortCandidate;
      if (candidate && candidate.seq !== speechSeq) candidate = micStream.shortCandidate = null;
      const voiced = rms > (calibrating ? Math.max(threshold, BARGE_EARLY_THRESHOLD) : threshold);
      if (voiced) {
        if (!candidate) {
          voice.shortBargePending = null;
          const prior = [];
          let n = 0;
          for (let i = micStream.preroll.length - 1; i >= 0 && n < 4800; i--) {
            prior.unshift(micStream.preroll[i]);
            n += micStream.preroll[i].byteLength;
          }
          candidate = micStream.shortCandidate = { seq: speechSeq, voiced: 0, continuous: 0,
            last: now, chunks: prior, bytes: n };
        }
        if (now - candidate.last >= 180) candidate.continuous = 0;
        candidate.voiced += frameMs;
        candidate.continuous += frameMs;
        candidate.last = now;
        if (candidate.continuous >= 1500) {
          micStream.shortCandidate = null;
          voice.shortBargePending = null;
          softBarge();
        }
        return;
      }
      if (!candidate || now - candidate.last < 300) return;
      micStream.shortCandidate = null;
      if (candidate.voiced < 65 || !voice.ws || candidate.bytes < 3200 || candidate.bytes > 128000) return;
      const data = new Uint8Array(candidate.bytes);
      let offset = 0;
      for (const part of candidate.chunks) {
        data.set(new Uint8Array(part.buffer, part.byteOffset, part.byteLength), offset);
        offset += part.byteLength;
      }
      let binary = '';
      for (let i = 0; i < data.length; i++) binary += String.fromCharCode(data[i]);
      const id = (++micStream.shortId || (micStream.shortId = 1)).toString(16);
      const pending = { id, seq: speechSeq, ws: voice.ws };
      voice.shortBargePending = pending;
      if (!voiceSend({ t: 'short_barge_check', id, turn: voice.turn, audio: btoa(binary) })) {
        voice.shortBargePending = null;
        return;
      }
      audioDebug('[barge short] проверка ASR');
      setTimeout(() => { if (voice.shortBargePending === pending) voice.shortBargePending = null; }, 4000);
    }

    function pushPreroll(chunk) {
      micStream.preroll.push(chunk);
      micStream.prerollBytes += chunk.byteLength;
      const limitMs = voice.shortBargeEnabled && app.speaking ? 4500
        : speaker.ducked ? PREROLL_DUCK_MS : PREROLL_MS;
      const limitBytes = limitMs * SAMPLE_RATE * 2 / 1000;
      while (micStream.prerollBytes > limitBytes && micStream.preroll.length > 0) {
        micStream.prerollBytes -= micStream.preroll.shift().byteLength;
      }
    }

    // Если потеряли хотя бы один фрейм, отменяем всю реплику, чтобы сервер
    // не распознал обрезанную фразу как полную. Небольшая пауза защищает от
    // бесконечных повторов при плохой сети.
    function failAudioSend(reason, started) {
      const socket = voice.ws;
      const aborted = !started || voiceSend({ t: 'abort' });
      abortUtterance(false);
      micStream.sendBlockedUntil = performance.now() + 1500;
      micStream.sendError = (reason || 'Аудио не отправлено') + ' — повторите фразу';
      showStatus(micStream.sendError, true);
      console.warn('[ws] реплика отменена:', micStream.sendError);
      // При невозможности отправить abort закрываем канал, чтобы сервер не
      // оставался в состоянии незавершённой реплики; onclose переподключит его.
      if (started && !aborted && socket && socket.readyState === WebSocket.OPEN) {
        try { socket.close(); } catch (err) { console.warn('[ws] не удалось закрыть канал', err); }
      }
    }

    function startUtterance() {
      if (performance.now() < micStream.sendBlockedUntil) return;
      voice.shortBargePending = null;
      micStream.shortCandidate = null;
      const now = Date.now();
      if (!voiceSend({ t: 'speech_start', at: now })) {
        failAudioSend('Не удалось начать передачу речи', false);
        return;
      }
      micStream.streaming = true;
      micStream.sentBytes = 0;
      micStream.voicedMs = 0;
      micStream.startedAt = now;
      micStream.lastVoiceAt = now;
      for (const chunk of micStream.preroll) {
        if (!voiceSendBytes(chunk)) {
          failAudioSend(voice.audioSendError, true);
          return;
        }
        micStream.sentBytes += chunk.byteLength;
      }
      micStream.preroll = [];
      micStream.prerollBytes = 0;
      if (micStream.sendError && ui.status.textContent === micStream.sendError) showStatus('');
      micStream.sendError = '';
      setVoiceState('listening');
    }

    function endUtterance() {
      if (!micStream.streaming) return;
      const ms = Math.round(micStream.sentBytes / (SAMPLE_RATE * 2) * 1000);
      if (ms < MIN_AUDIO_SEC * 1000) {
        console.info('[vad] короткая реплика (' + ms + ' мс) — не отправляю');
        abortUtterance(true);
        setVoiceState('listening');
        return;
      }
      const endedAt = performance.now();
      const lastVoice = Number.isFinite(micStream.lastVoicePerf) ? micStream.lastVoicePerf : endedAt;
      micStream.streaming = false;
      micStream.lastVoiceAt = 0;
      micStream.voicedMs = 0;
      console.info('[vad] реплика: ' + (Date.now() - (micStream.startedAt || Date.now()))
        + ' мс, отправлено ' + ms + ' мс');
      const latencyId = voice.latencySeq = (voice.latencySeq || 0) + 1;
      if (!voice.latencies) voice.latencies = new Map();
      voice.latencies.set(latencyId, { lastVoice, endedAt });
      while (voice.latencies.size > 16) voice.latencies.delete(voice.latencies.keys().next().value);
      if (!voiceSend({ t: 'utterance_end', ms: ms, latency_id: latencyId })) {
        voice.latencies.delete(latencyId);
        failAudioSend('Не удалось завершить передачу речи', true);
        return;
      }
      setVoiceState('thinking');
    }

    function abortUtterance(notifyServer) {
      const wasStreaming = micStream.streaming;
      micStream.streaming = false;
      micStream.sentBytes = 0;
      micStream.voicedMs = 0;
      micStream.lastVoiceAt = 0;
      micStream.preroll = [];
      micStream.prerollBytes = 0;
      if (wasStreaming && notifyServer) voiceSend({ t: 'abort' });
    }

    function onAudioFrame(frame) {
      if (!micListening() || performance.now() < micStream.sendBlockedUntil) return;
      const chunk = floatToInt16(frame);
      const candidate = micStream.shortCandidate;
      if (voice.shortBargeEnabled && candidate && candidate.seq === speechSeq) {
        candidate.chunks.push(chunk);
        candidate.bytes += chunk.byteLength;
        if (candidate.bytes > 128000) {
          micStream.shortCandidate = null;
          voice.shortBargePending = null;
          audioDebug('[barge short] слишком длинный кандидат: отброшен');
        }
      }
      if (micStream.streaming) {
        if (!voiceSendBytes(chunk)) {
          failAudioSend(voice.audioSendError, true);
          return;
        }
        micStream.sentBytes += chunk.byteLength;
        if (micStream.sentBytes / (SAMPLE_RATE * 2) * 1000 >= MAX_UTTERANCE_MS) endUtterance();
        return;
      }
      pushPreroll(chunk);
    }
