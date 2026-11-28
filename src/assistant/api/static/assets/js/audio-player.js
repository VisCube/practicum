'use strict';

    /* =========================================================
       AudioContext & воспроизведение TTS
       ========================================================= */
    let audioCtx = null;
    let audioCtxPromise = null;
    let unlockedPrimed = false;

    const capture = {
      ctx: null,
      sink: null,
      source: null,
      processor: null,
      meter: null,
      openingPromise: null,
      openedAt: 0,
      framesSeen: 0,
    };

    function audioContextUsable(ctx) {
      return Boolean(ctx)
        && ctx.state !== 'closed'
        && typeof ctx.createMediaStreamSource === 'function'
        && (typeof ctx.createScriptProcessor === 'function' || (ctx.audioWorklet && typeof window.AudioWorkletNode === 'function'))
        && typeof ctx.createGain === 'function';
    }

    // Как в версии до WebSocket: сохраняем работающий контекст между
    // открытиями микрофона, не закрываем его только из-за остановки трека.
    function prepareAudioContextSync(forCapture) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return null;
      if (!audioContextUsable(audioCtx)) {
        if (audioCtx && audioCtx.state !== 'closed') {
          try { audioCtx.close().catch(() => {}); } catch { /* уже */ }
        }
        audioCtx = new AC();
      }
      if (audioCtx.state === 'suspended' || audioCtx.state === 'interrupted') {
        try { audioCtx.resume().catch(() => {}); } catch { /* браузер разблокирует на жесте */ }
      }
      return audioCtx;
    }

    async function tryResumeAudioContext(ctx, timeoutMs) {
      if (!ctx || ctx.state === 'running') return;
      try {
        await Promise.race([
          ctx.resume(),
          new Promise((resolve) => setTimeout(resolve, timeoutMs || 250)),
        ]);
      } catch { /* игнорируем */ }
    }

    async function ensureAudioContext(forCapture) {
      const syncCtx = prepareAudioContextSync(Boolean(forCapture));
      if (!syncCtx) throw new Error('WebAudio не поддерживается браузером');
      if (syncCtx.state === 'running') return syncCtx;
      if (audioCtxPromise) return audioCtxPromise;

      const opening = (async () => {
        await tryResumeAudioContext(syncCtx, 250);
        return syncCtx;
      })();

      audioCtxPromise = opening;
      try {
        return await opening;
      } finally {
        if (audioCtxPromise === opening) audioCtxPromise = null;
      }
    }

    function resetAudioContext() {
      audioCtxPromise = null;
      closeCallMic();
      stopAsrCapture();
      if (!standMic.keep) teardownCapture();
      resumeAudioOnGesture();
    }

    async function unlockAudio() {
      let ctx = null;
      try { ctx = await ensureAudioContext(false); } catch { /* нет WebAudio */ }
      if (!ctx || ctx.state !== 'running' || isBotSpeaking()) return;
      if (!unlockedPrimed && !isBotSpeaking()) {
        unlockedPrimed = true;
        if ('speechSynthesis' in window) {
          try { speechSynthesis.speak(new SpeechSynthesisUtterance(' ')); } catch { /* нет синтеза */ }
        }
        try {
          const buffer = ctx.createBuffer(1, 1, ctx.sampleRate);
          const source = ctx.createBufferSource();
          source.buffer = buffer;
          source.connect(ctx.destination);
          source.start(0);
        } catch { /* не критично */ }
      }
    }

    // Любой жест «будит» звук: после перезагрузки, после возврата во вкладку,
    // после звонка в другой вкладке браузер мог усыпить контекст
    let gestureWired = false;
    function resumeAudioOnGesture() {
      if (gestureWired) return;
      gestureWired = true;
      let gestureLogged = false;
      const handler = (event) => {
        if (!gestureLogged && event.isTrusted) {
          gestureLogged = true;
          audioDebug('[mic diag] первый жест на странице: ' + event.type
            + ', от загрузки ' + Math.round(performance.now()) + ' мс, ctx='
            + (audioCtx ? audioCtx.state : 'нет'));
        }
        unlockAudio().catch(() => {});
      };
      ['pointerdown', 'touchstart', 'keydown'].forEach((event) =>
        document.addEventListener(event, handler, { passive: true }));
      document.addEventListener('visibilitychange', () => {
        if (!document.hidden && audioCtx && audioCtx.state !== 'running') {
          ensureAudioContext(false).catch(() => {});
        }
      });
    }

    if ('speechSynthesis' in window) {
      speechSynthesis.getVoices();
      speechSynthesis.onvoiceschanged = () => speechSynthesis.getVoices();
    }
    function russianVoice() {
      if (!('speechSynthesis' in window)) return null;
      return speechSynthesis.getVoices().find((v) => v.lang.toLowerCase().startsWith('ru')) || null;
    }
    function canBrowserSpeak() { return Boolean(russianVoice()); }

    function base64ToBlob(b64, mime) {
      const binary = atob(b64);
      const bytes = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
      return new Blob([bytes], { type: mime });
    }

    function setSpeaking(label) {
      ui.speakingBar.hidden = !label;
      if (label) ui.speakingLabel.textContent = label;
    }

    /* =========================================================
       Плеер ответов бота (<audio> ради AEC + откат на WebAudio / браузер)
       ========================================================= */
    let speechSeq = 0;
    let speechWatchdog = null;

    const speaker = {
      el: null,              // <audio> — входит в контур эхоподавления браузера
      url: null,
      source: null,          // AudioBufferSourceNode (запасной путь)
      gain: null,
      ctx: null,
      duration: 0,
      playedMs: 0,
      startedAt: 0,
      finish: null,
      ducked: false,         // бот присел под голос, но ещё не уступил
      volumeLocked: false,   // браузер не даёт менять громкость <audio>
      duckStartedAt: 0,
      volumeTimer: 0,
      quietWav: null,       // копия WAV только для поиска тихого участка
      quietWavSeq: -1,
      stream: null,
    };

    function stopSpeechWatchdog() {
      if (speechWatchdog) { clearInterval(speechWatchdog); speechWatchdog = null; }
    }

    function releaseSpeaker() {
      if (speaker.stream) {
        const stream = speaker.stream;
        stream.closed = true;
        for (const node of stream.nodes) {
          node.onended = null;
          try { node.stop(); } catch { /* уже */ }
          try { node.disconnect(); } catch { /* уже */ }
        }
        stream.nodes.clear();
        if (stream.destination) {
          try { stream.destination.disconnect(); } catch { /* уже */ }
          stream.destination.stream.getTracks().forEach(track => track.stop());
        }
        stream.queue.length = 0;
        if (activeTtsStream === stream) activeTtsStream = null;
        speaker.stream = null;
      }
      speaker.quietWav = null;
      speaker.quietWavSeq = -1;
      if (speaker.volumeTimer) { clearInterval(speaker.volumeTimer); speaker.volumeTimer = 0; }
      speaker.ducked = false;
      micStream.duckMs = 0;
      if (speaker.el) {
        const el = speaker.el;
        el.onended = null;
        el.onerror = null;
        if (el.srcObject) el.srcObject = null;
        try { el.pause(); } catch { /* уже */ }
        setTimeout(() => {
          try { el.removeAttribute('src'); el.load(); el.remove(); } catch { /* уже */ }
        }, 0);
        speaker.el = null;
      }
      if (speaker.url) { try { URL.revokeObjectURL(speaker.url); } catch { /* уже */ } speaker.url = null; }
      if (speaker.source) {
        speaker.source.onended = null;
        try { speaker.source.stop(); } catch { /* уже */ }
        speaker.source = null;
      }
      if (speaker.gain) { try { speaker.gain.disconnect(); } catch { /* уже */ } speaker.gain = null; }
      speaker.ctx = null;
      speaker.playedMs = 0;
      speaker.duration = 0;
    }

    function rampSpeaker(level, ms) {
      const el = speaker.el;
      if (el) {
        if (speaker.volumeTimer) { clearInterval(speaker.volumeTimer); speaker.volumeTimer = 0; }
        const from = Number.isFinite(el.volume) ? el.volume : 1;
        const step = 40;
        const steps = Math.max(1, Math.round((ms || step) / step));
        let done = 0;
        speaker.volumeTimer = setInterval(() => {
          done++;
          const value = from + (level - from) * (done / steps);
          try { el.volume = Math.max(0, Math.min(1, value)); } catch { /* iOS не пишет volume */ }
          if (done >= steps) {
            clearInterval(speaker.volumeTimer);
            speaker.volumeTimer = 0;
          }
        }, step);
        return;
      }
      if (speaker.gain && speaker.ctx && speaker.ctx.state === 'running') {
        const now = speaker.ctx.currentTime;
        try {
          speaker.gain.gain.cancelScheduledValues(now);
          speaker.gain.gain.setValueAtTime(speaker.gain.gain.value, now);
          speaker.gain.gain.linearRampToValueAtTime(level, now + (ms || 0) / 1000);
        } catch { /* уже */ }
      }
    }

    function speechRemainingMs() {
      const el = speaker.el;
      if (el && Number.isFinite(el.duration) && el.duration > 0) {
        return Math.max(0, (el.duration - el.currentTime) * 1000);
      }
      if (speaker.duration && speaker.startedAt) {
        return Math.max(0, speaker.duration - (performance.now() - speaker.startedAt));
      }
      return null;
    }

    function speechPlayedMs() {
      const el = speaker.el;
      if (el && Number.isFinite(el.currentTime) && el.currentTime > 0) {
        return Math.round(el.currentTime * 1000);
      }
      if (speaker.startedAt) {
        return Math.max(0, Math.round(performance.now() - speaker.startedAt));
      }
      return Math.round(speaker.playedMs || 0);
    }

    // Это поиск тихого участка, не таймкоды слов. Считаем только ближайшие
    // 800 мс PCM16 WAV; неизвестный формат не меняет прежнее поведение.
    function quietCutDelay(wav, positionMs) {
      if (!(wav instanceof ArrayBuffer) || !Number.isFinite(positionMs) || positionMs < 0) return null;
      const v = new DataView(wav);
      if (v.byteLength < 44) return null;
      const tag = (p) => String.fromCharCode(v.getUint8(p), v.getUint8(p + 1), v.getUint8(p + 2), v.getUint8(p + 3));
      if (tag(0) !== 'RIFF' || tag(8) !== 'WAVE') return null;
      let fmt = null, dataStart = 0, dataSize = 0;
      for (let p = 12; p + 8 <= v.byteLength;) {
        const n = v.getUint32(p + 4, true);
        const start = p + 8;
        if (n > v.byteLength - start) return null;
        const name = tag(p);
        if (name === 'fmt ' && n >= 16) {
          fmt = { type: v.getUint16(start, true), channels: v.getUint16(start + 2, true),
            rate: v.getUint32(start + 4, true), align: v.getUint16(start + 12, true), bits: v.getUint16(start + 14, true) };
        }
        if (name === 'data') { dataStart = start; dataSize = n; }
        p = start + n + (n % 2);
      }
      if (!fmt || fmt.type !== 1 || fmt.channels !== 1 || fmt.bits !== 16 || fmt.align !== 2
          || fmt.rate < 8000 || fmt.rate > 96000 || !dataSize) return null;
      const total = Math.floor(dataSize / 2);
      const from = Math.min(total, Math.floor(positionMs * fmt.rate / 1000));
      const window = Math.max(1, Math.floor(fmt.rate * 0.01));
      const limit = Math.min(total, from + Math.floor(fmt.rate * 0.8));
      const levels = [];
      for (let i = from; i + window <= limit; i += window) {
        let sum = 0;
        for (let j = i; j < i + window; j++) {
          const sample = v.getInt16(dataStart + j * 2, true) / 32768;
          sum += sample * sample;
        }
        levels.push(Math.sqrt(sum / window));
      }
      if (levels.length < 6) return null;
      const threshold = Math.max(0.004, Math.max(...levels) * 0.06);
      for (let i = 0; i + 5 < levels.length; i++) {
        // Не начинаем затухать до паузы: иначе прежняя версия резала конец слова.
        if (levels.slice(i, i + 6).every(level => level <= threshold)) {
          return Math.min(720, i * 10);
        }
      }
      // Если пауза не обнаружена, пробуем дать фразе 720 мс, затем 80 мс fade.
      // Это не гарантирует границу слова и может прозвучать часть следующего.
      return 720;
    }

    function fadeInterruptionAtPause(fallbackMs) {
      const oldEl = speaker.el;
      const oldSource = speaker.source;
      const pos = oldEl && Number.isFinite(oldEl.currentTime)
        ? oldEl.currentTime * 1000 : speechPlayedMs();
      const delay = speaker.quietWavSeq === speechSeq
        ? quietCutDelay(speaker.quietWav, pos) : null;
      const seq = ++speechSeq;
      stopSpeechWatchdog();
      if (delay === null) {
        fadeOutSpeech(fallbackMs);
        return;
      }
      // Не гасим новую озвучку, если она успела стартовать во время ожидания.
      const fade = () => {
        if (speechSeq !== seq || (oldEl ? speaker.el !== oldEl : speaker.source !== oldSource)) return;
        fadeOutSpeech(80);
      };
      if (delay > 0) setTimeout(fade, delay); else fade();
    }

    function fadeOutSpeech(ms) {
      const fadeMs = Math.max(60, ms || 150);
      const finish = speaker.finish;
      speaker.finish = null;
      if ('speechSynthesis' in window) {
        try { speechSynthesis.cancel(); } catch { /* уже */ }
      }
      speaker.ducked = false;
      micStream.duckMs = 0;
      if (speaker.el) {
        const el = speaker.el;
        const url = speaker.url;
        rampSpeaker(0, fadeMs);
        setTimeout(() => {
          try { el.pause(); } catch { /* уже */ }
          if (speaker.el === el) {
            releaseSpeaker();
          } else {
            try { el.removeAttribute('src'); el.load(); el.remove(); } catch { /* уже */ }
            if (url) { try { URL.revokeObjectURL(url); } catch { /* уже */ } }
          }
        }, fadeMs + 40);
      } else if (speaker.gain && speaker.ctx) {
        rampSpeaker(0, fadeMs);
        const source = speaker.source;
        const ctx = speaker.ctx;
        setTimeout(() => {
          try { if (source) source.stop(); } catch { /* уже */ }
          if (ctx === speaker.ctx && source === speaker.source) releaseSpeaker();
        }, fadeMs + 40);
      } else {
        releaseSpeaker();
      }
      if (finish) finish({ ok: true, interrupted: true });
    }

    function stopSpeech() {
      speechSeq++;
      stopSpeechWatchdog();
      const finish = speaker.finish;
      speaker.finish = null;
      if ('speechSynthesis' in window) {
        try { speechSynthesis.cancel(); } catch { /* уже */ }
      }
      releaseSpeaker();
      app.speaking = false;
      setSpeaking(null);
      refreshComposer();
      if (finish) finish({ ok: true, interrupted: true });
    }

    function mediaErrorText(code) {
      return {
        1: 'загрузка прервана',
        2: 'ошибка сети',
        3: 'ошибка декодирования',
        4: 'формат не поддерживается',
      }[code] || '';
    }

    function playViaElement(blob, mime) {
      const seq = speechSeq;
      return new Promise((resolve) => {
        const url = URL.createObjectURL(blob);
        const el = new Audio(url);
        el.preload = 'auto';
        // Удерживаем проигрыватель в документе до окончания воспроизведения:
        // некоторые браузеры/расширения прерывают play() для удалённого элемента.
        el.hidden = true;
        document.body.appendChild(el);
        speaker.el = el;
        speaker.url = url;
        let settled = false;
        const finish = (result) => {
          if (settled) return;
          settled = true;
          if (speaker.finish === finish) speaker.finish = null;
          if (speaker.el === el) speaker.el = null;
          if (speaker.url === url) speaker.url = null;
          el.onended = null;
          el.onerror = null;
          // При перебивании fadeOutSpeech/releaseSpeaker сами освободят элемент.
          if (!result.interrupted) {
            try { el.removeAttribute('src'); el.load(); el.remove(); } catch { /* уже */ }
          }
          try { URL.revokeObjectURL(url); } catch { /* уже */ }
          resolve(result);
        };
        speaker.finish = finish;
        el.onended = () => finish({ ok: true });
        el.onerror = () => {
          const code = el.error ? el.error.code : '?';
          console.warn('[tts] <audio> не смог проиграть', mime, 'код', code, mediaErrorText(code));
          finish({ ok: false, reason: (mime || '?') + ', код ' + code + ' ' + mediaErrorText(code) });
        };
        el.play().catch((err) => {
          if (settled) return;
          // AbortError и NotSupportedError сами по себе не означают, что
          // пользователь прервал речь. Иначе проигрывание молча считается
          // успешным и состояние «бот говорит» может остаться навсегда.
          if (seq !== speechSeq) { finish({ ok: true, interrupted: true }); return; }
          console.warn('[tts] play() отклонён', err && err.name, err && err.message, '| элемент в документе:', el.isConnected);
          finish({ ok: false, reason: (err && err.name) + ': ' + ((err && err.message) || '') });
        });
      });
    }

    async function playServerAudio(audioB64, mime) {
      const seq = speechSeq;
      let blob = null;
      try {
        blob = base64ToBlob(audioB64, mime);
        // Не задерживаем воспроизведение и не меняем аудиограф микрофона.
        if (app.cfg && app.cfg.tts === 'cloudru' && /audio\/(?:wav|wave|x-wav)/i.test(mime || '') && typeof blob.arrayBuffer === 'function') {
          blob.arrayBuffer().then((data) => {
            if (seq === speechSeq && app.speaking && (speaker.el || speaker.source)) {
              speaker.quietWav = data;
              speaker.quietWavSeq = seq;
            }
          }).catch(() => {});
        }
        console.info('[tts] играю ответ:', mime, Math.round(blob.size / 1024) + ' КБ');
      } catch (err) {
        return { ok: false, reason: 'битый base64: ' + err.message };
      }

      // Сначала <audio>: только он входит в контур эхоподавления браузера.
      const byElement = await playViaElement(blob, mime);
      if (byElement.ok || byElement.interrupted || seq !== speechSeq) return byElement;
      console.info('[tts] элемент не сыграл (' + (byElement.reason || '?') + '), пробую WebAudio');

      const ctx = await ensureAudioContext().catch(() => null);
      if (ctx && ctx.state === 'running') {
        try {
          const buffer = await ctx.decodeAudioData(await blob.arrayBuffer());
          if (seq !== speechSeq) return { ok: true, interrupted: true };
          return await new Promise((resolve) => {
            const gain = ctx.createGain();
            gain.gain.value = 1;
            gain.connect(ctx.destination);
            const source = ctx.createBufferSource();
            source.buffer = buffer;
            source.connect(gain);
            speaker.ctx = ctx;
            speaker.gain = gain;
            speaker.source = source;
            speaker.duration = buffer.duration * 1000;
            speaker.startedAt = performance.now();

            let settled = false;
            const finish = (result) => {
              if (settled) return;
              settled = true;
              if (speaker.finish === finish) speaker.finish = null;
              if (speaker.source === source) speaker.playedMs = performance.now() - speaker.startedAt;
              resolve(result);
            };
            speaker.finish = finish;
            source.onended = () => finish({ ok: true });
            try {
              source.start(0);
            } catch (err) {
              finish({ ok: false, reason: 'BufferSource: ' + err.message });
            }
          });
        } catch (err) {
          console.warn('[tts] decodeAudioData не осилил', mime, err && err.name);
        }
      }
      return byElement;
    }

    function splitForSpeech(text, limit) {
      const max = limit || 180;
      const sentences = String(text).match(/[^.!?…]+[.!?…]*/g) || [String(text)];
      const chunks = [];
      let current = '';
      sentences.forEach((raw) => {
        const sentence = raw.trim();
        if (!sentence) return;
        if ((current + ' ' + sentence).trim().length <= max) {
          current = (current ? current + ' ' : '') + sentence;
          return;
        }
        if (current) chunks.push(current);
        if (sentence.length <= max) { current = sentence; return; }
        let buffer = '';
        sentence.split(/\s+/).forEach((word) => {
          if ((buffer + ' ' + word).trim().length > max) { if (buffer) chunks.push(buffer); buffer = word; }
          else buffer = (buffer ? buffer + ' ' : '') + word;
        });
        current = buffer;
      });
      if (current) chunks.push(current);
      return chunks.length ? chunks : [String(text)];
    }

    function primeVoices() {
      if (!('speechSynthesis' in window)) return;
      try { speechSynthesis.getVoices(); } catch { /* нет синтеза */ }
    }

    function speakWithBrowser(text, label) {
      return new Promise((resolve) => {
        if (!text) { resolve({ ok: false, reason: 'пустой текст' }); return; }
        if (!canBrowserSpeak()) { resolve({ ok: false, reason: 'в браузере нет русского голоса' }); return; }
        beginSpeaking(label);
        primeVoices();
        try { speechSynthesis.cancel(); } catch { /* уже */ }
        const seq = speechSeq;
        const chunks = splitForSpeech(text);
        let index = 0;
        let settled = false;
        const finish = (result) => {
          if (settled) return;
          settled = true;
          stopSpeechWatchdog();
          if (speaker.finish === finish) speaker.finish = null;
          resolve(result);
        };
        speaker.finish = finish;
        const next = () => {
          if (settled) return;
          if (seq !== speechSeq) { finish({ ok: true, interrupted: true }); return; }
          if (index >= chunks.length) { finish({ ok: true }); return; }
          const utterance = new SpeechSynthesisUtterance(chunks[index++]);
          utterance.lang = 'ru-RU';
          utterance.rate = 1.05;
          const voice = russianVoice();
          if (voice) utterance.voice = voice;
          let moved = false;
          const advance = () => { if (moved || settled) return; moved = true; setTimeout(next, 120); };
          utterance.onend = advance;
          utterance.onerror = advance;
          try { speechSynthesis.speak(utterance); } catch { next(); }
        };
        setTimeout(next, 200);
        speechWatchdog = setInterval(() => {
          if (settled || seq !== speechSeq) { finish({ ok: true, interrupted: true }); return; }
          if (speechSynthesis.paused) { try { speechSynthesis.resume(); } catch { /* уже */ } }
        }, 4000);
      });
    }

    function beginSpeaking(label) {
      if (micStream.streaming) abortUtterance(true);
      app.speaking = true;
      micStream.speechStartedAt = Date.now();
      micStream.floorAt = 0;
      micStream.echoFloor = 0;
      micStream.cal = [];
      micStream.bargeMs = 0;
      micStream.bargeStrongMs = 0;
      micStream.earlyBarge = false;
      micStream.lastBargeAt = 0;
      micStream.duckCooldownUntil = 0;
      setSpeaking(label);
      refreshComposer();
    }

    function endSpeaking() {
      app.speaking = false;
      speaker.ducked = false;
      micStream.duckMs = 0;
      setSpeaking(null);
      refreshComposer();
    }

    // PCM16 chunks arrive over the call WebSocket; no full WAV is assembled.
    let activeTtsStream = null;
    const STREAM_MAX_PENDING_BYTES = 24000 * 2 * 90;

    function speakStreaming(info, latencyId) {
      const seq = ++speechSeq;
      stopSpeechWatchdog();
      const oldFinish = speaker.finish;
      speaker.finish = null;
      releaseSpeaker();
      if (oldFinish) oldFinish({ ok: true, interrupted: true });
      const stream = {
        id: info.id, rate: info.rate, queue: [], queuedBytes: 0,
        nodes: new Set(), destination: null, nextAt: 0,
        ready: false, done: false, ok: true, closed: false, latencyId, loggedStart: false,
      };
      activeTtsStream = stream;
      speaker.stream = stream;
      beginSpeaking('Бот говорит' + (app.ttsSpeaker ? ' · ' + app.ttsSpeaker : ''));
      const result = new Promise((resolve) => {
        let settled = false;
        const finish = (outcome) => {
          if (settled) return;
          settled = true;
          clearTimeout(stream.timer);
          stream.closed = true;
          if (typeof voice !== 'undefined' && voice.latencies) voice.latencies.delete(stream.latencyId);
          if (activeTtsStream === stream) activeTtsStream = null;
          if (speaker.finish === finish) speaker.finish = null;
          if (!outcome.interrupted && speaker.stream === stream) releaseSpeaker();
          if (seq === speechSeq) endSpeaking();
          if (!outcome.ok && !outcome.interrupted) showStatus('Ошибка потоковой озвучки', true);
          resolve(outcome);
        };
        speaker.finish = finish;
        stream.finish = finish;
        // Ограничиваем зависание, если браузер приостановил аудиограф или пропало done.
        stream.timer = setTimeout(() => finish({ ok: false }), 120000);
      });
      (async () => {
        try {
          if (info.format !== 'pcm16' || info.rate !== 24000) throw new Error('invalid format');
          const ctx = await ensureAudioContext(false);
          if (stream.closed || seq !== speechSeq) return;
          if (!ctx || ctx.state !== 'running' || !ctx.createMediaStreamDestination) {
            throw new Error('stream playback unavailable');
          }
          const destination = ctx.createMediaStreamDestination();
          const el = new Audio();
          el.hidden = true;
          el.srcObject = destination.stream;
          document.body.appendChild(el);
          stream.destination = destination;
          stream.ctx = ctx;
          speaker.ctx = ctx;
          speaker.el = el;
          speaker.startedAt = performance.now();
          stream.nextAt = ctx.currentTime + 0.1;
          stream.ready = true;
          const playback = el.play();
          drainTtsStream(stream);
          if (playback && playback.catch) playback.catch(() => {
            if (!stream.closed) stream.finish({ ok: false });
          });
        } catch (error) {
          console.warn('[tts] потоковое воспроизведение недоступно');
          if (!stream.closed) stream.finish({ ok: false });
        }
      })();
      return result;
    }

    function drainTtsStream(stream) {
      if (!stream.ready || stream.closed) return;
      try {
        while (stream.queue.length) {
          const bytes = stream.queue.shift();
          stream.queuedBytes -= bytes.length;
          const buffer = stream.ctx.createBuffer(1, bytes.length / 2, stream.rate);
          const samples = buffer.getChannelData(0);
          const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
          for (let i = 0; i < samples.length; i++) samples[i] = view.getInt16(i * 2, true) / 32768;
          const source = stream.ctx.createBufferSource();
          source.buffer = buffer;
          source.connect(stream.destination);
          stream.nodes.add(source);
          source.onended = () => {
            stream.nodes.delete(source);
            try { source.disconnect(); } catch { /* уже */ }
            if (stream.done && !stream.nodes.size && !stream.queue.length && !stream.closed) {
              stream.finish({ ok: stream.ok });
            }
          };
          stream.nextAt = Math.max(stream.nextAt, stream.ctx.currentTime + 0.02);
          source.start(stream.nextAt);
          if (!stream.loggedStart) {
            stream.loggedStart = true;
            const latency = typeof voice !== 'undefined' && voice.latencies?.get(stream.latencyId);
            if (latency) {
              const now = performance.now();
              const scheduledDelay = Math.max(0, (stream.nextAt - stream.ctx.currentTime) * 1000);
              console.info('[latency] конец речи → запланированное начало аудио: '
                + Math.round(now + scheduledDelay - latency.lastVoice) + ' мс (ход '
                + latency.turn + ', оценка без задержки устройства)');
              console.info('[latency] ожидание VAD: '
                + Math.round(latency.endedAt - latency.lastVoice) + ' мс');
              voice.latencies.delete(stream.latencyId);
            }
          }
          stream.nextAt += buffer.duration;
          if (stream.nextAt - stream.ctx.currentTime > 90) throw new Error('audio queue overflow');
        }
        if (stream.done && !stream.nodes.size && !stream.closed) stream.finish({ ok: stream.ok });
      } catch (error) {
        console.warn('[tts] некорректный аудиопоток');
        if (!stream.closed) stream.finish({ ok: false });
      }
    }

    function receiveTtsChunk(message) {
      const stream = activeTtsStream;
      if (!stream || stream.closed || stream.id !== message.id || stream.done) return;
      try {
        const raw = atob(message.audio);
        if (!raw.length || raw.length % 2) throw new Error('invalid PCM');
        if (stream.queuedBytes + raw.length > STREAM_MAX_PENDING_BYTES) throw new Error('overflow');
        const bytes = new Uint8Array(raw.length);
        for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
        stream.queue.push(bytes);
        stream.queuedBytes += bytes.length;
        drainTtsStream(stream);
      } catch (error) {
        stream.finish({ ok: false });
      }
    }

    function finishTtsStream(message) {
      const stream = activeTtsStream;
      if (!stream || stream.closed || stream.id !== message.id) return;
      stream.done = true;
      stream.ok = message.ok === true;
      drainTtsStream(stream);
    }

    async function speak(reply, customLabel) {
      const seq = ++speechSeq;
      stopSpeechWatchdog();
      // Закрываем и разрешаем предыдущую операцию, прежде чем начать новую.
      // Иначе releaseSpeaker удаляет обработчики, а старый Promise зависает.
      const previousFinish = speaker.finish;
      speaker.finish = null;
      if (previousFinish && 'speechSynthesis' in window) {
        try { speechSynthesis.cancel(); } catch { /* уже остановлен */ }
      }
      releaseSpeaker();
      if (previousFinish) previousFinish({ ok: true, interrupted: true });

      const label = customLabel || ('Бот говорит' + (app.ttsSpeaker ? ' · ' + app.ttsSpeaker : ''));
      let result = { ok: true };

      if (reply.audio_b64) {
        beginSpeaking(label);
        result = await playServerAudio(reply.audio_b64, reply.audio_mime);
      } else if (reply.text) {
        result = await speakWithBrowser(reply.text, label);
        if (seq === speechSeq) endSpeaking();
        return result;
      }

      if (!result.ok || result.interrupted) {
        if (seq === speechSeq) endSpeaking();
        if (result.interrupted) return result;
      }

      if (!result.ok && reply.text) {
        const fallbackReason = result.reason || '?';
        console.warn('[tts] серверное аудио не пошло (' + fallbackReason + '), читаю браузером');
        const browserRes = await speakWithBrowser(reply.text, label);
        result = browserRes.ok ? { ok: true, fallback: fallbackReason } : browserRes;
      }

      if (seq === speechSeq) endSpeaking();
      return result;
    }
