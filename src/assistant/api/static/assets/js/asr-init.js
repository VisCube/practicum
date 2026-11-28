'use strict';

    /* =========================================================
       Проба ASR (/debug/asr)
       ========================================================= */
    const asr = {
      recognition: null,
      chunks: [], recording: false, pending: false, token: 0,
      maxTimer: null,
      resultRevision: 0,
    };
    // Ограничение длительности защищает память и сервер; это не VAD.
    const ASR_MAX_MS = 20000;

    function asrDiag(ctxOverride) {
      const ctx = ctxOverride || capture.ctx || audioCtx;
      return [
        ctx ? 'ctx ' + ctx.state : 'ctx нет',
        ctx && ctx.sampleRate ? Math.round(ctx.sampleRate / 100) / 10 + ' kHz' : null,
        window.isSecureContext ? 'https' : 'http',
      ].filter(Boolean).join(' · ');
    }

    function updateAsrUi() {
      ui.asrMicBtn.classList.toggle('rec', asr.recording);
      ui.asrMicBtn.classList.toggle('pending', asr.pending);
      ui.asrState.classList.toggle('live', asr.recording);
      ui.asrMicBtn.setAttribute('aria-label', asr.recording || asr.pending ? 'Остановить запись' : 'Начать запись');
      ui.asrState.textContent = asr.pending
        ? 'Открываю микрофон…'
        : asr.recording
          ? 'Идёт запись — нажмите ещё раз для остановки (максимум 20 с) · ' + asrDiag()
          : 'Нажмите для записи, затем ещё раз для распознавания';
      if (!asr.recording) ui.asrMicBtn.style.removeProperty('--level');
    }

    function clearAsrTimers() {
      clearTimeout(asr.maxTimer);
      asr.maxTimer = null;
    }

    function setAsrResult(text, kind) {
      ui.asrResult.classList.remove('empty', 'error');
      if (kind === 'empty') { ui.asrResult.textContent = text || '—'; ui.asrResult.classList.add('empty'); return; }
      if (kind === 'error') { ui.asrResult.textContent = text; ui.asrResult.classList.add('error'); return; }
      ui.asrResult.textContent = text;
    }

    async function startAsr() {
      if (asr.recording || asr.pending || asr.recognition) return;
      // Не меняем захват и не прерываем запрос: только запрещаем старому
      // ответу перезаписать начатую позже пробу.
      asr.resultRevision++;

      if (app.cfg.asr === 'fake') {
        unlockAudio();
        return startBrowserAsr();
      }
      if (!micSupported) {
        setAsrResult(
          window.isSecureContext
            ? 'Браузер не поддерживает захват микрофона.'
            : 'Микрофон доступен только по HTTPS или с localhost.',
          'error'
        );
        return;
      }

      const token = ++asr.token;
      const needOpen = !capture.processor || !micTracksLive(micStream.stream);
      asr.pending = true;
      updateAsrUi();
      if (needOpen) setAsrResult('Открываю микрофон…', 'empty');

      let ctx = null;
      try {
        const opened = await ensureCaptureOpen();
        ctx = opened.ctx;
        if (token !== asr.token || !asr.pending || app.mode !== 'asr') {
          if (token === asr.token) asr.pending = false;
          stopCaptureIfIdle();
          updateAsrUi();
          return;
        }
      } catch (err) {
        if (token !== asr.token) return;
        asr.pending = false;
        stopCaptureIfIdle();
        updateAsrUi();
        setAsrResult('Микрофон не запустился: ' + (err.message || err.name) + ' [' + asrDiag(ctx) + ']', 'error');
        return;
      }

      asr.chunks = [];
      clearAsrTimers();
      asr.pending = false;
      asr.recording = true;
      updateAsrUi();

      asr.maxTimer = setTimeout(() => {
        if (!asr.recording) return;
        stopAsrAndSend();
      }, ASR_MAX_MS);

      setTimeout(() => {
        if (token === asr.token && asr.recording && ctx && ctx.state !== 'running') {
          tryResumeAudioContext(ctx, 250).then(() => {
            updateAsrUi();
            if (token === asr.token && asr.recording && ctx.state !== 'running') {
              setAsrResult('Браузер приостановил звук (' + ctx.state + ') — нажмите кнопку ещё раз', 'error');
            }
          });
        }
      }, 950);

      setAsrResult('Говорите; нажмите ещё раз, чтобы остановить запись и распознать её', 'empty');
    }

    function stopAsrCapture() {
      asr.token++;
      clearAsrTimers();
      asr.pending = false;
      asr.recording = false;
      if (asr.recognition) {
        const rec = asr.recognition;
        asr.recognition = null;
        try { rec.abort(); } catch { /* уже */ }
      }
      ui.asrMicBtn.style.removeProperty('--level');
      stopCaptureIfIdle();
      updateAsrUi();
    }

    async function stopAsrAndSend() {
      if (asr.pending && !asr.recording) {
        stopAsrCapture();
        setAsrResult('Запись отменена', 'empty');
        return;
      }
      if (!asr.recording) return;

      // Web Speech API управляет собственным потоком и завершает распознавание
      // асинхронно через onend; не вызываем abort при обычной остановке.
      if (asr.recognition) {
        const rec = asr.recognition;
        clearAsrTimers();
        asr.recording = false;
        updateAsrUi();
        setAsrResult('Завершаю распознавание в браузере…', 'empty');
        try { rec.stop(); } catch (err) {
          asr.recognition = null;
          setAsrResult('Ошибка остановки: ' + err.message, 'error');
        }
        return;
      }
      stopAsrCapture();

      const total = asr.chunks.reduce((n, c) => n + c.length, 0);
      if (total < SAMPLE_RATE * MIN_AUDIO_SEC) {
        setAsrResult('Слишком короткая запись: нажмите и говорите фразу целиком', 'error');
        return;
      }

      const pcm = new Int16Array(total);
      let offset = 0;
      asr.chunks.forEach((chunk) => { pcm.set(chunk, offset); offset += chunk.length; });
      const dur = (total / SAMPLE_RATE).toFixed(1) + ' с';
      asr.chunks = [];

      setAsrResult('Распознаю…', 'empty');
      const resultRevision = asr.resultRevision;
      const startedAt = performance.now();
      try {
        const reply = await api('/debug/asr', {
          method: 'POST',
          headers: { 'Content-Type': 'audio/pcm' },
          body: new Blob([pcm.buffer], { type: 'audio/pcm' }),
        });
        if (resultRevision !== asr.resultRevision) return;
        const serverMs = Math.round(performance.now() - startedAt);
        const text = reply.text || reply.recognized || '';
        console.debug('[asr] проба:', { ms: reply.ms, serverMs, dur });
        if (!text) {
          setAsrResult('Ничего не распознано — тишина в записи?', 'error');
          return;
        }
        setAsrResult(text);
        addAsrHistory(text, app.cfg.asr || 'asr', dur);
      } catch (err) {
        if (resultRevision === asr.resultRevision) {
          setAsrResult('Ошибка распознавания: ' + err.message, 'error');
        }
      }
    }

    function startBrowserAsr() {
      const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (!Recognition) {
        setAsrResult('ASR на сервере выключен (fake), а браузер не поддерживает Web Speech API.', 'error');
        return;
      }
      const r = new Recognition();
      r.lang = 'ru-RU';
      r.continuous = true;
      r.interimResults = false;
      let text = '';
      let hadError = false;
      asr.recognition = r;
      asr.recording = true;
      updateAsrUi();
      setAsrResult('Слушаю (браузер). Нажмите ещё раз для остановки.', 'empty');
      r.onresult = (e) => {
        if (asr.recognition !== r) return;
        const parts = [];
        for (let i = 0; i < e.results.length; i++) {
          if (e.results[i].isFinal) parts.push(e.results[i][0].transcript.trim());
        }
        text = parts.join(' ').trim();
        if (text) setAsrResult(text);
      };
      r.onerror = (e) => {
        if (asr.recognition !== r) return;
        hadError = true;
        setAsrResult('Ошибка: ' + e.error, 'error');
      };
      r.onend = () => {
        if (asr.recognition !== r) return;
        asr.recognition = null;
        asr.recording = false;
        clearAsrTimers();
        updateAsrUi();
        if (text) {
          setAsrResult(text);
          addAsrHistory(text, 'браузер', '');
        } else if (!hadError) {
          setAsrResult('Ничего не распознано', 'empty');
        }
      };
      try {
        r.start();
        asr.maxTimer = setTimeout(() => {
          if (asr.recognition === r && asr.recording) stopAsrAndSend();
        }, ASR_MAX_MS);
      } catch (err) {
        asr.recognition = null;
        asr.recording = false;
        updateAsrUi();
        setAsrResult('Ошибка запуска: ' + err.message, 'error');
      }
    }

    function addAsrHistory(text, engine, dur) {
      const empty = ui.asrHistory.querySelector('.history-empty');
      if (empty) empty.remove();

      const item = document.createElement('div');
      item.className = 'history-item';
      const time = new Date().toLocaleTimeString('ru-RU', { hour12: false });
      item.innerHTML =
        '<div class="h-body">' +
          '<div class="h-text">' + escapeHtml(text) + '</div>' +
          '<div class="h-meta">' +
            '<span>' + escapeHtml(engine) + '</span>' +
            (dur ? '<span>' + escapeHtml(dur) + '</span>' : '') +
            '<span>' + time + '</span>' +
          '</div>' +
        '</div>';
      ui.asrHistory.prepend(item);
      while (ui.asrHistory.children.length > 40) ui.asrHistory.lastElementChild.remove();
    }

    ui.asrMicBtn.addEventListener('click', () => {
      if (asr.recording || asr.pending) {
        stopAsrAndSend();
        return;
      }
      prepareAudioContextSync(true);
      startAsr().catch((err) => setAsrResult('Микрофон: ' + err.message, 'error'));
    });

    /* =========================================================
       Инициализация
       ========================================================= */
    setMode(localStorage.getItem('mode') || 'call');
    refreshLiveView();
    updateTtsPlayBtn();
    updateAsrUi();
    updateVoiceToggleBtn();
    refreshMicDevices();
    refreshMicPermission();
    resumeAudioOnGesture();

    // Запрашиваем доступ заранее, чтобы устройство успело прогреться до звонка.
    if (micSupported) {
      holdStandMic();
    } else {
      renderStandMic();
      showStatus(window.isSecureContext
        ? 'Браузер не поддерживает захват микрофона.'
        : 'Микрофон доступен только по HTTPS или с localhost.', true);
    }

    loadConfig().catch((err) => showStatus('Не удалось загрузить /debug/config: ' + err.message, true));
