'use strict';

    /* =========================================================
       Композер
       ========================================================= */
    function refreshComposer() {
      const active = inCall();
      const locked = composerLocked();
      const micLive = isCallMicLive();
      const micPending = isCallMicPending();
      const hasText = Boolean(ui.input.value.trim());

      ui.composerRow.classList.toggle('locked', !active || locked);
      ui.input.disabled = !active || locked;
      ui.input.readOnly = false;
      ui.input.placeholder = !active
        ? 'Реплика звонящего…'
        : app.busy
          ? 'Инициализация звонка…'
          : app.ending
            ? 'Завершение звонка…'
            : micPending
              ? 'Открываю микрофон…'
              : voice.state === 'thinking'
                ? 'Распознаю реплику…'
                : micLive
                  ? 'Говорите — реплика уйдёт сама после паузы'
                  : 'Реплика звонящего (микрофон выключен)…';

      ui.sendBtn.disabled = !active || locked || !hasText;
      ui.sendBtn.title = 'Отправить';

      ui.micBtn.disabled = !active || app.ending;
      ui.micBtn.title = micPending
        ? 'Открываю микрофон — нажмите, чтобы выключить'
        : micLive
          ? 'Микрофон включён — нажмите, чтобы выключить'
          : 'Микрофон выключен — нажмите, чтобы включить';

      ui.quickChips.forEach((chip) => { chip.disabled = !active || locked; });
      updateVoiceToggleBtn();
    }

    function submitComposer() {
      if (!inCall() || composerLocked()) return;
      const text = ui.input.value.trim();
      if (!text) return;
      clearInput();
      ui.input.focus();
      sendText(text);
    }

    ui.startCallBtn.addEventListener('click', startCall);
    ui.hangupBtn.addEventListener('click', () => hangup());
    ui.newCallBtn.addEventListener('click', resetToHero);
    ui.downloadLogBtn.addEventListener('click', downloadTranscript);

    ui.sendBtn.addEventListener('click', submitComposer);
    ui.input.addEventListener('input', autosizeInput);
    ui.input.addEventListener('keydown', (e) => {
      if (e.isComposing || e.keyCode === 229) return;
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        if (!composerLocked()) submitComposer();
      }
    });
    ui.quickChips.forEach((chip) => {
      chip.addEventListener('click', () => {
        if (inCall() && !composerLocked()) sendText(chip.dataset.chip);
      });
    });
    ui.micBtn.addEventListener('click', () => {
      toggleCallMic();
    });
    ui.stopSpeakBtn.addEventListener('click', () => {
      stopSpeech();
      if (inCall() && !app.ending) setVoiceState('listening');
      focusInput();
    });

    /* =========================================================
       Проба TTS (/debug/tts)
       ========================================================= */
    let ttsPlaying = false;
    let ttsRequestId = 0;
    let ttsPlaybackSeq = null;

    function cancelTtsProbe() {
      if (!ttsPlaying) return;
      ++ttsRequestId;
      ttsPlaying = false;
      // Не останавливаем озвучку звонка, если она уже сменила пробу.
      if (ttsPlaybackSeq !== null && speechSeq === ttsPlaybackSeq) stopSpeech();
      ttsPlaybackSeq = null;
      updateTtsPlayBtn();
      showTtsStatus('Остановлено');
    }

    function updateTtsPlayBtn() {
      ui.ttsPlayLabel.textContent = ttsPlaying ? 'Остановить' : 'Озвучить';
    }

    async function playTts() {
      if (ttsPlaying) {
        cancelTtsProbe();
        return;
      }
      const text = ui.ttsInput.value.trim();
      if (!text) return;
      const requestId = ++ttsRequestId;
      unlockAudio();
      showTtsStatus('');

      const body = { text: text };
      if (app.ttsSpeaker) body.speaker = app.ttsSpeaker;

      try {
        ttsPlaying = true;
        updateTtsPlayBtn();
        const tts = await api('/debug/tts', postJson(body));
        // Остановленный или заменённый запрос не должен запускать озвучивание.
        if (requestId !== ttsRequestId) return;
        addTtsHistory(text, tts);
        const bytes = tts.audio_b64 ? Math.round(tts.audio_b64.length * 0.75) : 0;
        showTtsStatus(
          tts.audio_b64
            ? 'Синтез: ' + (tts.audio_mime || '?') + ' · ' + Math.round(bytes / 1024) + ' КБ · играю'
            : 'Сервер вернул пустое аудио — читаю голосом браузера',
          !tts.audio_b64
        );
        const playback = speak(
          { text: tts.spoken || text, audio_b64: tts.audio_b64, audio_mime: tts.audio_mime },
          'Проба синтеза'
        );
        ttsPlaybackSeq = speechSeq;
        const result = await playback;
        if (requestId !== ttsRequestId) return;
        if (result && result.interrupted) {
          showTtsStatus('Остановлено');
        } else if (result && result.ok === false) {
          showTtsStatus('Звука нет: ' + result.reason, true);
        } else if (result && result.fallback) {
          showTtsStatus('Серверное аудио не пошло (' + result.fallback + ') — прочитал голосом браузера', true);
        } else if (tts.audio_b64) {
          showTtsStatus('Озвучено: ' + (tts.audio_mime || '?') + ' · ' + Math.round(bytes / 1024) + ' КБ');
        } else {
          showTtsStatus('Озвучено голосом браузера');
        }
      } catch (err) {
        if (requestId === ttsRequestId) showTtsStatus('Ошибка синтеза: ' + err.message, true);
      } finally {
        if (requestId === ttsRequestId) {
          ttsPlaying = false;
          ttsPlaybackSeq = null;
          updateTtsPlayBtn();
        }
      }
    }

    function addTtsHistory(text, tts) {
      const empty = ui.ttsHistory.querySelector('.history-empty');
      if (empty) empty.remove();

      const item = document.createElement('div');
      item.className = 'history-item';
      const bytes = tts.audio_b64 ? Math.round(tts.audio_b64.length * 0.75 / 1024) + ' КБ' : 'без аудио';
      const voice = [app.cfg.tts, tts.speaker || app.ttsSpeaker, tts.audio_mime, bytes].filter(Boolean).join(' · ');
      const spokenAs = tts.spoken && tts.spoken !== text ? 'читаю как: «' + tts.spoken + '»' : '';
      const time = new Date().toLocaleTimeString('ru-RU', { hour12: false });
      item.innerHTML =
        '<div class="h-body">' +
          '<div class="h-text">' + escapeHtml(text) + '</div>' +
          '<div class="h-meta">' +
            '<span>' + escapeHtml(voice) + '</span>' +
            (spokenAs ? '<span>' + escapeHtml(spokenAs) + '</span>' : '') +
            '<span>' + time + '</span>' +
          '</div>' +
        '</div>' +
        '<button type="button" title="Переозвучить" aria-label="Переозвучить">' +
          '<svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor"><polygon points="6 4 20 12 6 20"/></svg>' +
        '</button>';
      item.querySelector('button').addEventListener('click', () => {
        ui.ttsInput.value = text;
        playTts();
      });
      ui.ttsHistory.prepend(item);
      while (ui.ttsHistory.children.length > 40) ui.ttsHistory.lastElementChild.remove();
    }

    ui.ttsPlayBtn.addEventListener('click', playTts);
    ui.ttsInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); playTts(); }
    });
