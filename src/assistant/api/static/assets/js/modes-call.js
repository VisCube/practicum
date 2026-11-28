'use strict';

    /* =========================================================
       Переключение режимов
       ========================================================= */
    function setMode(mode) {
      if (!['call', 'tts', 'asr'].includes(mode)) mode = 'call';
      const prev = app.mode;
      if (prev === 'tts' && mode !== 'tts') cancelTtsProbe();
      if (prev === 'call' && mode !== 'call') {
        abortUtterance(true);
        ui.micBtn.style.removeProperty('--level');
      }
      if (prev === 'asr' && mode !== 'asr' && (asr.recording || asr.pending || asr.recognition)) {
        stopAsrCapture();
      }
      app.mode = mode;
      localStorage.setItem('mode', mode);
      ui.modeTabs.forEach((tab) => {
        const active = tab.dataset.mode === mode;
        tab.classList.toggle('on', active);
        tab.setAttribute('aria-pressed', String(active));
      });
      document.querySelectorAll('[data-view]').forEach((view) => {
        view.hidden = view.dataset.view !== mode;
      });
      refreshModeNav();
      if (mode === 'call' && prev !== 'call' && inCall() && !app.ending && app.micEnabled) {
        micStream.voicedMs = 0;
        micStream.lastVoiceAt = 0;
        micStream.floor = 0;
        micStream.preroll = [];
        micStream.prerollBytes = 0;
        micStream.lastLevelAt = 0;
        if (capture.processor && micTracksLive(micStream.stream) && audioContextUsable(capture.ctx)) {
          tryResumeAudioContext(capture.ctx, 200);
          updateMicButton();
          if (!app.busy && !app.speaking && voice.state !== 'thinking') {
            setVoiceState('listening');
          }
        } else if (!micStream.pending && !capture.openingPromise) {
          prepareAudioContextSync(true);
          openCallMic({ allowPrompt: true });
        }
      }
    }

    function refreshModeNav() {
      const callActive = Boolean(app.callId);
      ui.modeTabs.forEach((tab) => {
        tab.disabled = false;
        tab.title = '';
      });
      ui.callTabLive.hidden = !callActive;
    }

    ui.modeTabs.forEach((tab) => tab.addEventListener('click', () => {
      if (tab.disabled) return;
      setMode(tab.dataset.mode);
    }));

    /* =========================================================
       Логика звонка
       ========================================================= */
    let callTimerStartedAt = null;
    function updateCallTimer() {
      if (callTimerStartedAt === null) return;
      app.seconds = Math.max(0, Math.floor((Date.now() - callTimerStartedAt) / 1000));
      ui.liveTimer.textContent = fmtTime(app.seconds);
    }
    function startCallTimer() {
      stopCallTimer();
      app.seconds = 0;
      ui.liveTimer.textContent = '00:00';
      callTimerStartedAt = Date.now();
      app.timer = setInterval(updateCallTimer, 1000);
    }
    function stopCallTimer() {
      updateCallTimer();
      callTimerStartedAt = null;
      if (app.timer) {
        clearInterval(app.timer);
        app.timer = null;
      }
    }

    function setBusy(value) {
      app.busy = value;
      ui.startCallBtn.disabled = value;
      refreshComposer();
    }

    function refreshLiveView() {
      // Экран звонка живёт до явного выхода: после завершения разговора
      // пользователь остаётся в нём (с транскриптом и логом), а не выкидывается
      // на главный экран автоматически.
      const live = app.sessionActive;
      ui.callHero.hidden = live;
      ui.callLive.hidden = !live;

      const hasCall = Boolean(app.callId);
      ui.hangupBtn.hidden = !hasCall;
      ui.composer.hidden = !hasCall;
      const showEndedBar = live && app.callStarted && !hasCall;
      ui.callEndedBar.hidden = !showEndedBar;

      ui.phoneInput.disabled = live;
      ui.phonePresets.querySelectorAll('button').forEach((btn) => { btn.disabled = live; });
      ui.livePhone.textContent = app.phone || '';
      ui.liveDot.className = 'dot ' + (inCall() ? 'live' : hasCall ? 'hold' : '');

      if (showEndedBar) {
        const reason = app.endedReason || 'трубка положена';
        ui.endedReason.textContent = reason + ' · ' + fmtTime(app.seconds);
      }
      refreshModeNav();
      refreshComposer();
    }

    function resetToHero() {
      leaveCall();
    }
