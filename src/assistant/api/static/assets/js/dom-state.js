    'use strict';

    /* =========================================================
       DOM
       ========================================================= */
    const $ = (sel) => document.querySelector(sel);
    const ui = {
      modeTabs: document.querySelectorAll('#modeNav [data-mode]'),
      callTabLive: $('#callTabLive'),
      themeBtn: $('#themeBtn'),
      settingsBtn: $('#settingsBtn'),
      settingsPopover: $('#settingsPopover'),

      voiceField: $('#voiceField'),
      voiceSelect: $('#voiceSelect'),
      micSelect: $('#micSelect'),
      audioDebugToggle: $('#audioDebugToggle'),
      presenterToggle: $('#presenterToggle'),
      micGrantBtn: $('#micGrantBtn'),
      micHint: $('#micHint'),
      cfgLlmWrap: $('#cfg-llm-wrap'),
      cfgUiBuild: $('#cfg-uibuild'),
      cfgChannel: $('#cfg-channel'),

      callHero: $('#callHero'),
      callLive: $('#callLive'),
      phoneInput: $('#phoneInput'),
      phonePresets: $('#phonePresets'),
      startCallBtn: $('#startCallBtn'),
      heroStatus: $('#heroStatus'),

      liveDot: $('#liveDot'),
      livePhone: $('#livePhone'),
      liveTimer: $('#liveTimer'),
      hangupBtn: $('#hangupBtn'),
      transcript: $('#transcript'),
      thread: $('#thread'),

      composer: $('#composer'),
      composerRow: $('#composerRow'),
      speakingBar: $('#speakingBar'),
      speakingLabel: $('#speakingLabel'),
      stopSpeakBtn: $('#stopSpeakBtn'),
      quickChips: document.querySelectorAll('#quickChips [data-chip]'),
      voiceToggleBtn: $('#voiceToggleBtn'),
      input: $('#input'),
      micBtn: $('#micBtn'),
      sendBtn: $('#sendBtn'),
      status: $('#status'),

      callEndedBar: $('#callEndedBar'),
      endedReason: $('#endedReason'),
      downloadLogBtn: $('#downloadLogBtn'),
      newCallBtn: $('#newCallBtn'),

      ttsLead: $('#ttsLead'),
      ttsInput: $('#ttsInput'),
      ttsVoiceSelect: $('#ttsVoiceSelect'),
      ttsPlayBtn: $('#ttsPlayBtn'),
      ttsPlayLabel: $('#ttsPlayLabel'),
      ttsStatus: $('#ttsStatus'),
      ttsHistory: $('#ttsHistory'),

      asrLead: $('#asrLead'),
      asrMicBtn: $('#asrMicBtn'),
      asrState: $('#asrState'),
      asrResult: $('#asrResult'),
      asrHistory: $('#asrHistory'),
    };

    const UI_BUILD = 'barge-50-reply-llm';
    console.info('[ui] страница загружена, клиент ' + UI_BUILD);
    function setPresenterMode(enabled) {
      document.documentElement.classList.toggle('presenter-mode', enabled);
      ui.presenterToggle.checked = enabled;
    }
    setPresenterMode(localStorage.getItem('presenterMode') === 'true');
    ui.presenterToggle.addEventListener('change', () => {
      setPresenterMode(ui.presenterToggle.checked);
      localStorage.setItem('presenterMode', String(ui.presenterToggle.checked));
    });

    // Только уровень логирования — граф и обработка звука не изменяются.
    ui.audioDebugToggle.checked = localStorage.getItem('audioDebug') === 'true';
    ui.audioDebugToggle.addEventListener('change', () => {
      localStorage.setItem('audioDebug', String(ui.audioDebugToggle.checked));
    });
    function audioDebug(...args) {
      if (ui.audioDebugToggle.checked) console.info(...args);
    }

    window.addEventListener('unhandledrejection', (e) => showStatus('JS: ' + (e.reason?.message || e.reason), true));
    window.addEventListener('error', (e) => showStatus('JS: ' + e.message, true));

    /* =========================================================
       Состояние
       ========================================================= */
    const app = {
      cfg: {},
      mode: 'call',
      callId: null,
      phone: '',
      ended: false,
      ending: false,
      endedReason: '',
      busy: false,
      speaking: false,
      statusError: false,
      micEnabled: false,
      ttsSpeaker: null,
      voiceOut: localStorage.getItem('voiceOut') !== 'false',
      sessionActive: false,
      callStarted: false,
      seconds: 0,
      timer: null,
    };

    // Явно отображаем удержание устройства даже когда запись не ведётся.
    const standMic = { keep: false, pending: false, token: 0 };
    const micSupported = Boolean(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
    const mobileMq = matchMedia('(max-width: 720px)');

    const inCall = () => Boolean(app.callId) && !app.ended;
    const micCanOpen = () => app.sessionActive && !app.ended && !app.ending && app.micEnabled;
    const micListening = () => app.mode === 'call' && micCanOpen() && Boolean(app.callId)
      && voice.ready && !app.busy;
    function isBotSpeaking() {
      if (app.speaking) return true;
      if (speaker.el && !speaker.el.paused && !speaker.el.ended) return true;
      if ('speechSynthesis' in window && app.callId && (speechSynthesis.speaking || speechSynthesis.pending)) return true;
      return false;
    }
    const composerLocked = () => app.busy || app.ending;
