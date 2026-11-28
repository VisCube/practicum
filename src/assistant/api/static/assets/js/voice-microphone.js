'use strict';

    /* =========================================================
       Озвучка
       ========================================================= */
    localStorage.removeItem('bargeIn');

    function updateVoiceToggleBtn() {
      ui.voiceToggleBtn.classList.toggle('off', !app.voiceOut);
      ui.voiceToggleBtn.title = app.voiceOut
        ? 'Озвучка включена — нажмите, чтобы выключить'
        : 'Озвучка выключена — нажмите, чтобы включить';
    }
    ui.voiceToggleBtn.addEventListener('click', () => {
      app.voiceOut = !app.voiceOut;
      localStorage.setItem('voiceOut', String(app.voiceOut));
      if (!app.voiceOut) stopSpeech();
      if (inCall()) voiceSend({ t: 'config', audio: app.voiceOut });
      updateVoiceToggleBtn();
      refreshComposer();
    });

    /* =========================================================
       Микрофон и выбор устройства
       ========================================================= */
    const mic = {
      deviceId: localStorage.getItem('micDeviceId') || '',
      savedLabel: localStorage.getItem('micDeviceLabel') || '',
      label: localStorage.getItem('micDeviceLabel') || 'По умолчанию (системный)',
      devices: [],
      granted: false,
      denied: false,
      permission: 'unknown',        // granted | prompt | denied | unknown
      activeLabel: '',
      activeSettings: null,
    };

    // Отслеживаем состояние разрешения; запрос запускается при загрузке страницы.
    async function refreshMicPermission() {
      if (!navigator.permissions || !navigator.permissions.query) return;
      try {
        const status = await navigator.permissions.query({ name: 'microphone' });
        mic.permission = status.state;
        audioDebug('[mic diag] разрешение: ' + status.state + ', от загрузки ' + Math.round(performance.now()) + ' мс');
        status.addEventListener('change', () => {
          audioDebug('[mic diag] разрешение изменилось: ' + status.state + ', от загрузки ' + Math.round(performance.now()) + ' мс');
          mic.permission = status.state;
          if (status.state === 'granted' && micCanOpen()) openCallMic();
        });
      } catch { /* Firefox/Safari могут не знать про микрофон — тогда узнаем по факту */ }
    }
    const micReadyToOpen = () => mic.permission === 'granted' || mic.permission === 'unknown';

    function renderMicHint(text, isErr) {
      ui.micHint.hidden = !text;
      ui.micHint.textContent = text || '';
      ui.micHint.classList.toggle('err', Boolean(isErr));
    }

    async function refreshMicDevices() {
      if (!micSupported) {
        ui.micSelect.disabled = true;
        ui.micGrantBtn.hidden = true;
        renderMicHint(
          window.isSecureContext
            ? 'Браузер не поддерживает захват микрофона'
            : 'Микрофон доступен только по HTTPS или с localhost',
          true
        );
        return;
      }

      try {
        const all = await navigator.mediaDevices.enumerateDevices();
        const inputs = all.filter((d) => d.kind === 'audioinput' && d.deviceId !== 'communications');
        const named = inputs.some((d) => Boolean(d.label));
        mic.devices = inputs;
        mic.granted = named;

        ui.micSelect.length = 0;
        ui.micSelect.add(new Option('По умолчанию (системный)', ''));
        if (named) {
          inputs.forEach((d, idx) => {
            if (d.deviceId && d.deviceId !== 'default') {
              ui.micSelect.add(new Option(d.label || ('Микрофон ' + (idx + 1)), d.deviceId));
            }
          });
          const options = Array.from(ui.micSelect.options);
          let matched = mic.deviceId
            ? options.find((o) => o.value === mic.deviceId)
            : null;
          // Браузер мог перегенерировать deviceId между сессиями при том же имени устройства
          if (!matched && mic.savedLabel) {
            matched = options.find((o) => o.value && o.textContent === mic.savedLabel) || null;
          }
          if (matched && matched.value) {
            mic.deviceId = matched.value;
            mic.savedLabel = matched.textContent;
            localStorage.setItem('micDeviceId', mic.deviceId);
            localStorage.setItem('micDeviceLabel', mic.savedLabel);
            ui.micSelect.value = mic.deviceId;
          } else {
            ui.micSelect.value = '';
            // Сбрасываем в памяти только если список реальных устройств уже раскрыт,
            // а сохранённого микрофона среди подключённых нет.
            mic.deviceId = '';
          }
        } else if (mic.deviceId) {
          // До первого getUserMedia браузер скрывает список — НЕ затираем mic.deviceId!
          ui.micSelect.add(new Option(mic.savedLabel || 'Сохранённый микрофон', mic.deviceId));
          ui.micSelect.value = mic.deviceId;
        } else {
          ui.micSelect.value = '';
        }

        const selOpt = ui.micSelect.selectedOptions[0];
        mic.label = selOpt ? selOpt.textContent : 'По умолчанию (системный)';

        ui.micGrantBtn.hidden = named && !mic.denied && micTracksLive(micStream.stream);
        if (mic.denied) {
          renderMicHint('Доступ к микрофону заблокирован в браузере', true);
        } else if (mic.activeLabel) {
          renderMicHint('Сейчас используется: ' + mic.activeLabel, false);
        } else if (!named) {
          renderMicHint('Нажмите «Подключить / обновить», чтобы выбрать микрофон', false);
        } else {
          renderMicHint('', false);
        }
      } catch {
        renderMicHint('Не удалось получить список аудиоустройств', true);
      }
    }

    // Сохраняем ранее выбранную обработку, чтобы удаление настройки
    // из интерфейса не меняло звучание микрофона.
    function micAudioConstraints() {
      const processed = localStorage.getItem('micProcessing') !== 'raw';
      return { channelCount: 1, echoCancellation: processed, noiseSuppression: processed, autoGainControl: processed };
    }

    async function requestMicPermission() {
      await holdStandMic();
      await refreshMicDevices();
    }

    ui.micGrantBtn.addEventListener('click', requestMicPermission);

    ui.micSelect.addEventListener('change', () => {
      mic.deviceId = ui.micSelect.value || '';
      const opt = ui.micSelect.selectedOptions[0];
      mic.label = opt ? opt.textContent : 'По умолчанию (системный)';
      if (mic.deviceId) {
        mic.savedLabel = mic.label;
        localStorage.setItem('micDeviceId', mic.deviceId);
        localStorage.setItem('micDeviceLabel', mic.savedLabel);
      } else {
        mic.savedLabel = '';
        localStorage.removeItem('micDeviceId');
        localStorage.removeItem('micDeviceLabel');
      }

      const reopenStandMic = standMic.keep;
      const reopenCallMic = inCall() && !app.ending && app.micEnabled;
      const reopenAsr = app.mode === 'asr' && Boolean(asr.recording || asr.pending);
      abortUtterance(true);
      closeCallMic();
      if (asr.recording || asr.pending) stopAsrCapture();
      ++standMic.token;
      standMic.pending = false;
      teardownCapture();
      renderStandMic();
      if (reopenStandMic) { standMic.keep = false; holdStandMic(); }
      if (reopenCallMic || reopenAsr) prepareAudioContextSync(true);
      if (reopenCallMic && micCanOpen()) openCallMic({ allowPrompt: true });
      if (reopenAsr) startAsr().catch((err) => setAsrResult('Микрофон: ' + err.message, 'error'));
    });

    if (micSupported && navigator.mediaDevices.addEventListener) {
      navigator.mediaDevices.addEventListener('devicechange', () => refreshMicDevices());
    }

    async function timedGetUserMedia(constraints, label) {
      const start = performance.now();
      audioDebug('[mic diag] getUserMedia начало: ' + label
        + ', разрешение=' + mic.permission + ', от загрузки ' + Math.round(start) + ' мс');
      try {
        const stream = await navigator.mediaDevices.getUserMedia(constraints);
        audioDebug('[mic diag] getUserMedia успех: ' + label + ', ожидание '
          + Math.round(performance.now() - start) + ' мс (включая ожидание разрешения)');
        return stream;
      } catch (err) {
        console.warn('[mic diag] getUserMedia ошибка: ' + label + ', ожидание '
          + Math.round(performance.now() - start) + ' мс, ' + (err.name || '') + ': ' + (err.message || ''));
        throw err;
      }
    }

    async function micGetUserMedia() {
      const base = micAudioConstraints();
      if (mic.deviceId) {
        try {
          const stream = await timedGetUserMedia({
            audio: Object.assign({}, base, { deviceId: { exact: mic.deviceId } }),
          }, 'выбранное устройство');
          mic.denied = false;
          if (!mic.granted) refreshMicDevices();
          return stream;
        } catch (err) {
          if (err.name === 'OverconstrainedError' || err.name === 'NotFoundError') {
            mic.deviceId = '';
            localStorage.removeItem('micDeviceId');
            await refreshMicDevices();
          } else {
            if (err.name === 'NotAllowedError') mic.denied = true;
            throw err;
          }
        }
      }
      try {
        const stream = await timedGetUserMedia({ audio: base }, 'системное устройство');
        mic.denied = false;
        if (!mic.granted) refreshMicDevices();
        return stream;
      } catch (err) {
        if (err.name === 'NotAllowedError') mic.denied = true;
        throw err;
      }
    }
