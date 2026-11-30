'use strict';

    /* =========================================================
       Голосовой канал звонка: одно WS-соединение на звонок
       ========================================================= */
    const voice = {
      ws: null,
      ready: false,
      callId: null,
      state: 'idle',        // idle | listening | thinking | speaking
      dialogState: 'topic', // greeting | topic | identify | slots | confirm | done | transferred
      turn: 0,
      generation: 0,
      initCard: null,
      startAt: 0,
      reconnectTried: false,
      reconnectAttempts: 0,
      reconnectTimer: null,
      pingTimer: null,
    };

    const WS_RECONNECT_DELAYS_MS = [1000, 2000, 3500, 5000, 7000];

    const WS_OPEN_TIMEOUT_MS = 5000;
    const WS_READY_TIMEOUT_MS = 10000;
    const WS_HEARTBEAT_INTERVAL_MS = 15000;
    const WS_HEARTBEAT_TIMEOUT_MS = 60000;
    // ~8 секунд моно PCM16/16 кГц. Не накапливаем неограниченную очередь.
    const WS_MAX_AUDIO_BUFFER_BYTES = 256 * 1024;

    function setChannelLabel(kind) {
      if (!ui.cfgChannel) return;
      ui.cfgChannel.textContent = kind === 'ws' ? 'WebSocket' : '—';
      ui.cfgChannel.title = kind === 'ws' ? 'Одно соединение WS /ws/call на звонок' : '';
    }

    function voiceSend(payload) {
      if (!voice.ws || voice.ws.readyState !== WebSocket.OPEN) return false;
      try {
        voice.ws.send(JSON.stringify(payload));
        return true;
      } catch (err) {
        console.warn('[ws] отправка не удалась', err && err.message);
        return false;
      }
    }

    function voiceSendBytes(int16) {
      if (!voice.ws || voice.ws.readyState !== WebSocket.OPEN) {
        voice.audioSendError = 'Голосовой канал недоступен';
        return false;
      }
      if (voice.ws.bufferedAmount + int16.byteLength > WS_MAX_AUDIO_BUFFER_BYTES) {
        voice.audioSendError = 'Очередь аудио переполнена — проверьте соединение';
        return false;
      }
      try {
        // Передаём именно представление, не весь лежащий под ним ArrayBuffer.
        voice.ws.send(int16);
        return true;
      } catch (err) {
        voice.audioSendError = 'Не удалось отправить аудио';
        console.warn('[ws] аудио не ушло', err && err.message);
        return false;
      }
    }

    function setVoiceState(state) {
      voice.state = state;
      const micOn = isCallMicLive();
      const labels = {
        listening: micOn ? 'Слушаю… говорите' : '',
        thinking: 'Распознаю…',
        speaking: 'Бот говорит',
        idle: '',
      };
      if (inCall()) {
        ui.liveDot.className = 'dot ' + (state === 'idle' ? 'hold' : 'live');
      }
      if (state !== 'speaking' && !app.statusError && !app.ending && !app.busy) {
        showStatus(labels[state] || '');
      }
      refreshComposer();
    }

    function duckSpeech(early) {
      if (!app.speaking || speaker.ducked) return false;
      if (!speaker.el && !speaker.gain) return false;
      speaker.ducked = true;
      speaker.duckEarly = Boolean(early);
      speaker.duckStartedAt = Date.now();
      micStream.duckMs = 0;
      micStream.lastDuckVoiceAt = speaker.duckStartedAt;
      rampSpeaker(DUCK_LEVEL, DUCK_FADE_MS);
      if (speaker.el && !speaker.gain) {
        setTimeout(() => {
          const el = speaker.el;
          if (el && el.volume > DUCK_LEVEL + 0.3) {
            speaker.volumeLocked = true;
            audioDebug('[barge] громкость элемента недоступна (iOS?) — решаю быстрее');
          }
        }, DUCK_FADE_MS + 60);
      }
      audioDebug('[barge] бот присел до ' + Math.round(DUCK_LEVEL * 100)
        + '% — слушаю: продолжать или уступать');
      return true;
    }

    function unduckSpeech() {
      if (!speaker.ducked) return;
      speaker.ducked = false;
      micStream.duckMs = 0;
      micStream.duckCooldownUntil = Date.now() + DUCK_RETRY_MS;
      rampSpeaker(1, DUCK_RESUME_MS);
      audioDebug('[barge] короткая вставка — бот договаривает');
    }

    function softBarge() {
      if (!app.speaking) return;
      const playedMs = speechPlayedMs();
      fadeInterruptionAtPause(150);
      endSpeaking();
      voice.generation++;
      voiceSend({ t: 'barge', turn: voice.turn, played_ms: playedMs });
      record('— Перебивание: бот уступил');
      setVoiceState('listening');
      micStream.lastVoiceAt = Date.now();
      if (!micStream.streaming) startUtterance();
    }

    function voiceUrl() {
      const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
      return proto + '//' + location.host + '/ws/call';
    }

    // Принудительное восстановление не ждёт onclose: при полуоткрытом
    // соединении браузер может очень долго ждать закрывающего handshake.
    function recoverStalledVoice(ws, reason) {
      if (voice.ws !== ws || ws.abandoned || !inCall() || app.ending) return;
      console.warn('[ws] ' + reason + ' — переподключаюсь');
      ws.abandoned = true;
      ws.onclose = null;
      ws.onerror = null;
      ws.onmessage = null;
      clearInterval(voice.pingTimer);
      voice.pingTimer = null;
      voice.ws = null;
      voice.ready = false;
      if (voice.latencies) voice.latencies.clear();
      if (typeof activeTtsStream !== 'undefined' && activeTtsStream && !activeTtsStream.done) stopSpeech();
      abortUtterance(false);
      setChannelLabel(null);
      try { ws.close(); } catch { /* канал уже закрыт */ }
      showStatus('Канал не отвечает, переподключаюсь; последнюю фразу может понадобиться повторить', true);
      reconnectVoice();
    }

    function heartbeatTick(ws, beat) {
      if (voice.ws !== ws || ws.abandoned || !voice.ready || !inCall() || app.ending) return;
      const now = performance.now();
      const delayed = beat.lastTick !== null && now - beat.lastTick > WS_HEARTBEAT_INTERVAL_MS * 2;
      beat.lastTick = now;
      // В фоне или после длительной паузы таймеров не делаем вывод по старому
      // ping: браузер может приостанавливать как таймеры, так и сетевые события.
      if (document.hidden) {
        beat.sentAt = null;
        voiceSend({ t: 'ping' }); // сохраняем прежний keepalive в фоне
        return;
      }
      if (delayed) beat.sentAt = null;
      if (!beat.supported) {
        // Защита совместимости: до первого pong сервер не считаем зависшим.
        voiceSend({ t: 'ping' });
        return;
      }
      if (beat.sentAt !== null && now - beat.sentAt >= WS_HEARTBEAT_TIMEOUT_MS) {
        recoverStalledVoice(ws, 'сервер не ответил на ping');
        return;
      }
      if (beat.sentAt === null) {
        if (!voiceSend({ t: 'ping' })) {
          recoverStalledVoice(ws, 'не удалось отправить ping');
          return;
        }
        beat.sentAt = now;
      }
    }

    function openWsChannel(phone, resumeCallId) {
      return new Promise((resolve, reject) => {
        let settled = false;
        const url = voiceUrl();
        let ws;
        try {
          ws = new WebSocket(url);
        } catch (err) {
          reject(err);
          return;
        }
        ws.binaryType = 'arraybuffer';
        const beat = { supported: false, sentAt: null, lastTick: null };
        voice.ws = ws;
        voice.ready = false;

        const abandon = () => {
          ws.abandoned = true;
          ws.onclose = null;
          ws.onerror = null;
          ws.onmessage = null;
          try { ws.close(); } catch { /* уже */ }
          if (voice.ws === ws) {
            voice.ws = null;
            voice.ready = false;
            clearInterval(voice.pingTimer);
            voice.pingTimer = null;
          }
        };
        const fail = (reason) => {
          if (settled) return;
          settled = true;
          clearTimeout(openTimer);
          clearTimeout(readyTimer);
          abandon();
          reject(new Error(reason));
        };

        const openTimer = setTimeout(() => {
          if (ws.readyState !== WebSocket.OPEN) fail('не удалось открыть WS ' + url);
        }, WS_OPEN_TIMEOUT_MS);
        let readyTimer = null;

        ws.onopen = () => {
          clearTimeout(openTimer);
          const frame = {
            t: 'start',
            phone: phone,
            ui: UI_BUILD,
            audio: app.voiceOut,
            tts_speaker: app.ttsSpeaker || '',
            tts_stream: typeof window !== 'undefined'
              && Boolean((window.AudioContext || window.webkitAudioContext)?.prototype?.createMediaStreamDestination),
          };
          if (resumeCallId) frame.resume_call_id = resumeCallId;
          voiceSend(frame);
          console.info('[ws] канал открыт', url);
          clearInterval(voice.pingTimer);
          voice.pingTimer = setInterval(() => heartbeatTick(ws, beat), WS_HEARTBEAT_INTERVAL_MS);
          readyTimer = setTimeout(() => fail('сервер не ответил на старт звонка'), WS_READY_TIMEOUT_MS);
        };
        ws.onerror = () => fail('не удалось открыть WS ' + url);
        ws.onclose = (event) => {
          if (ws.abandoned || voice.ws !== ws) return;
          console.info('[ws] канал закрыт', event.code, event.reason);
          clearInterval(voice.pingTimer);
          voice.pingTimer = null;
          voice.ws = null;
          voice.ready = false;
          if (voice.latencies) voice.latencies.clear();
          if (typeof activeTtsStream !== 'undefined' && activeTtsStream && !activeTtsStream.done) stopSpeech();
          abortUtterance(false);
          setChannelLabel(null);
          if (!settled) { fail('канал закрылся (' + event.code + ')'); return; }
          if (inCall() && !app.ending) {
            showStatus('Голосовой канал закрылся, переподключаюсь…', true);
            reconnectVoice();
          }
        };
        ws.onmessage = (event) => {
          if (voice.ws !== ws || ws.abandoned || typeof event.data !== 'string') return;
          let message;
          try { message = JSON.parse(event.data); } catch { return; }
          if (message.t === 'pong') {
            beat.supported = true;
            beat.sentAt = null;
          }
          if (message.t === 'ready') {
            clearTimeout(readyTimer);
            voice.callId = message.call_id;
            app.callId = message.call_id;
            voice.ready = true;
            setChannelLabel('ws');
            refreshLiveView();
            updateMicButton();
            if (!settled) { settled = true; resolve({ call_id: message.call_id }); }
          }
          handleVoiceMessage(message);
        };
      });
    }

    function handleShortBargeResult(message) {
      const candidate = voice.shortBargePending;
      if (!candidate || candidate.id !== message.id || candidate.seq !== speechSeq
          || candidate.ws !== voice.ws || !inCall() || app.ending || app.ended) return;
      if (!message.accepted) {
        voice.shortBargePending = null;
        audioDebug('[barge short] не подтверждено ASR');
        return;
      }
      candidate.committing = true;
      if (!voiceSend({ t: 'short_barge_commit', id: candidate.id })) voice.shortBargePending = null;
    }

    function handleShortBargeCommitted(message) {
      const candidate = voice.shortBargePending;
      voice.shortBargePending = null;
      if (!candidate || candidate.id !== message.id || !candidate.committing
          || candidate.seq !== speechSeq || candidate.ws !== voice.ws
          || !inCall() || app.ending || app.ended) return;
      if (app.speaking) {
        fadeInterruptionAtPause(150);
        endSpeaking();
      }
      voice.generation++;
      record('— Короткое перебивание: бот уступил');
      setVoiceState('thinking');
      console.info('[barge short] подтверждено ASR');
    }

    function handleVoiceMessage(message) {
      switch (message.t) {
        case 'ready':
          voice.shortBargeEnabled = message.short_barge_asr === true;
          voice.shortBargePending = null;
          if (message.resumed) {
            setBusy(false);
            showStatus('');
          }
          break;
        case 'asr': {
          const latency = voice.latencies?.get(message.latency_id);
          if (latency) {
            latency.asrAt = performance.now();
            console.info('[latency] конец речи → текст ASR: '
              + Math.round(latency.asrAt - latency.lastVoice) + ' мс');
            if (!message.text) voice.latencies.delete(message.latency_id);
          }
          if (message.text) {
            addBubble('user', message.text, 'распознано: '
              + (app.cfg.asr_model || app.cfg.asr || 'asr'));
            if (!app.ending && !app.speaking) {
              app.statusError = false;
              showStatus('Формирую ответ…');
            }
          } else if (app.cfg.asr === 'fake') {
            showStatus('ASR выключен (ASR_ADAPTER=fake) — укажите cloudru / t-one / vosk или пишите текстом', true);
          } else {
            showStatus('Речь не распознана — попробуйте сказать громче', true);
          }
          break;
        }
        case 'reply': {
          const latency = voice.latencies?.get(message.latency_id);
          if (latency) {
            latency.replyAt = performance.now();
            latency.turn = message.turn;
            latency.timings = message.timings || {};
            if (latency.asrAt !== undefined) {
              console.info('[latency] текст ASR → ответ' + (message.audio_stream ? ' с первым аудио' : '') + ': '
                + Math.round(latency.replyAt - latency.asrAt) + ' мс (ход ' + message.turn + ')');
            }
            if (!message.audio_stream || !app.voiceOut) voice.latencies.delete(message.latency_id);
          }
          app.statusError = false;
          showStatus('');
          if (typeof message.turn === 'number') voice.turn = message.turn;
          if (typeof message.state === 'string' && message.state) voice.dialogState = message.state;
          setBusy(false);
          logTimings(message.timings);
          if (message.audio_stream && Number.isFinite(message.timings?.tts_first_chunk)) {
            console.info('[tts] первый аудиофрагмент: ' + message.timings.tts_first_chunk
              + ' мс от начала синтеза (ход ' + message.turn + ')');
          }

          if (voice.initCard) {
            const elapsedMs = voice.startAt ? Math.round(performance.now() - voice.startAt) : 0;
            resolveCallStartCard(voice.initCard, message, elapsedMs);
            voice.initCard = null;
          }

          const events = message.events || [];
          events.forEach((ev) => {
            if (ev.type === 'tool_call') {
              logRagTiming(ev.payload, message.turn);
              addToolCall(ev.payload);
            }
            else if (ev.type === 'outage_notice') addOutageNotice(ev.payload);
          });
          if (message.text) addBubble('bot', message.text, describeVoicing(message));
          events.forEach((ev) => { if (ev.type === 'appeal_created') addAppealCard(ev.payload); });

          if (message.end_call || message.transfer) {
            const isTransfer = Boolean(message.transfer);
            const endingCallId = app.callId;
            app.ending = true;
            abortUtterance(false);
            closeCallMic();
            refreshComposer();
            setVoiceState('speaking');
            showStatus(isTransfer ? 'Перевод на оператора…' : 'Завершение разговора…');
            const finishEnd = () => {
              // Завершение озвучки старого звонка не должно завершать новый.
              if (!app.sessionActive || app.ended || !app.ending || app.callId !== endingCallId) return;
              hangup(
                isTransfer ? 'Звонок передан оператору' : 'Бот завершил разговор',
                isTransfer ? 'переведён на оператора' : 'бот завершил разговор'
              );
            };
            if (message.text && app.voiceOut) {
              (message.audio_stream ? speakStreaming(message.audio_stream, message.latency_id) :
                speak({ text: message.text, audio_b64: message.audio_b64, audio_mime: message.audio_mime }))
                .finally(finishEnd);
            } else {
              finishEnd();
            }
            break;
          }

          if (message.text && app.voiceOut) {
            setVoiceState('speaking');
            (message.audio_stream ? speakStreaming(message.audio_stream, message.latency_id) :
              speak({ text: message.text, audio_b64: message.audio_b64, audio_mime: message.audio_mime }))
              .finally(() => {
                if (inCall() && !app.ending && !app.speaking) setVoiceState('listening');
                focusInput();
              });
          } else {
            if (inCall() && !app.ending) setVoiceState('listening');
            focusInput();
          }
          break;
        }
        case 'short_barge_result':
          handleShortBargeResult(message);
          break;
        case 'short_barge_committed':
          handleShortBargeCommitted(message);
          break;
        case 'tts_chunk':
          receiveTtsChunk(message);
          break;
        case 'tts_done':
          finishTtsStream(message);
          break;
        case 'state':
          if (app.ending) break;
          if (message.value === 'listening' && app.speaking) break;
          setVoiceState(message.value);
          break;
        case 'barge_ack':
          console.info('[ws] перебивание принято', message);
          break;
        case 'turn_done':
          logTimings(message.timings, 'итог хода ' + message.turn);
          break;
        case 'ended': {
          if (app.ending || app.ended) break;
          const byTransfer = message.reason === 'transfer';
          hangup(
            byTransfer ? 'Звонок передан оператору' : 'Бот завершил разговор',
            byTransfer ? 'переведён на оператора' : 'бот завершил разговор'
          );
          break;
        }
        case 'error':
          setBusy(false);
          if (message.code === 'empty_utterance') {
            if (inCall() && !app.speaking) setVoiceState('listening');
            break;
          }
          console.warn('[ws] ошибка', message);
          showStatus('Ошибка канала: ' + (message.detail || message.code), true);
          if (inCall() && !app.speaking) setVoiceState('listening');
          break;
        case 'pong':
          break;
        default:
          console.debug('[ws] неизвестное сообщение', message);
      }
    }

    function reconnectVoice() {
      if (!inCall() || app.ending || voice.reconnectTried) return;
      if (voice.reconnectAttempts >= WS_RECONNECT_DELAYS_MS.length) {
        showStatus('Голосовой канал не удалось восстановить после нескольких попыток', true);
        return;
      }
      const delay = WS_RECONNECT_DELAYS_MS[voice.reconnectAttempts++];
      voice.reconnectTried = true;
      clearTimeout(voice.reconnectTimer);
      voice.reconnectTimer = setTimeout(() => {
        voice.reconnectTimer = null;
        voice.reconnectTried = false;
        if (!inCall() || app.ending) return;
        const previous = app.callId;
        openWsChannel(app.phone, previous)
          .then(() => {
            voice.reconnectAttempts = 0;
            record('— Канал восстановлен, разговор продолжается');
            showStatus('');
            setVoiceState('listening');
          })
          .catch((err) => {
            if (!inCall() || app.ending) return;
            if (voice.reconnectAttempts < WS_RECONNECT_DELAYS_MS.length) {
              showStatus('Канал недоступен, повторная попытка ('
                + voice.reconnectAttempts + '/' + WS_RECONNECT_DELAYS_MS.length + ')…', true);
              reconnectVoice();
            } else {
              showStatus('Канал не восстановился: ' + err.message, true);
            }
          });
      }, delay);
    }

    function closeVoiceChannel() {
      const ws = voice.ws;
      voice.ws = null;
      voice.ready = false;
      if (voice.latencies) voice.latencies.clear();
      voice.state = 'idle';
      voice.initCard = null;
      voice.reconnectTried = false;
      voice.reconnectAttempts = 0;
      clearTimeout(voice.reconnectTimer);
      voice.reconnectTimer = null;
      clearInterval(voice.pingTimer);
      voice.pingTimer = null;
      setChannelLabel(null);
      if (ws) {
        ws.abandoned = true;
        ws.onclose = null;
        try { ws.close(); } catch { /* уже */ }
      }
      voice.callId = null;
    }

    async function startCall() {
      const cleanPhone = (ui.phoneInput.value || '').replace(/\s+/g, ' ').trim();
      const digits = cleanPhone.replace(/[+()\s-]/g, '');
      if (!/^[+()0-9\s-]+$/.test(cleanPhone) || !/^7[0-9]{10}$/.test(digits)) {
        showStatus('Укажите номер: +7 и ещё 10 цифр', true);
        ui.phoneInput.focus();
        return;
      }
      closePopover();

      app.micEnabled = false;
      abortUtterance(false);
      closeCallMic();
      stopSpeech();
      micStream.readyMs = 0;

      app.phone = cleanPhone;
      ui.phoneInput.value = cleanPhone;
      syncPhonePresetsActive();
      app.ended = false;
      app.ending = false;
      app.endedReason = '';
      app.sessionActive = true;
      app.callStarted = true;
      app.statusError = false;
      app.micEnabled = true;
      app.callId = null;
      voice.turn = 0;
      voice.generation = 0;
      voice.dialogState = 'topic';
      voice.reconnectTried = false;
      voice.reconnectAttempts = 0;
      clearTimeout(voice.reconnectTimer);
      voice.reconnectTimer = null;
      voice.state = 'idle';
      voice.startAt = performance.now();

      clearTranscript();
      startCallTimer();
      refreshLiveView();
      record('— Звонок с номера ' + app.phone);
      voice.initCard = addCallStartPending(app.phone);
      setBusy(true);
      showStatus('Инициализация звонка…');
      warmServer();

      // Как до перехода на «микрофон по требованию»: открываем его по жесту
      // «Позвонить», параллельно инициализации WS, а не после приветствия бота.
      prepareAudioContextSync(true);
      unlockAudio();
      openCallMic({ allowPrompt: true }).catch((err) => {
        console.warn('[mic] ошибка запуска', err);
      });
      try {
        await openWsChannel(app.phone);
      } catch (err) {
        stopCallTimer();
        app.micEnabled = false;
        closeCallMic();
        closeVoiceChannel();
        app.sessionActive = false;
        app.callStarted = false;
        app.callId = null;
        setBusy(false);
        resetAudioContext();
        refreshLiveView();
        showStatus('Не удалось начать звонок: ' + err.message, true);
      }
    }

    // Завершает звонок, но НЕ выводит из него: экран с транскриптом остаётся,
    // пока пользователь сам не нажмёт «Выйти из звонка».
    function hangup(note, reason) {
      note = note || 'Трубка положена';
      if (!app.callId && !app.sessionActive) return;
      app.micEnabled = false;
      abortUtterance(false);
      closeCallMic();
      stopCallTimer();
      voiceSend({ t: 'stop' });
      closeVoiceChannel();
      stopSpeech();
      app.callId = null;
      app.ending = false;
      app.ended = true;
      app.endedReason = (reason || note).toLowerCase();
      setBusy(false);
      showStatus('');
      record('— ' + note);
      stopCaptureIfIdle();
      refreshLiveView();
    }

    // Явный выход из завершённого звонка — только по действию пользователя
    function leaveCall() {
      app.micEnabled = false;
      abortUtterance(false);
      closeVoiceChannel();
      stopSpeech();
      stopCallTimer();
      closeCallMic();
      stopCaptureIfIdle();
      app.sessionActive = false;
      app.callStarted = false;
      app.ending = false;
      app.ended = false;
      app.statusError = false;
      app.callId = null;
      app.endedReason = '';
      voice.turn = 0;
      voice.state = 'idle';
      app.seconds = 0;
      ui.liveTimer.textContent = '00:00';
      clearTranscript();
      showStatus('');
      refreshLiveView();
      setMode('call');
    }

    function describeVoicing(reply) {
      const model = app.cfg.llm_model || '';
      const modelLabel = model ? 'LLM: ' + model.split('/').pop() : '';
      let voicing;
      if (!app.voiceOut) voicing = 'озвучка выключена';
      else if (reply.audio_b64 || reply.audio_stream) {
        voicing = 'озвучено: ' + (app.cfg.tts_model || app.cfg.tts || 'tts')
          + (app.ttsSpeaker ? ' · ' + app.ttsSpeaker : '');
      } else if (canBrowserSpeak()) voicing = 'озвучено: браузер';
      else voicing = 'без озвучки';
      return [modelLabel, voicing].filter(Boolean).join(' · ');
    }

    function logRagTiming(tool, turn) {
      if (tool?.name !== 'search_knowledge_base' || !Number.isFinite(tool.duration_ms)) return;
      console.info('[rag] поиск в базе знаний: ' + tool.duration_ms + ' мс (ход ' + turn + ')');
    }

    function logTimings(timings, label) {
      if (!timings) return;
      console.info('[turn] этапы, мс' + (label ? ' (' + label + ')' : '') + ':', timings);
    }

    function sendText(text) {
      const trimmed = text.trim();
      if (!trimmed || !inCall() || composerLocked()) return;
      if (app.speaking) {
        const playedMs = speechPlayedMs();
        fadeInterruptionAtPause(240);
        endSpeaking();
        voice.generation++;
        voiceSend({ t: 'barge', turn: voice.turn, played_ms: playedMs });
      }
      abortUtterance(true);
      addBubble('user', trimmed);
      if (!voiceSend({ t: 'text', text: trimmed })) {
        showStatus('Канал недоступен, переподключаюсь…', true);
        reconnectVoice();
        return;
      }
      setVoiceState('thinking');
    }
