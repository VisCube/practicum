'use strict';

    /* =========================================================
       API + Конфигурация стенда
       ========================================================= */
    async function api(path, options) {
      const response = await fetch(path, options || {});
      if (!response.ok) throw new Error(response.status + ' ' + (await response.text()));
      return response.json();
    }
    // Прогрев серверных моделей (TTS/LLM): первый ход звонка не должен платить
    // за холодный старт. Не чаще раза в минуту и молча — это фоновая оптимизация.
    let warmAt = 0;
    function warmServer(force) {
      const now = Date.now();
      if (!force && now - warmAt < 60000) return;
      warmAt = now;
      fetch('/debug/warmup', { method: 'POST' }).catch(() => {});
    }

    function audioHeader() {
      const h = { 'X-Audio': app.voiceOut ? 'on' : 'off' };
      if (app.ttsSpeaker) h['X-Tts-Speaker'] = app.ttsSpeaker;
      return h;
    }
    function postJson(body, headers) {
      return {
        method: 'POST',
        headers: Object.assign({ 'Content-Type': 'application/json' }, headers || {}),
        body: JSON.stringify(body),
      };
    }

    function syncSpeaker(speakerName) {
      app.ttsSpeaker = speakerName || null;
      if (ui.voiceSelect.options.length) ui.voiceSelect.value = speakerName || '';
      if (ui.ttsVoiceSelect.options.length) ui.ttsVoiceSelect.value = speakerName || '';
      if (app.ttsSpeaker) localStorage.setItem('ttsSpeaker', app.ttsSpeaker);
      else localStorage.removeItem('ttsSpeaker');
      if (inCall()) voiceSend({ t: 'config', tts_speaker: app.ttsSpeaker || '' });
    }

    function fillVoiceSelects(speakers, defaultSpeaker) {
      ui.voiceSelect.length = 0;
      ui.ttsVoiceSelect.length = 0;

      if (!speakers || !speakers.length) {
        ui.voiceField.hidden = true;
        ui.ttsVoiceSelect.hidden = true;
        app.ttsSpeaker = null;
        return;
      }

      ui.voiceField.hidden = false;
      ui.ttsVoiceSelect.hidden = false;

      const sorted = speakers.slice().sort((a, b) => {
        const ar = a.startsWith('ru_') ? 0 : 1;
        const br = b.startsWith('ru_') ? 0 : 1;
        return ar - br || a.localeCompare(b, 'ru');
      });
      const label = (sp) => (sp.startsWith('ru_') ? sp + ' · RU' : sp);

      const saved = localStorage.getItem('ttsSpeaker');
      const chosen = (saved && speakers.includes(saved))
        ? saved
        : (defaultSpeaker && speakers.includes(defaultSpeaker) ? defaultSpeaker : sorted[0]);

      [ui.voiceSelect, ui.ttsVoiceSelect].forEach((sel) => {
        sorted.forEach((sp) => sel.add(new Option(label(sp), sp)));
        sel.value = chosen;
      });
      app.ttsSpeaker = chosen;
    }

    ui.voiceSelect.addEventListener('change', () => syncSpeaker(ui.voiceSelect.value));
    ui.ttsVoiceSelect.addEventListener('change', () => syncSpeaker(ui.ttsVoiceSelect.value));

    let phoneTouched = false;

    function syncPhonePresetsActive() {
      const current = (ui.phoneInput.value || '').trim();
      ui.phonePresets.querySelectorAll('button').forEach((btn) => {
        btn.classList.toggle('on', btn.dataset.phone === current);
      });
    }

    function renderPhonePresets(demoPhones) {
      ui.phonePresets.innerHTML = '';
      const phones = Array.isArray(demoPhones) ? demoPhones : [];
      const items = phones.map((p) => ({ phone: p, tag: 'в CRM' }));
      // Нельзя одновременно пометить один номер как найденный и отсутствующий.
      if (!phones.includes('+70000000000')) {
        items.push({ phone: '+70000000000', tag: 'нет в CRM' });
      }
      items.forEach(({ phone, tag }) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.dataset.phone = phone;
        btn.textContent = phone + ' · ' + tag;
        btn.disabled = app.sessionActive;
        btn.addEventListener('click', () => {
          if (app.sessionActive) return;
          phoneTouched = true;
          ui.phoneInput.value = phone;
          syncPhonePresetsActive();
          showStatus('');
          ui.phoneInput.focus();
        });
        ui.phonePresets.appendChild(btn);
      });
      syncPhonePresetsActive();
    }

    function limitPhoneDigits(value) {
      let count = 0;
      return value.replace(/[0-9]/g, (digit) => ++count <= 11 ? digit : '');
    }

    ui.phoneInput.addEventListener('input', () => {
      const input = ui.phoneInput;
      const position = input.selectionStart;
      const limited = limitPhoneDigits(input.value);
      if (limited !== input.value) {
        const caret = position == null ? null : limitPhoneDigits(input.value.slice(0, position)).length;
        input.value = limited;
        if (caret != null) input.setSelectionRange(caret, caret);
      }
      phoneTouched = true;
      syncPhonePresetsActive();
    });
    ui.phoneInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        if (!app.busy && !app.sessionActive) startCall();
      }
    });

    async function loadConfig() {
      app.cfg = await api('/debug/config', { cache: 'no-store' });
      ['dialog', 'asr', 'tts', 'llm', 'crm'].forEach((key) => {
        const el = $('#cfg-' + key);
        if (el) el.textContent = app.cfg[key] || '—';
      });
      if ($('#cfg-asr') && app.cfg.asr_model) $('#cfg-asr').textContent += ' · ' + app.cfg.asr_model;
      if ($('#cfg-tts') && app.cfg.tts_model) $('#cfg-tts').textContent += ' · ' + app.cfg.tts_model;
      if ($('#cfg-llm') && app.cfg.llm_model) $('#cfg-llm').textContent += ' · ' + app.cfg.llm_model;
      const revisions = app.cfg.deployed_revisions || {};
      for (const name of ['stand', 'author']) {
        const el = $('#cfg-' + name + '-sha');
        const sha = revisions[name];
        if (el) {
          el.textContent = typeof sha === 'string' && /^[0-9a-f]{40}$/.test(sha)
            ? sha.slice(0, 7) : 'неизвестно';
          el.title = typeof sha === 'string' && /^[0-9a-f]{40}$/.test(sha) ? sha : '';
        }
      }
      if (ui.cfgUiBuild) ui.cfgUiBuild.textContent = app.cfg.ui_build || '—';
      console.info('[ui] клиент ' + UI_BUILD + ', сборка ' + (app.cfg.ui_build || '?')
        + ' | tts:', app.cfg.tts, '| asr:', app.cfg.asr);
      warmServer();
      if (ui.cfgLlmWrap) {
        ui.cfgLlmWrap.hidden = false;
      }

      const demoPhones = app.cfg.demo_phones || [];
      // Конфигурация может прийти уже после начала звонка.
      if (!phoneTouched && !app.sessionActive) {
        ui.phoneInput.value = demoPhones[0] || '+79990000001';
      }
      renderPhonePresets(demoPhones);

      fillVoiceSelects(app.cfg.tts_speakers || [], app.cfg.tts_speaker || null);

      if (app.cfg.tts) {
        ui.ttsLead.textContent = 'Проверка адаптера ' + app.cfg.tts + ' отдельно от диалога.';
      }
      if (app.cfg.asr) {
        ui.asrLead.textContent = 'Проверка адаптера ' + app.cfg.asr + ' отдельно от диалога.';
      }
    }
