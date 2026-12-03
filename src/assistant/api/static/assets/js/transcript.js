'use strict';

    /* =========================================================
       Транскрипт + скачивание лога
       ========================================================= */
    const transcriptLog = [];
    const pendingPresenterTools = [];

    function record(line) {
      const time = new Date().toLocaleTimeString('ru-RU', { hour12: false });
      transcriptLog.push('[' + time + '] ' + line);
      ui.downloadLogBtn.disabled = transcriptLog.length === 0;
    }

    function transcriptText() {
      const c = app.cfg;
      const head = [
        'Демо-стенд · Ассистент УК',
        app.phone ? 'Звонок: ' + app.phone + ' (' + fmtTime(app.seconds) + ')' : null,
        c.dialog ? 'Диалог ' + c.dialog + ' · ASR ' + c.asr + ' · TTS ' + c.tts + ' · CRM ' + c.crm : null,
        app.ttsSpeaker ? 'Голос бота: ' + app.ttsSpeaker : null,
        mic.label ? 'Микрофон: ' + mic.label : null,
        new Date().toLocaleString('ru-RU'),
        '',
      ].filter(Boolean);
      return head.concat(transcriptLog).join('\n');
    }

    function downloadTranscript() {
      if (!transcriptLog.length) return;
      const stamp = new Date().toISOString().slice(0, 16).replace(/[:T]/g, '-');
      const phone = (app.phone || '').replace(/\D/g, '') || 'demo';
      const blob = new Blob([transcriptText()], { type: 'text/plain;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'call-' + phone + '-' + stamp + '.txt';
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }

    function clearTranscript() {
      ui.thread.innerHTML = '';
      transcriptLog.length = 0;
      pendingPresenterTools.length = 0;
      ui.downloadLogBtn.disabled = true;
    }

    function appendToThread(className, html) {
      const node = document.createElement('div');
      node.className = className;
      node.innerHTML = html;
      ui.thread.appendChild(node);
      ui.transcript.scrollTop = ui.transcript.scrollHeight;
      return node;
    }

    function addBubble(role, text, meta) {
      const toolNames = role === 'bot' ? takePresenterTools() : [];
      const toolsHtml = presenterToolsMarkup(toolNames);
      const metaHtml = meta ? '<div class="meta">' + escapeHtml(meta) + '</div>' : '';
      const node = appendToThread('bubble ' + role,
        toolsHtml + '<div class="text">' + escapeHtml(text) + '</div>' + metaHtml);
      record((role === 'bot' ? 'бот' : 'абонент') + ': ' + text + (meta ? '  (' + meta + ')' : ''));
      return node;
    }

    function formatToolValue(val) {
      if (val === null || val === undefined) return 'null';
      if (typeof val === 'string') return val;
      try { return JSON.stringify(val, null, 2); } catch { return String(val); }
    }

    function summarizeToolCall(name, args, res) {
      let tone = '';
      let brief = '';
      if (name === 'get_resident_by_phone') {
        if (res && typeof res === 'object' && res.name) {
          tone = 'ok';
          const addrObj = res.address || {};
          const loc = [
            addrObj.street ? 'ул. ' + addrObj.street : '',
            addrObj.house ? 'д. ' + addrObj.house : '',
            res.apartment != null ? 'кв. ' + res.apartment : '',
          ].filter(Boolean).join(', ');
          brief = res.name + (loc ? ' · ' + loc : '');
        } else {
          tone = 'warn';
          brief = (args.phone || '') + (args.phone ? ' · ' : '') + 'инструмент не вернул жильца';
        }
      } else if (name === 'get_category') {
        const cat = (res && res.name) || args.category || '';
        const id = res && res.id != null ? ' #' + res.id : '';
        const act = res && res.action ? ' [' + res.action + ']' : '';
        brief = cat + id + act;
      } else if (name === 'get_tickets_by_address') {
        const loc = [
          args.street ? 'ул. ' + args.street : '',
          args.house ? 'д. ' + args.house : '',
          args.apartment != null ? 'кв. ' + args.apartment : '',
        ].filter(Boolean).join(', ');
        if (Array.isArray(res) && res.length) {
          tone = 'warn';
          brief = (loc ? loc + ' → ' : '') + 'найдено: ' + res.map((t) => '№' + t.id).join(', ');
        } else {
          brief = (loc ? loc + ' → ' : '') + 'дублей нет';
        }
      } else if (name === 'get_ticket') {
        if (res && typeof res === 'object' && res.id != null) {
          tone = 'ok';
          brief = '№ ' + res.id
            + (res.status ? ' · ' + res.status : '')
            + (res.deadline ? ' · до ' + res.deadline : '');
        } else {
          tone = 'warn';
          brief = '№ ' + (args.number || '?') + ' · не найдена';
        }
      } else if (name === 'create_ticket') {
        if (res && Array.isArray(res.missing_fields) && res.missing_fields.length) {
          tone = 'warn';
          brief = 'missing_fields: ' + res.missing_fields.join(', ');
        } else if (res && res.id != null) {
          tone = 'ok';
          brief = '№ ' + res.id
            + (res.category ? ' · ' + res.category : '')
            + (res.deadline ? ' · до ' + res.deadline : '');
        } else {
          brief = args.category || '';
        }
      } else if (name === 'search_knowledge_base') {
        brief = args.query ? '«' + args.query + '»' : '';
      } else if (name === 'transfer_to_operator') {
        tone = 'bad';
        brief = args.reason || (typeof res === 'string' ? res : '');
      } else {
        const pairs = Object.entries(args).slice(0, 2).map(([k, v]) => k + '=' + v);
        brief = pairs.join(', ');
      }
      return { tone, brief };
    }

    function presenterToolLabel(name) {
      // В режиме презентации показываем только имя инструмента, без аргументов и результата.
      return name || 'tool';
    }

    function takePresenterTools() {
      const calls = pendingPresenterTools.splice(0);
      calls.forEach((call) => { call.node.dataset.presenterAttached = 'true'; });
      return calls.map((call) => call.name);
    }

    function presenterToolsMarkup(names) {
      if (!names.length) return '';
      const labels = names.map((name) =>
        '<span class="presenter-tool"><i>tool</i><span>' + escapeHtml(name || 'tool') + '</span></span>'
      ).join('');
      return '<div class="presenter-tools" aria-label="Инструменты ответа">' + labels + '</div>';
    }

    function addToolCall(p) {
      const name = (p && p.name) || 'tool';
      const args = (p && p.arguments) || {};
      const res = p ? p.result : undefined;
      const { tone, brief } = summarizeToolCall(name, args, res);

      const node = document.createElement('details');
      node.className = 'tool-call' + (tone ? ' ' + tone : '');
      node.dataset.presenterLabel = presenterToolLabel(name);
      node.innerHTML =
        '<summary>' +
          '<span class="tool-fn"><i>tool</i>' + escapeHtml(name) + '</span>' +
          (brief ? '<span class="tool-brief">' + escapeHtml(brief) + '</span>' : '<span class="tool-brief"></span>') +
          '<span class="tool-chev">▸</span>' +
        '</summary>' +
        '<div class="tool-body">' +
          '<div><div class="tool-sec-lbl">аргументы</div><pre class="tool-pre">' + escapeHtml(formatToolValue(args)) + '</pre></div>' +
          '<div><div class="tool-sec-lbl">результат</div><pre class="tool-pre">' + escapeHtml(formatToolValue(res)) + '</pre></div>' +
        '</div>';
      ui.thread.appendChild(node);
      pendingPresenterTools.push({ name: presenterToolLabel(name), node });
      ui.transcript.scrollTop = ui.transcript.scrollHeight;
      record('[tool] ' + name + '(' + JSON.stringify(args) + ') → ' + JSON.stringify(res));
    }

    function formatPipelineLine(pipe) {
      const p = pipe || app.cfg || {};
      return [
        p.dialog ? 'dialog: ' + p.dialog : null,
        p.llm_model ? 'llm (настроено): ' + p.llm_model : null,
        p.asr ? 'asr: ' + p.asr + (p.asr_model ? ' · ' + p.asr_model : '') : null,
        p.tts ? 'tts: ' + p.tts + (p.tts_model ? ' · ' + p.tts_model : '')
          + (app.ttsSpeaker ? ' (' + app.ttsSpeaker + ')' : '') : null,
        p.crm ? 'crm: ' + p.crm : null,
      ].filter(Boolean).join(' · ');
    }

    function addCallStartPending(phone) {
      const node = document.createElement('details');
      node.className = 'tool-call init pending';
      const hint = app.cfg.dialog === 'cloudru'
        ? 'передача номера в Assistant, идентификация и приветствие…'
        : 'создание сессии, проверка CRM и приветствие…';
      node.innerHTML =
        '<summary>' +
          '<span class="tool-fn"><i>init</i>call.start</span>' +
          '<span class="tool-brief">' + escapeHtml(phone + ' · ' + hint) + '</span>' +
          '<span class="tool-chev">▸</span>' +
        '</summary>' +
        '<div class="tool-body">' +
          '<div><div class="tool-sec-lbl">ход инициализации</div>' +
            '<pre class="tool-pre">1. WS /ws/call (start, phone=' + escapeHtml(JSON.stringify(phone)) + ')\n' +
            '2. Ожидание инициализации сессии и ответа сервера…</pre>' +
          '</div>' +
          '<div><div class="tool-sec-lbl">активный контур</div>' +
            '<pre class="tool-pre">' + escapeHtml(formatPipelineLine(app.cfg) || 'загрузка…') + '</pre>' +
          '</div>' +
        '</div>';
      ui.thread.appendChild(node);
      ui.transcript.scrollTop = ui.transcript.scrollHeight;
      return node;
    }

    function resolveCallStartCard(node, reply, elapsedMs) {
      if (!node) return;
      const wasOpen = node.open;
      const info = reply.init || {};
      const timings = info.timings_ms || reply.timings || {};
      // Этапы сервера могут перекрываться или включать общий итог: их сумма
      // не является достоверным временем ожидания первого ответа.
      const firstReplyMs = Number.isFinite(elapsedMs) && elapsedMs > 0 ? elapsedMs : 0;
      const caller = info.caller;
      const callerShort = caller && caller.full_name
        ? caller.full_name
        : 'абонент не определён';
      const tone = reply.transfer ? 'bad' : (info.identified ? 'ok' : '');
      const callIdShort = (reply.call_id || info.call_id || '').slice(0, 8);
      const brief = [
        info.phone || app.phone,
        callIdShort ? '#' + callIdShort : null,
        callerShort,
        firstReplyMs ? firstReplyMs + ' мс до первого ответа' : null,
      ].filter(Boolean).join(' · ');

      const steps = Array.isArray(info.steps) && info.steps.length
        ? info.steps.map((s, idx) => (idx + 1) + '. ' + s).join('\n')
        : '1. Сессия открыта (call_id=' + (reply.call_id || '—') + ')';

      const callerFull = caller && caller.full_name
        ? [
            caller.full_name,
            caller.address || null,
            caller.apartment ? 'кв. ' + caller.apartment : null,
          ].filter(Boolean).join(', ')
        : 'не определён в контексте диалога';

      const timingParts = Object.entries(timings).map(([k, v]) => k + ': ' + v + ' мс');
      if (firstReplyMs) timingParts.push('от старта до первого ответа: ' + firstReplyMs + ' мс');

      const summaryLines = [
        'call_id:  ' + (reply.call_id || info.call_id || '—'),
        'телефон:  ' + (info.phone || app.phone || '—'),
        'абонент:  ' + callerFull,
        'контур:   ' + (formatPipelineLine(info.pipeline) || '—'),
        timingParts.length ? 'тайминги: ' + timingParts.join(' · ') : null,
      ].filter(Boolean).join('\n');

      node.className = 'tool-call init' + (tone ? ' ' + tone : '');
      node.innerHTML =
        '<summary>' +
          '<span class="tool-fn"><i>init</i>call.start</span>' +
          '<span class="tool-brief">' + escapeHtml(brief) + '</span>' +
          '<span class="tool-chev">▸</span>' +
        '</summary>' +
        '<div class="tool-body">' +
          '<div><div class="tool-sec-lbl">ход инициализации</div><pre class="tool-pre">' + escapeHtml(steps) + '</pre></div>' +
          '<div><div class="tool-sec-lbl">сессия и тайминги</div><pre class="tool-pre">' + escapeHtml(summaryLines) + '</pre></div>' +
          (info.context
            ? '<div><div class="tool-sec-lbl">контекст старта</div><pre class="tool-pre">' + escapeHtml(formatToolValue(info.context)) + '</pre></div>'
            : '') +
        '</div>';
      node.open = wasOpen;
      record('[init] call.start · ' + brief);
    }

    function addOutageNotice(p) {
      if (!p) return;
      const addr = p.address || '';
      const desc = p.description || '';
      const brief = [addr, desc].filter(Boolean).join(' · ');
      const node = document.createElement('details');
      node.className = 'tool-call warn';
      node.innerHTML =
        '<summary>' +
          '<span class="tool-fn"><i>crm</i>outage_notice</span>' +
          '<span class="tool-brief">' + escapeHtml(brief) + '</span>' +
          '<span class="tool-chev">▸</span>' +
        '</summary>' +
        '<div class="tool-body">' +
          '<div><div class="tool-sec-lbl">активное отключение по адресу</div><pre class="tool-pre">' + escapeHtml(formatToolValue(p)) + '</pre></div>' +
        '</div>';
      ui.thread.appendChild(node);
      ui.transcript.scrollTop = ui.transcript.scrollHeight;
      record('[crm] outage_notice · ' + brief);
    }

    function addEvent(event) {
      if (event.type === 'tool_call') return addToolCall(event.payload);
      if (event.type === 'outage_notice') return addOutageNotice(event.payload);
      if (event.type === 'appeal_created') return addAppealCard(event.payload);
    }

    function addAppealCard(p) {
      const fields = p.fields || [];
      const markers = p.escalation_markers || [];
      const rows = [
        ['Тема', escapeHtml(p.topic || '—')],
        ['Заявитель', p.owner ? escapeHtml(p.owner) + ' <small>из CRM</small>' : '<small>не идентифицирован, со слов</small>'],
        ['Телефон', escapeHtml(p.phone || '')],
      ].concat(fields.map((f) => [f.label, escapeHtml(String(f.value ?? ''))]));

      if (p.escalated) {
        rows.push(['Жалоба', '<span class="flag">' + escapeHtml(markers.length ? markers.join(', ') : 'угроза жалобы') + '</span>']);
      }
      const risk = escapeHtml(p.risk_level || 'normal');
      const target = p.delivery_target === 'telegram' ? 'Telegram'
        : p.delivery_target === 'fake' ? 'Тестовая CRM' : 'CRM';
      const html =
        '<header>' +
          '<h3>Заявка № ' + escapeHtml(p.appeal_id) + '</h3>' +
          '<span class="pill ' + risk + '">' + risk + (p.escalated ? ' · флаг' : '') + '</span>' +
        '</header>' +
        '<dl>' + rows.map((r) => '<dt>' + escapeHtml(r[0]) + '</dt><dd>' + r[1] + '</dd>').join('') + '</dl>' +
        (p.delivery_mode === 'upstream' ? '' :
          '<div class="crm" id="crm-' + escapeHtml(p.appeal_id) + '">' +
          escapeHtml(target) + ': в очереди…</div>');

      appendToThread('card' + (p.escalated ? ' flagged' : ''), html);
      record([
        'ЗАЯВКА №' + p.appeal_id, p.topic, 'риск ' + (p.risk_level || 'normal'),
        p.escalated ? 'флаг жалобы: ' + (markers.join(', ') || 'да') : null,
        p.owner ? 'заявитель ' + p.owner : 'заявитель не идентифицирован',
      ].concat(fields.map((f) => f.label + ': ' + f.value)).filter(Boolean).join(' · '));
      if (p.delivery_mode !== 'upstream') pollOutbox(p.appeal_id, 0, undefined, target);
    }

    async function pollOutbox(appealId, attempt, originalBox, target = 'CRM') {
      const box = originalBox || document.getElementById('crm-' + appealId);
      // Опрос привязан к конкретной карточке, а не только к её ID:
      // новая сессия может создать другую карточку с тем же ID.
      const stillCurrent = () => Boolean(box && box.isConnected
        && document.getElementById('crm-' + appealId) === box);
      if (attempt > 20 || !stillCurrent()) return;
      try {
        const list = await api('/debug/outbox');
        if (!stillCurrent()) return;
        const rec = list.find((r) => r.appeal && r.appeal.id === appealId);
        if (rec && rec.status === 'sent') {
          box.className = 'crm ok';
          const channelUrl = safeHttpUrl(rec.appeal.channel_link);
          const link = channelUrl
            ? ' · <a href="' + escapeHtml(channelUrl) + '" target="_blank" rel="noopener noreferrer">заявка в канале ↗</a>'
            : '';
          box.innerHTML = escapeHtml(target) + ': отправлено' + link;
          record(target + ': заявка №' + appealId + ' отправлена');
          return;
        }
        if (rec && rec.status === 'failed') {
          box.className = 'crm bad';
          box.textContent = target + ': не доставлено после ' + rec.attempts + ' попыток — ' + (rec.last_error || '');
          record(target + ': заявка №' + appealId + ' не доставлена — ' + (rec.last_error || ''));
          return;
        }
        if (rec) box.textContent = target + ': попытка ' + rec.attempts + (rec.last_error ? ' · ' + rec.last_error : '');
      } catch { /* повторим */ }
      if (!stillCurrent()) return;
      if (attempt >= 20) {
        // Таймаут опроса не означает ошибку доставки в CRM.
        box.textContent = target + ': статус пока не получен — проверьте позже';
        return;
      }
      setTimeout(() => pollOutbox(appealId, attempt + 1, box, target), 1500);
    }
