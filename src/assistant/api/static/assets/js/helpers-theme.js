'use strict';

    /* =========================================================
       Хелперы
       ========================================================= */
    function escapeHtml(value) {
      return String(value).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[ch]));
    }
    function safeHttpUrl(value) {
      if (typeof value !== 'string' || !value.trim()) return '';
      try {
        const url = new URL(value, location.href);
        return url.protocol === 'https:' || url.protocol === 'http:' ? url.href : '';
      } catch { return ''; }
    }
    function fmtTime(sec) {
      return String(Math.floor(sec / 60)).padStart(2, '0') + ':' + String(sec % 60).padStart(2, '0');
    }
    function showStatus(text, isError) {
      const msg = text || '';
      app.statusError = Boolean(isError);
      ui.status.textContent = msg;
      ui.status.classList.toggle('err', Boolean(isError));
      if (!app.sessionActive) {
        ui.heroStatus.textContent = msg;
        ui.heroStatus.classList.toggle('err', Boolean(isError));
      } else {
        ui.heroStatus.textContent = '';
      }
    }
    function showTtsStatus(text, isError) {
      ui.ttsStatus.textContent = text || '';
      ui.ttsStatus.classList.toggle('err', Boolean(isError));
    }
    function autosizeInput() {
      ui.input.style.height = 'auto';
      ui.input.style.height = Math.min(ui.input.scrollHeight, 140) + 'px';
      refreshComposer();
    }
    function clearInput() {
      ui.input.value = '';
      ui.input.style.height = 'auto';
      refreshComposer();
    }
    function focusInput() {
      if (!inCall() || mobileMq.matches || composerLocked()) return;
      if (document.activeElement === ui.input) return;
      ui.input.focus();
    }

    /* =========================================================
       Тема + поповер настроек
       ========================================================= */
    ui.themeBtn.addEventListener('click', () => {
      const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
      document.documentElement.dataset.theme = next;
      localStorage.setItem('theme', next);
    });
    matchMedia('(prefers-color-scheme: dark)').addEventListener('change', (e) => {
      if (!localStorage.getItem('theme')) {
        document.documentElement.dataset.theme = e.matches ? 'dark' : 'light';
      }
    });

    function closePopover() {
      ui.settingsPopover.hidden = true;
      ui.settingsBtn.classList.remove('active');
    }
    ui.settingsBtn.addEventListener('click', async (e) => {
      e.stopPropagation();
      const opening = ui.settingsPopover.hidden;
      ui.settingsPopover.hidden = !opening;
      ui.settingsBtn.classList.toggle('active', opening);
      if (opening) await refreshMicDevices();
    });
    document.addEventListener('click', (e) => {
      if (!ui.settingsPopover.hidden && !ui.settingsPopover.contains(e.target) && e.target !== ui.settingsBtn) {
        closePopover();
      }
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') closePopover();
    });
