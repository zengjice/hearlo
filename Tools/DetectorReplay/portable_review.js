'use strict';
(() => {
  const normal = Boolean(document.getElementById('form'));
  const kind = document.body.dataset.reviewKind || (normal ? 'normal' : 'smooth');
  const interval = kind === 'interval';
  const form = document.getElementById(normal ? 'form' : 'feedback');
  const button = document.getElementById('save');
  const status = document.getElementById('status');
  const confirmation = document.getElementById(normal ? 'listened' : 'confirmed');
  const key = 'hearlo-direct-feedback:' + packageId;
  let saving = false;
  let draftUnavailable = false;

  function draft() {
    return normal
      ? {packageId, confirmed: confirmation.checked, updates: answers()}
      : {packageId, confirmed: confirmation.checked,
         smoothness: document.getElementById('smoothness').value,
         normal_content_damage: document.getElementById('damage').value,
         notes: document.getElementById('notes').value.trim()};
  }

  function keepDraft() {
    try { localStorage.setItem(key, JSON.stringify(draft())); }
    catch (_) { draftUnavailable = true; }
  }

  function changed() {
    keepDraft();
    refresh();
    if (saving) button.disabled = true;
    status.textContent = draftUnavailable
      ? '浏览器无法保留草稿，请勿刷新；点击“保存反馈到本机”仍可提交。'
      : '选择已保留为本页草稿；点击“保存反馈到本机”后才算交回。';
  }

  try {
    const saved = JSON.parse(localStorage.getItem(key));
    if (saved && saved.packageId === packageId) {
      if (normal) {
        for (const row of saved.updates || []) {
          const card = document.querySelector('[data-item="' + row.item_id + '"]');
          if (!card) continue;
          const radio = [...card.querySelectorAll('input[type=radio]')].find(input => input.value === row.usage);
          if (radio) radio.checked = true;
          card.querySelector('textarea').value = row.notes || '';
        }
      } else {
        document.getElementById('smoothness').value = saved.smoothness || '';
        document.getElementById('damage').value = saved.normal_content_damage || '';
        document.getElementById('notes').value = saved.notes || '';
      }
      confirmation.checked = saved.confirmed === true;
      refresh();
      status.textContent = '已恢复上次草稿，可确认选择后直接保存。';
    }
  } catch (_) { draftUnavailable = true; }

  form.addEventListener('input', changed);
  form.addEventListener('change', changed);
  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (saving || !confirmation.checked || (normal ? !answers().length : !ready())) return;
    const before = JSON.stringify(draft());
    const payload = {
      schema: normal ? 'hearlo-read-speech-review-v1'
        : interval ? 'hearlo-interval-listening-v1' : 'hearlo-fade-listening-v1',
      package_sha256: packageId, recorded_at: new Date().toISOString(),
      confirmation_method: normal
        ? 'Reviewer confirms listening to the full original audio of each answered item'
        : interval ? 'Reviewer confirms listening to original, detected intervals and annotated intervals'
          : 'Reviewer confirms listening to original, old strong and smooth strong',
      crosscheck_verified: false, independent_blind_evaluation: false,
      training_gate: false, quality_accepted: false,
      ...(normal ? {updates: answers()} : {
        [interval ? 'abruptness' : 'smoothness']: document.getElementById('smoothness').value,
        normal_content_damage: document.getElementById('damage').value,
        notes: document.getElementById('notes').value.trim(), package: packageInfo
      })
    };
    keepDraft();
    saving = true;
    button.disabled = true;
    status.textContent = '正在保存到本机…';
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 10000);
    try {
      const response = await fetch('/api/feedback/' + kind, {
        method: 'POST', headers: {'Content-Type': 'application/json', 'X-Hearlo-Review': '1'},
        body: JSON.stringify(payload), signal: controller.signal
      });
      const result = await response.json();
      if (!response.ok || result.saved !== true) throw new Error(result.error || '保存未完成');
      status.textContent = JSON.stringify(draft()) === before
        ? '保存成功，已收到' + result.count + '条反馈，无需下载或发送文件。'
        : '提交时的答案已保存；刚才的新修改尚未保存，请再点一次。';
    } catch (error) {
      status.textContent = '保存失败，尚未收到确认：' + error.message + '。请保留页面并重试。';
    } finally {
      clearTimeout(timer);
      saving = false;
      const message = status.textContent;
      refresh();
      status.textContent = message;
    }
  });
})();
