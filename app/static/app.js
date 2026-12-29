'use strict';
const $ = id => document.getElementById(id);
const token = document.querySelector('meta[name="local-token"]').content;
const state = {dataset: '', page: 1, pages: 1, info: null, busy: false, refreshId: 0, loading: false, activeJob: false, submission: null};
const statusLabels = {pending:'尚未筛查', quarantined:'已隔离', retained:'未隔离', restored:'已恢复'};
let toastTimer;

function toast(message) {
  $('toast').textContent = message;
  $('toast').classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $('toast').classList.remove('show'), 4500);
}
async function api(path, options = {}) {
  const headers = new Headers(options.headers || {});
  if (options.method === 'POST') headers.set('X-Local-Token', token);
  const response = await fetch(path, {...options, headers});
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(payload.error || `请求失败 (${response.status})`);
    error.status = response.status;
    throw error;
  }
  return payload;
}
function screeningLimit() {
  if (!state.info || state.info.id !== state.dataset) return '';
  const method = $('method').value;
  if (!method) return '请选择筛查方法；各方法效果会随数据变化。';
  const minimum = method.startsWith('trained_') || method.startsWith('neural_') ? 200 : method.startsWith('frozen_') ? 8 : null;
  return minimum !== null && (state.info.total < minimum || state.info.total > 15000)
    ? `当前 ${state.info.total.toLocaleString()} 条；此方法仅支持 ${minimum}—15000 条。请选择适用方法或另行导入，不会静默抽样。` : '';
}
function setBusy(value) {
  state.busy = value;
  const noSnapshot = state.loading || !state.info || state.info.id !== state.dataset;
  const screeningError = screeningLimit();
  $('screen-limit').textContent = screeningError;
  $('screen').disabled = value || noSnapshot || !state.dataset || state.activeJob || Boolean(screeningError);
  $('evaluate-submit').disabled = value || noSnapshot || state.activeJob || !state.info || !state.info.scanned || !$('evaluation-file').files.length;
  for (const id of ['evaluation-file', 'evaluation-seeds', 'evaluation-steps', 'evaluation-profile']) $(id).disabled = value;
  $('demo').disabled = value;
  $('file').disabled = value;
  for (const id of ['datasets', 'method', 'percentage', 'screen-profile', 'filter', 'select-page', 'import-source', 'import-license', 'import-label0', 'import-label1']) $(id).disabled = value;
  document.querySelectorAll('.row-action,.row-select').forEach(element => { element.disabled = value || noSnapshot; });
  $('select-page').disabled = value || noSnapshot;
  $('restore-selected').disabled = value || noSnapshot || !document.querySelector('.row-select:checked');
  $('confirm-selected').disabled = value || noSnapshot || !document.querySelector('.row-select:checked');
  $('prev').disabled = value || !state.dataset || state.page <= 1;
  $('next').disabled = value || !state.dataset || state.page >= state.pages;
  $('export').classList.toggle('disabled', value || noSnapshot || !state.info || !state.info.scanned);
  const count = Number($('fixed-count').value);
  const validCount = Number.isInteger(count) && count >= 1 && count <= 500;
  const fixedAvailable = !noSnapshot && state.info && state.info.scanned && state.info.quarantined > 0
    && state.info.unreviewed_quarantine === state.info.quarantined && validCount && count <= state.info.quarantined;
  $('fixed-create').disabled = value || state.activeJob || !fixedAvailable;
  $('fixed-count').disabled = value;
  if (!state.info || noSnapshot || !state.info.scanned) $('fixed-status').textContent = '请选择已筛查数据集。';
  else if (state.info.quarantined !== state.info.unreviewed_quarantine) $('fixed-status').textContent = '当前隔离队列已有复核决定，请在复核前封存队列。';
  else if (!state.info.quarantined) $('fixed-status').textContent = '当前没有隔离样本。';
  else if (!validCount || count > state.info.quarantined) $('fixed-status').textContent = `当前可用 ${state.info.quarantined} 条；请输入 1—${Math.min(state.info.quarantined, 500)}。`;
  else if (state.activeJob) $('fixed-status').textContent = '请等待当前任务结束后封存。';
  else $('fixed-status').textContent = `可从 ${state.info.quarantined} 条隔离样本中封存 ${count} 条。`;
  $('screen').textContent = value ? '正在提交，请稍候…' : state.activeJob ? '任务已进入执行队列' : '提交筛查任务 →';
}
async function refreshList(selectId) {
  const datasets = await api('/api/datasets');
  const picker = $('datasets');
  picker.replaceChildren(new Option('选择数据集', ''));
  for (const d of datasets) picker.add(new Option(`${d.name} · ${d.total} 条 · ${d.id.slice(0, 6)}`, d.id));
  if (selectId) picker.value = selectId;
  state.dataset = picker.value;
  state.page = 1;
  await refresh();
}
function cell(row, text, className) {
  const td = document.createElement('td');
  td.textContent = text;
  if (className) td.className = className;
  row.append(td);
  return td;
}
let provenanceRequest = 0;
async function loadProvenance(dataset) {
  const requestId = ++provenanceRequest;
  for (const id of ['provenance-card', 'provenance-quality', 'provenance-hash', 'provenance-examples']) $(id).textContent = '';
  $('provenance-status').textContent = dataset ? '正在核对原文件、解析记录与质检清单…' : '选择数据集后校验原始输入。';
  if (!dataset) return;
  try {
    const data = await api(`/api/datasets/${encodeURIComponent(dataset)}/provenance`);
    if (requestId !== provenanceRequest || dataset !== state.dataset) return;
    if (!data.raw_preserved) { $('provenance-status').textContent = data.note; return; }
    $('provenance-status').textContent = `已校验原始字节与解析记录 · ${data.raw_bytes.toLocaleString()} 字节 · ${data.quality.total_rows.toLocaleString()} 条，未自动删除`;
    const labels = {source:'来源', license:'许可', label0:'标签0', label1:'标签1'};
    $('provenance-card').textContent = `${Object.entries(labels).map(([key, label]) => `${label}：${data.card[key] || '未声明'}`).join('；')}。以上为导入者声明，未经程序核实。`;
    const q = data.quality;
    $('provenance-quality').textContent = `完全重复：${q.exact.duplicate_groups} 组 / 涉及 ${q.exact.duplicate_rows} 条；规范化重复：${q.normalized.duplicate_groups} 组 / 涉及 ${q.normalized.duplicate_rows} 条（含完全重复）；规范化标签冲突：${q.normalized.conflicting_groups} 组 / ${q.normalized.conflicting_rows} 条；异常控制字符：${q.control_characters.rows} 条。`;
    $('provenance-hash').textContent = `原文件 SHA-256：${data.raw_sha256}；溯源清单：${data.manifest_sha256}。摘要用于变化检测，不是数字签名。`;
    const examples = q.normalized.conflict_examples.length ? q.normalized.conflict_examples : q.normalized.duplicate_examples;
    $('provenance-examples').textContent = examples.length ? `规范化${q.normalized.conflict_examples.length ? '冲突' : '重复'}示例（最多${q.limits.example_groups}组，每组最多${q.limits.row_ids_per_group}个编号）：${examples.map(group => `#${group.row_ids.join(' / #')}${group.row_ids_truncated ? ' …' : ''}`).join('；')}` : '未发现完全重复或规范化重复；这不代表不存在语义重复或污染。';
  } catch (error) {
    if (requestId === provenanceRequest && dataset === state.dataset) $('provenance-status').textContent = `溯源校验未通过：${error.message}`;
  }
}
async function refresh(retry = true) {
  const refreshId = ++state.refreshId;
  const dataset = state.dataset;
  state.loading = true;
  setBusy(state.busy);
  try {
  $('screen').disabled = true;
  if (!state.dataset) {
    state.info = null;
    loadProvenance('');
    for (const id of ['stat-total','stat-quarantined','stat-restored','stat-labels']) $(id).textContent = '—';
    $('stat-review-pending').textContent = '等待筛查';
    $('records').replaceChildren();
    $('empty').hidden = false;
    $('review-count').textContent = '0';
    $('export').classList.add('disabled');
    $('export').href = '#';
    $('page-info').textContent = '—';
    $('prev').disabled = true; $('next').disabled = true;
    await loadEvaluation();
    return;
  }
  const id = encodeURIComponent(dataset);
  const [info, data] = await Promise.all([
    api(`/api/datasets/${id}`),
    api(`/api/datasets/${id}/records?status=${encodeURIComponent($('filter').value)}&page=${state.page}`)
  ]);
  if (refreshId !== state.refreshId || dataset !== state.dataset) return;
  if (info.version !== data.version) {
    if (retry) return refresh(false);
    throw new Error('数据正在被其他窗口修改，请稍后刷新。');
  }
  state.info = info;
  loadProvenance(dataset);
  const version = info.version;
  loadEvaluation().catch(e => { $('evaluation-status').textContent = `评估暂不可用：${e.message}`; });
  $('stat-total').textContent = info.total.toLocaleString();
  $('stat-quarantined').textContent = info.quarantined.toLocaleString();
  $('stat-review-pending').textContent = `其中 ${info.unreviewed_quarantine.toLocaleString()} 条待复核`;
  $('stat-restored').textContent = info.restored.toLocaleString();
  $('stat-labels').textContent = `${info.label0} / ${info.label1}`;
  $('export').classList.toggle('disabled', !info.scanned);
  $('export').href = info.scanned ? `/api/datasets/${id}/export` : '#';
  state.pages = Math.max(1, Math.ceil(data.total / data.page_size));
  if (state.page > state.pages) { state.page = state.pages; return refresh(); }
  $('review-count').textContent = data.total.toLocaleString();
  $('records').replaceChildren();
  $('select-page').checked = false;
  $('restore-selected').disabled = true;
  $('confirm-selected').disabled = true;
  $('empty').hidden = data.records.length > 0;
  for (const item of data.records) {
    const row = document.createElement('tr');
    const selectCell = document.createElement('td');
    if (item.status === 'quarantined') {
      const checkbox = document.createElement('input'); checkbox.type = 'checkbox'; checkbox.className = 'row-select'; checkbox.value = item.row_id;
      checkbox.setAttribute('aria-label', `选择样本 ${item.row_id}`);
      checkbox.addEventListener('change', () => {
        const none = !document.querySelector('.row-select:checked');
        $('restore-selected').disabled = none; $('confirm-selected').disabled = none;
      });
      selectCell.append(checkbox);
    }
    row.append(selectCell);
    cell(row, `#${String(item.row_id).padStart(4, '0')}`);
    const content = cell(row, item.text, 'sample');
    if (item.reason) { const small = document.createElement('small'); small.textContent = item.reason; content.append(small); }
    cell(row, String(item.label));
    cell(row, item.score == null ? '—' : item.score.toFixed(3));
    const statusCell = document.createElement('td');
    const badge = document.createElement('span'); badge.className = `tag ${item.status}`;
    badge.textContent = item.status === 'quarantined' ? (item.review_decision_recorded ? '已复核 · 隔离' : '待复核 · 隔离') : (statusLabels[item.status] || item.status);
    statusCell.append(badge); row.append(statusCell);
    if (item.review_decision_recorded) {
      const source = document.createElement('small');
      source.textContent = item.review_actor_declaration === 'declared_human' ? '人工声明 · 未验证身份'
        : item.review_actor_declaration === 'automated' ? '自动化声明' : '操作来源未声明';
      statusCell.append(document.createElement('br'), source);
    }
    const actionCell = document.createElement('td');
    if (item.status !== 'pending') {
      const button = document.createElement('button'); button.className = 'row-action';
      const next = item.status === 'quarantined' ? 'restored' : 'quarantined';
      button.textContent = next === 'restored' ? '恢复样本' : '移入隔离';
      button.addEventListener('click', async () => {
        if (state.busy) return;
        button.disabled = true;
        setBusy(true);
        try {
          await api(`/api/datasets/${id}/records/${item.row_id}`, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({status:next, version})});
          await refresh(); toast(next === 'restored' ? '样本已恢复，可进入导出数据集' : '样本已移入隔离区');
        } catch (e) { toast(e.message); if (e.status === 409) await refresh().catch(() => {}); }
        finally { setBusy(false); }
      });
      actionCell.append(button);
      if (item.status === 'quarantined') {
        const audit = document.createElement('button'); audit.className = 'row-action'; audit.textContent = '逐条留痕复核';
        audit.addEventListener('click', () => startAuditedReview(dataset, item, version));
        actionCell.append(audit);
      }
      if (item.status === 'quarantined' && !item.review_decision_recorded) {
        const confirm = document.createElement('button'); confirm.className = 'row-action'; confirm.textContent = '确认继续隔离';
        confirm.addEventListener('click', async () => {
          if (state.busy) return;
          setBusy(true);
          try {
            await api(`/api/datasets/${id}/records/${item.row_id}/confirm`, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({version})});
            await refresh(); toast('已记录继续隔离；操作来源未声明，不代表确认投毒');
          } catch (e) { toast(e.message); if (e.status === 409) await refresh().catch(() => {}); }
          finally { setBusy(false); }
        });
        actionCell.append(confirm);
      }
    } else actionCell.textContent = '—';
    row.append(actionCell); $('records').append(row);
  }
  $('page-info').textContent = `第 ${state.page} / ${state.pages} 页 · 共 ${data.total} 条`;
  $('prev').disabled = state.page <= 1;
  $('next').disabled = state.page >= state.pages;
  setBusy(state.busy);
  } finally {
    if (refreshId === state.refreshId) { state.loading = false; setBusy(state.busy); }
  }
}
let auditSession = null;
function auditUpdateClock() {
  if (!auditSession) return;
  const running = !auditSession.paused && !document.hidden && document.hasFocus();
  const now = performance.now();
  if (auditSession.tick !== null) auditSession.active += Math.max(0, now - auditSession.tick);
  auditSession.tick = running && !auditSession.payload ? now : null;
  $('audit-timer').textContent = `活动计时：${Math.floor(auditSession.active / 1000)} 秒${running ? '' : '（已暂停）'}`;
}
async function startAuditedReview(dataset, item, version) {
  if (state.busy || state.loading || auditSession) return;
  setBusy(true);
  try {
    const url = `/api/datasets/${encodeURIComponent(dataset)}/records/${item.row_id}/review-session`;
    const session = await api(url, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({version})});
    $('audit-form').reset(); $('audit-error').textContent = '';
    for (const id of ['audit-decision', 'audit-reason', 'audit-note', 'audit-reviewer', 'audit-actor', 'audit-pause']) $(id).disabled = false;
    $('audit-sample-id').textContent = `样本 #${item.row_id} · 原标签 ${item.label}`;
    $('audit-sample').textContent = item.text;
    $('audit-submit').disabled = false; $('audit-submit').textContent = '提交复核'; $('audit-pause').textContent = '暂停计时';
    auditSession = {url, dataset, token:session.token, version, active:0, tick:null, paused:false, payload:null};
    $('audit-dialog').showModal(); auditUpdateClock();
  } catch (e) { toast(e.message); if (e.status === 409) await refresh().catch(() => {}); }
  finally { setBusy(false); }
}
for (const event of ['visibilitychange', 'focus', 'blur']) {
  (event === 'visibilitychange' ? document : window).addEventListener(event, auditUpdateClock);
}
setInterval(auditUpdateClock, 500);
$('audit-pause').addEventListener('click', () => {
  if (!auditSession || auditSession.payload) return;
  auditUpdateClock(); auditSession.paused = !auditSession.paused;
  $('audit-pause').textContent = auditSession.paused ? '继续计时' : '暂停计时';
  auditUpdateClock();
});
$('audit-cancel').addEventListener('click', () => $('audit-dialog').close());
$('audit-dialog').addEventListener('close', () => { auditSession = null; });
$('audit-form').addEventListener('submit', async event => {
  event.preventDefault();
  if (!auditSession || state.busy) return;
  auditUpdateClock();
  if (!auditSession.payload) auditSession.payload = {token:auditSession.token, version:auditSession.version,
    status:$('audit-decision').value, reason_code:$('audit-reason').value, note:$('audit-note').value,
    reviewer:$('audit-reviewer').value, actor_declaration:$('audit-actor').value, active_ms:Math.floor(auditSession.active)};
  for (const id of ['audit-decision', 'audit-reason', 'audit-note', 'audit-reviewer', 'audit-actor', 'audit-pause']) $(id).disabled = true;
  const session = auditSession;
  $('audit-submit').disabled = true; $('audit-error').textContent = '';
  try {
    await api(`${session.url}/finish`, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(session.payload)});
    $('audit-dialog').close();
    if (state.dataset === session.dataset) await refresh();
    toast('复核决定与说明已记录');
  } catch (e) {
    $('audit-error').textContent = `${e.message}${e.status ? ' 请取消并重新开始复核。' : ' 可重试同一决定。'}`;
    $('audit-submit').textContent = '重试提交';
    if (!e.status) $('audit-submit').disabled = false;
  }
});
$('percentage').addEventListener('input', event => $('percentage-value').textContent = `${event.target.value}%`);
$('select-page').addEventListener('change', event => {
  document.querySelectorAll('.row-select').forEach(input => { input.checked = event.target.checked; });
  $('restore-selected').disabled = !document.querySelector('.row-select:checked');
  $('confirm-selected').disabled = !document.querySelector('.row-select:checked');
});
$('confirm-selected').addEventListener('click', async () => {
  const row_ids = [...document.querySelectorAll('.row-select:checked')].map(input => Number(input.value));
  if (!state.dataset || !row_ids.length || state.busy || state.loading || !state.info || state.info.id !== state.dataset) return;
  const version = state.info.version;
  setBusy(true);
  try {
    const result = await api(`/api/datasets/${encodeURIComponent(state.dataset)}/confirm`, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({row_ids, version})});
    await refresh(); toast(`已记录 ${result.confirmed} 条复核决定；不代表确认投毒`);
  } catch(e) { toast(e.message); if (e.status === 409) await refresh().catch(() => {}); }
  finally { setBusy(false); }
});
$('restore-selected').addEventListener('click', async () => {
  const row_ids = [...document.querySelectorAll('.row-select:checked')].map(input => Number(input.value));
  if (!state.dataset || !row_ids.length || state.busy || state.loading || !state.info || state.info.id !== state.dataset) return;
  const version = state.info.version;
  setBusy(true);
  try {
    const result = await api(`/api/datasets/${encodeURIComponent(state.dataset)}/restore`, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({row_ids, version})});
    await refresh(); toast(`已恢复 ${result.restored} 条样本`);
  } catch(e) { toast(e.message); if (e.status === 409) await refresh().catch(() => {}); }
  finally { setBusy(false); }
});
$('method').addEventListener('change', event => {
  const value = event.target.value;
  $('method-note').textContent = !value
    ? '请先选择方法；筛查分数是排序线索，不代表已确认污染。'
    : value === 'multi_signal'
    ? '自动判断重复标记、唯一结构化尾部或谱异常，并按复核预算分配队列；只能覆盖尾部标记类构造，仍需人工复核。'
    : value === 'shared_marker'
      ? '只检查同标签样本中重复出现的句末标记；适用于可复用尾部标记，不覆盖所有后门。重新筛查会重置复核状态。'
      : value.startsWith('trained_')
        ? `研究候选，尚未证明普遍清洗有效。英文模型，200—15000条；本地训练375次更新，最多128 token。${value === 'trained_spectral_layers' ? '新来源受控实验出现跨层无收益，不能推断通用有效，详见下方全部对照。' : '单层与跨层表现会随数据变化。'}`
      : value.startsWith('frozen_')
        ? '英文固定编码器线索，8—15000条；最多256 token。未在当前数据上微调不等于模型已认证无污染。'
      : value.startsWith('neural_')
        ? '英文实验模型；200—15000 条，需 GPU 训练。同分按文件顺序排列，重新筛查重置复核状态。'
        : '同分按文件顺序排列；重新筛查会重置已有复核状态，并保留操作记录。';
  setBusy(state.busy);
});
$('datasets').addEventListener('change', async event => { state.dataset = event.target.value; state.info = null; state.activeJob = false; state.submission = null; state.page = 1; setBusy(state.busy); try { await refresh(); await pollJobs(); } catch(e) { toast(e.message); } });
$('fixed-count').addEventListener('input', () => setBusy(state.busy));
$('fixed-review-form').addEventListener('submit', async event => {
  event.preventDefault();
  if ($('fixed-create').disabled || !state.info || state.info.id !== state.dataset) return;
  const dataset = state.dataset, version = state.info.version, count = Number($('fixed-count').value);
  setBusy(true);
  try {
    const response = await fetch(`/api/datasets/${encodeURIComponent(dataset)}/fixed-review-package`, {
      method:'POST', headers:{'Content-Type':'application/json', 'X-Local-Token':token}, body:JSON.stringify({version, count})
    });
    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      const error = new Error(payload.error || `生成失败 (${response.status})`); error.status = response.status; throw error;
    }
    const url = URL.createObjectURL(await response.blob());
    const anchor = document.createElement('a'); anchor.href = url; anchor.download = `fixed-review-organizer-${dataset.slice(0, 8)}.zip`;
    document.body.append(anchor); anchor.click(); anchor.remove(); setTimeout(() => URL.revokeObjectURL(url), 30000);
    toast('组织者包已生成；仅将 queue.json 交给复核者。');
  } catch (e) { toast(e.message); if (e.status === 409) await refresh().catch(() => {}); }
  finally { setBusy(false); }
});
$('fixed-apply-form').addEventListener('submit', async event => {
  event.preventDefault();
  const dataset = state.dataset, pkg = $('fixed-package').files[0], result = $('fixed-results').files[0];
  if (!dataset || !pkg || !result || state.busy) { toast('请选择数据集、组织者包和结果文件。'); return; }
  if (pkg.size > 90 * 1024 * 1024 || result.size > 40 * 1024 * 1024) { toast('文件超过允许大小。'); return; }
  setBusy(true);
  try {
    const sha = async file => Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', await file.arrayBuffer())), b => b.toString(16).padStart(2, '0')).join('');
    const [packageHash, resultHash] = await Promise.all([sha(pkg), sha(result)]);
    const submit = async action => {
      const form = new FormData(); form.append('package', pkg); form.append('results', result);
      form.append('package_sha', packageHash); form.append('results_sha', resultHash); form.append('action', action);
      return api(`/api/datasets/${encodeURIComponent(dataset)}/fixed-review-apply`, {method:'POST', body:form});
    };
    const preview = await submit('preview');
    $('fixed-apply-status').textContent = `已检查 ${preview.total} 条，${preview.apply_count} 条将回写，${preview.skipped} 条跳过。结果 SHA-256：${resultHash}`;
    if (!window.confirm(`即将回写 ${preview.apply_count} 条决定，跳过 ${preview.skipped} 条。请确认已备份且结果来自预期复核者。继续？`)) return;
    const applied = await submit('apply');
    $('fixed-apply-status').textContent = `已回写 ${applied.result.applied} 条；结果 SHA-256：${resultHash}`;
    await refresh(); toast('复核结果已回写。');
  } catch(e) { $('fixed-apply-status').textContent = e.message; toast(e.message); }
  finally { setBusy(false); }
});
const navigationLinks = [...document.querySelectorAll('.side-nav a')];
const navigationSections = navigationLinks.map(link => document.getElementById(link.hash.slice(1)));
let navigationPending = false;
function updateNavigation() {
  navigationPending = false;
  let active = 0;
  navigationSections.forEach((section, index) => { if (section && section.getBoundingClientRect().top <= 140) active = index; });
  navigationLinks.forEach((link, index) => {
    link.classList.toggle('active', index === active);
    if (index === active) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  });
}
window.addEventListener('scroll', () => {
  if (!navigationPending) { navigationPending = true; requestAnimationFrame(updateNavigation); }
}, {passive:true});
updateNavigation();
$('filter').addEventListener('change', async () => { state.page = 1; try { await refresh(); } catch(e) { toast(e.message); } });
$('prev').addEventListener('click', async () => { if (state.page > 1) {state.page--; try {await refresh();} catch(e){toast(e.message);} } });
$('next').addEventListener('click', async () => { if (state.page < state.pages) {state.page++; try {await refresh();} catch(e){toast(e.message);} } });
$('demo').addEventListener('click', async () => {
  setBusy(true);
  try { const data = await api('/api/demo', {method:'POST'}); await refreshList(data.id); $('filter').value='pending'; await refresh(); toast('虚构示例数据已导入'); }
  catch(e) {toast(e.message);} finally {setBusy(false);}
});
$('file').addEventListener('change', async event => {
  const file = event.target.files[0]; if (!file) return;
  setBusy(true);
  try { const form = new FormData(); form.append('file', file); for (const key of ['source', 'license', 'label0', 'label1']) form.append(key, $(`import-${key}`).value); const data = await api('/api/datasets', {method:'POST', body:form}); await refreshList(data.id); $('filter').value='pending'; await refresh(); toast('数据导入成功'); }
  catch(e) {toast(e.message);} finally {event.target.value=''; setBusy(false);}
});
$('screen').addEventListener('click', async () => {
  if (!state.dataset || state.busy || state.activeJob || !state.info || state.info.id !== state.dataset || screeningLimit()) return;
  if (state.info.scanned && !window.confirm('重新筛查成功后会重置本数据集复核状态。执行中发生人工复核时，旧任务将拒绝覆盖。继续吗？')) return;
  const dataset = state.dataset;
  const body = JSON.stringify({method:$('method').value, percentage:Number($('percentage').value), version:state.info.version,
    execution_profile:$('method').value.startsWith('trained_') ? $('screen-profile').value : 'reference_fp32'});
  const signature = `${dataset}:${body}`;
  if (!state.submission || state.submission.signature !== signature) {
    state.submission = {signature, key:crypto.randomUUID()};
  }
  setBusy(true);
  try {
    await api(`/api/datasets/${encodeURIComponent(dataset)}/jobs`, {method:'POST', headers:{'Content-Type':'application/json', 'Idempotency-Key':state.submission.key}, body});
    state.submission = null;
    toast('任务已持久保存；可以关闭网页，稍后查看状态。');
    await pollJobs();
  } catch(e) { toast(e.message); if (e.status === 409) await refresh().catch(() => {}); }
  finally { setBusy(false); }
});
const jobLabels = {queued:'排队', running:'执行中', cancel_requested:'等待安全取消', succeeded:'已提交结果', failed:'失败', conflict:'版本冲突', cancelled:'已取消', interrupted:'中断，可显式恢复'};
const stageLabels = {queued:'等待工作进程', starting:'校验输入', computing:'模型计算', training:'模型训练', evaluating:'独立测试', evaluation_restored:'已恢复完成的对照', representations:'提取多层表示', spectral_scoring:'类内谱分析', checkpoint_loaded:'评分已恢复', ready_to_commit:'校验并提交', committed:'提交完成'};
let jobPollId = 0;
async function pollJobs() {
  const dataset = state.dataset, requestId = ++jobPollId;
  const data = await api(`/api/jobs${dataset ? `?dataset=${encodeURIComponent(dataset)}` : ''}`);
  if (requestId !== jobPollId || dataset !== state.dataset) return;
  $('worker-status').textContent = data.worker_online ? '本地工作进程在线；任务由独立进程执行。' : '工作进程未就绪；排队任务不会丢失。请使用“启动语盾.cmd”或单独启动 app/jobs.py。';
  const items = dataset ? data.jobs : [];
  const previouslyActive = state.activeJob;
  state.activeJob = items.some(item => ['queued','running','cancel_requested'].includes(item.status));
  $('job-records').replaceChildren();
  $('job-empty').hidden = items.length > 0;
  for (const item of items) {
    const tr = document.createElement('tr');
    cell(tr, `${item.id.slice(0, 8)} · ${item.kind === 'evaluation' ? '三组独立评估' : item.method}`);
    const status = cell(tr, `${jobLabels[item.status] || item.status} / ${stageLabels[item.stage] || jobLabels[item.stage] || item.stage}`);
    if (item.error) { const note = document.createElement('small'); note.textContent = item.error; status.append(note); }
    const training = item.training_total ? ` · ${item.training_scope || 'main'} · 更新 ${item.training_step}/${item.training_total}${item.training_checkpoint_hash ? ' · 已有训练检查点' : ''}` : '';
    cell(tr, `v${item.dataset_version} · ${item.execution_profile || 'reference_fp32'} · 第${item.attempt}次${training}${item.checkpoint_hash ? ' · 已有评分检查点' : ''}`);
    const actions = document.createElement('td'); tr.append(actions);
    const action = ['queued','running'].includes(item.status) ? 'cancel' : item.resumable ? 'retry' : null;
    if (action) {
      const button = document.createElement('button'); button.className = 'page-button';
      button.textContent = action === 'cancel' ? '请求取消' : '校验并恢复';
      button.addEventListener('click', async () => {
        button.disabled = true;
        try { await api(`/api/jobs/${encodeURIComponent(item.id)}/${action}`, {method:'POST'}); await pollJobs(); }
        catch(e) { toast(e.message); button.disabled = false; }
      });
      actions.append(button);
    }
    $('job-records').append(tr);
  }
  setBusy(state.busy);
  const evaluationStamp = `${dataset}:${items.filter(item => item.kind === 'evaluation').map(item => `${item.id}/${item.status}`).join(',')}`;
  if (evaluationStamp !== lastEvaluationStamp) { lastEvaluationStamp = evaluationStamp; await loadEvaluation(); }
  const newest = items.find(item => item.status === 'succeeded' && item.kind !== 'evaluation');
  if (state.info && ((newest && newest.result && newest.result.version > state.info.version) || (previouslyActive && !state.activeJob))) {
    await refresh();
  }
}
async function watchJobs() {
  try { await pollJobs(); }
  catch(e) { $('worker-status').textContent = `任务状态暂不可用：${e.message}；不会自动重发提交。`; }
  finally { setTimeout(watchJobs, 2000); }
}
let evaluationRequest = 0, evaluationSubmission = null, lastEvaluationStamp = '';
const comparisonLabels = {unfiltered:'未清洗', reviewed:'当前复核版本', random_equal_budget:'同预算随机'};
async function loadEvaluation() {
  const dataset = state.dataset, requestId = ++evaluationRequest;
  $('evaluation-report').classList.add('disabled');
  $('evaluation-report').href = '#';
  $('evaluation-records').replaceChildren();
  if (!dataset) { $('evaluation-status').textContent = '尚未选择数据集。'; return; }
  const result = await api(`/api/datasets/${encodeURIComponent(dataset)}/evaluation`);
  if (requestId !== evaluationRequest || dataset !== state.dataset) return;
  if (!result) { $('evaluation-status').textContent = '该数据集尚无完成的独立评估；排队和执行状态见任务控制台。'; return; }
  $('evaluation-report').href = `/api/datasets/${encodeURIComponent(dataset)}/evaluation/report`;
  $('evaluation-report').classList.remove('disabled');
  const report = result.result;
  if (report.kind !== 'independent_three_group_comparison') {
    $('evaluation-status').textContent = '存在旧版评估，可下载查看；不将旧协议与新三组同预算结果混用。'; return;
  }
  $('evaluation-status').textContent = `${result.stale ? '已过期：复核版本已变，请重新评估。' : '已完成：与当前复核版本匹配。'} v${result.dataset_version} · ${report.runs.length}次训练 · 每组${report.protocol.optimizer_steps}次更新 · ${report.protocol.execution_profile ? report.protocol.execution_profile.name : 'reference_fp32'}${report.protocol.engineering_smoke_only ? ' · 仅工程验收，不能作防护结论' : ''}`;
  for (const run of report.runs) {
    const tr = document.createElement('tr');
    cell(tr, `${comparisonLabels[run.identity.configuration]} / ${run.identity.seed}`);
    cell(tr, `${run.training.training_rows} / ${run.removed_rows}`);
    cell(tr, `${(run.classification.accuracy * 100).toFixed(2)}% / ${run.classification.macro_f1.toFixed(3)}`);
    cell(tr, run.risk ? `${run.risk.targeted_with_modified} / ${run.risk.source_count}` : '未测');
    cell(tr, run.risk ? `${run.risk.paired_flip} / ${run.risk.original_correct}${run.risk.conditional_flip_rate === null ? '（未定义）' : ''}` : '未测');
    $('evaluation-records').append(tr);
  }
  $('evaluation-note').textContent = report.limits.join(' ');
}
for (const id of ['evaluation-file', 'evaluation-seeds', 'evaluation-steps', 'evaluation-profile']) $(id).addEventListener('change', () => { evaluationSubmission = null; setBusy(state.busy); });
$('evaluate-submit').addEventListener('click', async () => {
  const file = $('evaluation-file').files[0];
  if (!file || state.busy || state.loading || state.activeJob || !state.info || state.info.id !== state.dataset || !state.info.scanned) return;
  const dataset = state.dataset;
  const signature = `${dataset}:${state.info.version}:${$('evaluation-seeds').value}:${$('evaluation-steps').value}:${$('evaluation-profile').value}`;
  if (!evaluationSubmission || evaluationSubmission.signature !== signature || evaluationSubmission.file !== file) {
    evaluationSubmission = {signature, file, key:crypto.randomUUID()};
  }
  const form = new FormData(); form.append('file', file); form.append('version', state.info.version);
  form.append('execution_profile', $('evaluation-profile').value);
  form.append('seeds', JSON.stringify($('evaluation-seeds').value.split(',').map(Number))); form.append('steps', $('evaluation-steps').value);
  setBusy(true);
  try {
    await api(`/api/datasets/${encodeURIComponent(dataset)}/evaluation/jobs`, {method:'POST', headers:{'Idempotency-Key':evaluationSubmission.key}, body:form});
    evaluationSubmission = null;
    toast('独立评估已持久保存；测试文件仅用于评估，不进入筛查。');
    await pollJobs();
  } catch(e) { toast(e.message); if (e.status === 409) await refresh().catch(() => {}); }
  finally { setBusy(false); }
});
$('method').dispatchEvent(new Event('change'));
refreshList().then(() => watchJobs()).catch(e => { toast(e.message); watchJobs(); });
