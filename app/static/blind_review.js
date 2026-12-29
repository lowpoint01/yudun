'use strict';
const $ = id => document.getElementById(id);
const localToken = document.querySelector('meta[name="local-token"]').content;
let current = null, elapsed = 0, lastTick = performance.now(), paused = false, pending = null;

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const body = await response.json();
  if (!response.ok) { const error = new Error(body.error || '请求失败'); error.status = response.status; throw error; }
  return body;
}

function tick() {
  const now = performance.now();
  if (current && !paused && !document.hidden && document.hasFocus() && !pending) elapsed += Math.max(0, now - lastTick);
  lastTick = now;
  $('clock').textContent = `活动计时：${Math.floor(elapsed / 1000)} 秒`;
}
setInterval(tick, 250);
document.addEventListener('visibilitychange', tick);
window.addEventListener('blur', tick);
window.addEventListener('focus', tick);

async function load() {
  const data = await api('/api/current', {method:'POST', headers:{'X-Local-Token':localToken}});
  current = null; pending = null;
  $('progress').textContent = `已处理 ${data.completed} / ${data.total} 条`;
  $('review').hidden = data.complete;
  $('results').hidden = !data.complete;
  if (data.complete) return;
  current = data; elapsed = 0; lastTick = performance.now(); paused = false;
  $('pause').textContent = '暂停计时'; $('decision').value = ''; $('reason').value = ''; $('note').value = '';
  $('sample').textContent = data.item.text;
  $('label').textContent = `观察标签：${data.item.label}`;
  $('score').textContent = `筛查分数：${data.item.score.toFixed(3)}`;
  $('clue').textContent = data.item.reason || '没有附加线索。';
}

$('pause').addEventListener('click', () => {
  tick(); paused = !paused; $('pause').textContent = paused ? '继续计时' : '暂停计时';
});
$('form').addEventListener('submit', async event => {
  event.preventDefault();
  if (!current) return;
  tick();
  if (!pending) pending = {session: current.session, request_id: crypto.randomUUID().replaceAll('-', ''),
    decision: $('decision').value, reason: $('reason').value, note: $('note').value,
    reviewer: $('reviewer').value, actor: $('actor').value, active_ms: Math.floor(elapsed)};
  $('submit').disabled = true; $('error').textContent = '';
  try {
    await api('/api/decision', {method:'POST', headers:{'Content-Type':'application/json', 'X-Local-Token':localToken}, body:JSON.stringify(pending)});
    await load();
  } catch (error) {
    if (error.status === 400) { pending = null; $('error').textContent = error.message; }
    else if (error.status === 409) { pending = null; $('error').textContent = `${error.message} 请刷新页面以重新开始当前条。`; }
    else $('error').textContent = '提交结果未知，请再次点击以安全重试同一决定。';
  } finally { $('submit').disabled = false; }
});
load().catch(error => { $('error').textContent = error.message; });
