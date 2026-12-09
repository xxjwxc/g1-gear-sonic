'use strict';

const $ = (id) => document.getElementById(id);
const video = $('video');
const canvas = $('skel');
const ctx = canvas.getContext('2d');

let clip = '';
let info = null;
let payload = null;
let taskId = '';
let logLen = 0;
let pollTimer = null;
let statusTimer = null;
let checksOk = false;
let mode = 'idle';           // idle | preview | show
let contentEpoch = 0;
let autoStopped = false;
let TX = null, W = 0, H = 0;

async function api(path, opts) {
  const r = await fetch(path, opts);
  const j = await r.json();
  if (j.error) throw new Error(j.error);
  return j;
}
const post = (path, body) => api(path, {
  method: 'POST', headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body || {})
});

function setStep(n) {
  document.querySelectorAll('.step').forEach((el) => {
    const s = Number(el.dataset.step);
    el.classList.toggle('active', s === n);
    el.classList.toggle('done', s < n);
  });
}

function say(el, text, kind) {
  el.textContent = text;
  el.className = 'state' + (kind ? ' ' + kind : '');
}

// --------------------------------------------------------------------------- //
// 连接配置
// --------------------------------------------------------------------------- //
const CFG_KEYS = ['ip', 'user', 'password', 'dest', 'deploy_dir', 'iface'];

async function loadConfig() {
  const c = await api('/api/config');
  for (const role of ['train', 'robot']) {
    for (const k of CFG_KEYS) {
      const el = $('cf-' + role + '-' + k);
      if (el) el.value = (c.hosts[role] || {})[k] || '';
    }
  }
}

$('btnCfg').onclick = () => $('cfgPanel').classList.toggle('hidden');
$('btnCfgSave').onclick = async () => {
  const body = { train: {}, robot: {} };
  for (const role of ['train', 'robot']) {
    for (const k of CFG_KEYS) {
      const el = $('cf-' + role + '-' + k);
      if (el) body[role][k] = el.value.trim();
    }
  }
  try {
    await post('/api/config', body);
    $('btnCfgSave').textContent = '已保存';
    setTimeout(() => { $('btnCfgSave').textContent = '保存'; }, 1500);
  } catch (e) { alert('保存失败：' + e.message); }
};

// --------------------------------------------------------------------------- //
// 1. 上传
// --------------------------------------------------------------------------- //
const fileInput = $('file');
let picked = null;

function pick(f) {
  if (!f) return;
  picked = f;
  $('fileName').textContent = f.name + '  ·  ' + (f.size / 1048576).toFixed(1) + ' MB';
  $('btnUpload').disabled = false;
}
$('btnPick').onclick = () => fileInput.click();
fileInput.onchange = () => pick(fileInput.files[0]);
const drop = $('drop');
drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', (e) => {
  e.preventDefault(); drop.classList.remove('over');
  if (e.dataTransfer.files.length) pick(e.dataTransfer.files[0]);
});

$('btnUpload').onclick = async () => {
  if (!picked) return;
  $('btnUpload').disabled = true;
  $('parseLog').textContent = '';
  say($('parseState'), '正在上传 ' + picked.name + ' …');
  try {
    const r = await api('/api/upload?name=' + encodeURIComponent(picked.name),
                        { method: 'POST', body: picked });
    clip = r.clip;
    setStep(2);
    await startParse();
  } catch (e) {
    say($('parseState'), '上传失败：' + e.message, 'bad');
    $('btnUpload').disabled = false;
  }
};

// --------------------------------------------------------------------------- //
// 2. 解析
// --------------------------------------------------------------------------- //
async function startParse() {
  say($('parseState'), '解析中，日志会实时刷出来 …');
  try {
    const r = await post('/api/parse', { clip });
    taskId = r.task; logLen = 0;
    clearInterval(pollTimer);
    pollTimer = setInterval(pollTask, 500);
  } catch (e) {
    say($('parseState'), '启动解析失败：' + e.message, 'bad');
  }
}

async function pollTask() {
  let r;
  try { r = await api('/api/task?id=' + taskId + '&since=' + logLen); }
  catch (e) { return; }
  logLen = r.total;
  if (r.lines.length) {
    const box = $('parseLog');
    box.textContent += (box.textContent ? '\n' : '') + r.lines.join('\n');
    box.scrollTop = box.scrollHeight;
  }
  if (r.status === 'running') return;
  clearInterval(pollTimer); pollTimer = null;
  if (r.status !== 'ok') {
    say($('parseState'), '解析失败，看上面的日志。', 'bad');
    $('btnUpload').disabled = false;
    return;
  }
  say($('parseState'), '解析完成。', 'ok');
  await loadClip();
  await loadSkeleton();
  setStep(3);
}

// --------------------------------------------------------------------------- //
// 3. 演示
// --------------------------------------------------------------------------- //
async function loadClip() {
  info = await api('/api/clip?clip=' + clip);
  if (info.video) {
    video.src = '/media/' + clip + '/' + info.video;
    video.load();
  }
  $('parseProducts').innerHTML =
    '<span>片段 <b>' + escapeHtml(info.name) + '</b></span>' +
    '<span>参考动作 <b>' + info.frames + ' 帧</b></span>' +
    '<span>帧率 <b>' + (info.fps || '—') + ' Hz</b></span>' +
    '<span>时长 <b>' + (info.duration ? info.duration.toFixed(2) + ' s' : '—') + '</b></span>' +
    '<span>音轨 <b>' + (info.audio ? '有' : '无') + '</b></span>';
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
}

async function loadSkeleton() {
  payload = await api('/api/skeleton?clip=' + clip);
  TX = null;
  resizeCanvas();
  drawFrame(0);
  mode = 'preview';
  await runPrecheck();
}

function resizeCanvas() {
  const r = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(r.width * dpr));
  canvas.height = Math.max(1, Math.round(r.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  W = r.width; H = r.height; TX = null;
}
new ResizeObserver(() => { if (payload) { resizeCanvas(); drawFrame(currentFrame()); } }).observe(canvas);

function raw(i, f) {
  const x = f[i * 3], y = f[i * 3 + 1], z = f[i * 3 + 2];
  return [-(y + 0.30 * x), -z];
}
function computeTX() {
  const f0 = payload.frames[0], us = [], vs = [];
  for (let i = 0; i < payload.joints.length; i++) {
    const p = raw(i, f0); us.push(p[0]); vs.push(p[1]);
  }
  const minU = Math.min(...us), maxU = Math.max(...us), maxV = Math.max(...vs);
  const spanU = Math.max(1, maxU - minU), spanV = Math.max(1, Math.max(...vs) - Math.min(...vs));
  TX = { k: Math.min((W - 60) / spanU, (H - 70) / spanV), mu: (minU + maxU) / 2, maxV };
}
function pt(i, f) {
  const p = raw(i, f);
  return [W / 2 + (p[0] - TX.mu) * TX.k, H - 30 - (TX.maxV - p[1]) * TX.k];
}
function jointColor(i) {
  const n = (payload.joints[i] || '').toLowerCase();
  if (n.indexOf('left') >= 0) return '#4d8fd0';
  if (n.indexOf('right') >= 0) return '#d97064';
  return '#9aa8b4';
}
function drawFrame(idx) {
  if (!payload || !payload.frames.length || !W) return;
  if (!TX) computeTX();
  idx = Math.max(0, Math.min(payload.frames.length - 1, idx));
  const f = payload.frames[idx];
  ctx.clearRect(0, 0, W, H);

  ctx.strokeStyle = '#2b343c'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(0, H - 30); ctx.lineTo(W, H - 30); ctx.stroke();
  ctx.strokeStyle = '#232b32';
  for (let x = W / 2 - 150; x <= W / 2 + 150; x += 50) {
    ctx.beginPath(); ctx.moveTo(x, H - 30); ctx.lineTo(x - 12, H - 18); ctx.stroke();
  }

  ctx.lineCap = 'round';
  for (const [a, b] of payload.bones) {
    const p1 = pt(a, f), p2 = pt(b, f);
    ctx.strokeStyle = jointColor(b); ctx.lineWidth = 2.4;
    ctx.beginPath(); ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.stroke();
  }
  for (let i = 0; i < payload.joints.length; i++) {
    const p = pt(i, f);
    ctx.fillStyle = jointColor(i);
    ctx.beginPath(); ctx.arc(p[0], p[1], 2.6, 0, Math.PI * 2); ctx.fill();
  }
  ctx.fillStyle = '#8593a0'; ctx.font = '12px ui-monospace, Consolas, monospace';
  ctx.fillText('frame ' + idx + ' / ' + (payload.frames.length - 1), 12, 20);
}

function currentFrame() {
  if (!payload) return 0;
  const t = (mode === 'show') ? Math.max(0, Date.now() / 1000 - contentEpoch) : video.currentTime;
  return Math.round(t * payload.fps);
}

$('btnPlay').onclick = () => {
  if (!video.src) return;
  if (video.paused) video.play().catch(() => {}); else video.pause();
};
video.addEventListener('play', () => { $('btnPlay').textContent = '暂停'; });
video.addEventListener('pause', () => { $('btnPlay').textContent = '播放'; });
$('seek').oninput = () => {
  if (!video.duration) return;
  video.currentTime = video.duration * Number($('seek').value) / 1000;
};

function frameLoop() {
  requestAnimationFrame(frameLoop);
  if (!payload) return;
  let t, idx;
  if (mode === 'show') {
    t = Date.now() / 1000 - contentEpoch;
    if (t < 0) {
      say($('showState'), '倒数 ' + (-t).toFixed(1) + ' s，机器人正在进入舞蹈模式。');
      drawFrame(0);
      return;
    }
    if (video.paused) { video.currentTime = t; video.play().catch(() => { video.muted = true; video.play().catch(() => {}); }); }
    else if (Math.abs(video.currentTime - t) > 0.2) { try { video.currentTime = t; } catch (e) {} }
    idx = Math.round(t * payload.fps);
    const dur = (video.duration && isFinite(video.duration)) ? video.duration : (info.duration || 0);
    say($('showState'), '演出中 ' + t.toFixed(1) + ' / ' + dur.toFixed(1) + ' s');
    if (!autoStopped && dur && t > dur + 2.5) {
      autoStopped = true;
      finishShow('stop');
    }
  } else {
    t = video.currentTime;
    idx = Math.round(t * payload.fps);
  }
  drawFrame(idx);
  const dur = video.duration && isFinite(video.duration) ? video.duration : 0;
  $('time').textContent = t.toFixed(2) + ' / ' + dur.toFixed(2) + ' s';
  if (mode !== 'show' && dur) $('seek').value = String(Math.round(t / dur * 1000));
}
requestAnimationFrame(frameLoop);

// --------------------------------------------------------------------------- //
// 4. 演出
// --------------------------------------------------------------------------- //
async function runPrecheck() {
  if (!clip) return;
  $('precheckHint').textContent = '正在检查 …';
  try {
    const r = await post('/api/show', { action: 'precheck', clip });
    renderChecks(r.checks);
    $('precheckHint').textContent = '';
  } catch (e) {
    $('precheckHint').textContent = '预检失败：' + e.message;
    checksOk = false; updateShowButton();
  }
}

function renderChecks(checks) {
  const box = $('checks');
  box.innerHTML = '';
  checksOk = true;
  for (const c of checks) {
    const el = document.createElement('div');
    el.className = 'check' + (c.ok ? ' ok' : '');
    const head = document.createElement('div');
    head.innerHTML = '<span class="dot"></span>' + escapeHtml(c.name) + '：' + (c.ok ? '通过' : '未通过');
    const d = document.createElement('span');
    d.className = 'detail'; d.textContent = c.detail;
    el.appendChild(head); el.appendChild(d); box.appendChild(el);
    if (!c.ok && c.name !== '音轨') checksOk = false;
  }
  updateShowButton();
}

function updateShowButton() {
  $('btnShow').disabled = !(clip && checksOk && $('confirm').checked && mode !== 'show');
}
$('confirm').onchange = updateShowButton;
$('btnPrecheck').onclick = () => { if (clip) setStep(4); runPrecheck(); };
$('card4').addEventListener('click', () => { if (clip) setStep(4); });

$('btnShow').onclick = async () => {
  $('btnShow').disabled = true;
  say($('showState'), '正在起发流、等 .46 订阅 …');
  try {
    const r = await post('/api/show', { action: 'start', clip, confirmed: true });
    contentEpoch = Number(r.status.content_epoch || 0);
    if (!contentEpoch) throw new Error('发流端没返回 content_epoch');
    autoStopped = false;
    mode = 'show';
    $('btnEstop').disabled = false;
    clearInterval(statusTimer);
    statusTimer = setInterval(showStatus, 2000);
    say($('showState'), '已下发，等待开演。', 'ok');
  } catch (e) {
    say($('showState'), '开演失败：' + e.message, 'bad');
    updateShowButton();
  }
};

async function showStatus() {
  if (mode !== 'show') return;
  try {
    const r = await api('/api/show/status');
    if (r.pub && r.pub.error) clearInterval(statusTimer);
  } catch (e) {}
}

async function finishShow(action) {
  clearInterval(statusTimer); statusTimer = null;
  try {
    const r = await post('/api/show', { action, clip });
    $('showNotes').textContent = (r.notes || []).join('\n');
    say($('showState'), '已停止，运控交还完毕。', 'ok');
  } catch (e) {
    say($('showState'), '停止时出错：' + e.message, 'bad');
  }
  video.pause();
  video.muted = false;
  mode = 'preview';
  contentEpoch = 0;
  $('btnEstop').disabled = true;
  updateShowButton();
}
$('btnEstop').onclick = () => finishShow('estop');

loadConfig().catch(() => {});
