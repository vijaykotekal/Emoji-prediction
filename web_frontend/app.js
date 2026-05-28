const EMOJI_BY_LABEL = {
  angry: '\u{1F620}',
  disgust: '\u{1F922}',
  fear: '\u{1F628}',
  happy: '\u{1F60A}',
  neutral: '\u{1F610}',
  sad: '\u{1F622}'
};

const CANONICAL_LABELS = ['angry','disgust','fear','happy','neutral','sad'];
const DEFAULT_LABEL = 'neutral';

const HISTORY_KEY = 'emotion_demo_history_v2';
let currentFile = null;
let recorder = null;
let recorderChunks = [];
let recorderStream = null;
function pageMode() { return (document.body && document.body.dataset && document.body.dataset.mode) || ''; }

function qs(sel, root = document) { return root.querySelector(sel); }
function qsa(sel, root = document) { return Array.from(root.querySelectorAll(sel)); }

function normalizeLabel(label) {
  const value = String(label || '').toLowerCase();
  if (value.includes('angry')) return 'angry';
  if (value.includes('disgust')) return 'disgust';
  if (value.includes('fear')) return 'fear';
  if (value.includes('happy') || value.includes('pleasant') || value.includes('surprise')) return 'happy';
  if (value.includes('sad')) return 'sad';
  if (value.includes('neutral')) return 'neutral';
  return DEFAULT_LABEL;
}

function emojiForLabel(label) {
  return EMOJI_BY_LABEL[normalizeLabel(label)];
}

function normalizeScores(scores) {
  const normalized = Object.fromEntries(CANONICAL_LABELS.map(label => [label, 0]));
  Object.entries(scores || {}).forEach(([label, value]) => {
    normalized[normalizeLabel(label)] += Number(value) || 0;
  });
  return normalized;
}

function loadHistory() {
  try { return JSON.parse(localStorage.getItem(HISTORY_KEY) || '[]'); } catch { return []; }
}
function saveHistory(items) { localStorage.setItem(HISTORY_KEY, JSON.stringify(items)); }
function addHistory(entry) {
  const items = loadHistory();
  items.push(entry);
  saveHistory(items.slice(-24));
  renderHistory();
}

function renderHistory() {
  const host = qs('#history');
  if (!host) return;
  const items = loadHistory().slice().reverse();
  host.innerHTML = items.length ? '' : '<div class="small">No predictions yet.</div>';
  items.forEach(item => {
    const predicted = normalizeLabel(item.predicted);
    const div = document.createElement('div');
    div.className = 'history-item';
    div.innerHTML = `<strong>${predicted}</strong> ${emojiForLabel(predicted)}<div class="small">${item.filename || 'text'} - ${new Date(item.ts).toLocaleString()}</div>`;
    host.appendChild(div);
  });
}

function drawProbChart(scores) {
  const canvas = qs('#probChart');
  if (!canvas || !scores) return;
  scores = normalizeScores(scores);
  const ctx = canvas.getContext('2d');
  const keys = CANONICAL_LABELS;
  canvas.width = canvas.clientWidth || 600;
  canvas.height = canvas.clientHeight || 140;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = '#e5e7eb';
  ctx.font = '12px Segoe UI';
  const max = Math.max(...keys.map(k => scores[k] || 0), 0.001);
  const barW = canvas.width / keys.length;
  keys.forEach((k, i) => {
    const val = scores[k] || 0;
    const barH = (val / max) * (canvas.height - 28);
    const x = i * barW + 6;
    const y = canvas.height - barH - 18;
    ctx.fillStyle = '#38bdf8';
    ctx.fillRect(x, y, Math.max(4, barW - 12), barH);
    ctx.fillStyle = '#cbd5e1';
    ctx.fillText(k.slice(0, 7), x, canvas.height - 4);
  });
}

function drawWaveform(arrayBuffer) {
  const canvas = qs('#wave');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  canvas.width = canvas.clientWidth || 600;
  canvas.height = canvas.clientHeight || 140;
  ctx.fillStyle = '#0f172a';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return;
  const ac = new AudioCtx();
  ac.decodeAudioData(arrayBuffer.slice(0)).then(buf => {
    const data = buf.getChannelData(0);
    const step = Math.max(1, Math.floor(data.length / canvas.width));
    ctx.strokeStyle = '#22c55e';
    ctx.beginPath();
    for (let x = 0; x < canvas.width; x++) {
      let sum = 0;
      const start = x * step;
      for (let j = 0; j < step && start + j < data.length; j++) sum += Math.abs(data[start + j]);
      const v = sum / step;
      const y = canvas.height / 2 + (v * (canvas.height / 2 - 8)) * (x % 2 === 0 ? -1 : 1);
      if (x === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }).catch(() => {});
}

async function submitPredict(formData, endpoint = '/predict') {
  const res = await fetch(endpoint, { method: 'POST', body: formData });
  return await res.json();
}

function renderPrediction(j) {
  const predictedLabel = normalizeLabel(j.predicted);
  const emoji = emojiForLabel(predictedLabel);
  const scores = normalizeScores(j.scores);
  const view = { ...j, predicted: predictedLabel, emoji, scores };
  const bigEmoji = qs('#bigEmoji');
  if (bigEmoji) bigEmoji.textContent = emoji;
  const result = qs('#result');
  if (result) result.textContent = JSON.stringify(view, null, 2);
  const predicted = qs('#predictedLabel');
  if (predicted) predicted.textContent = predictedLabel;
  const score = qs('#scoreValue');
  if (score) score.textContent = String(j.score ?? '');
  drawProbChart(scores);
  addHistory({
    ts: Date.now(),
    filename: j.filename || '',
    predicted: predictedLabel,
    emoji,
    score: j.score || 0
  });
}

function encodeWav(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeString = (offset, string) => { for (let i = 0; i < string.length; i++) view.setUint8(offset + i, string.charCodeAt(i)); };
  writeString(0, 'RIFF');
  view.setUint32(4, 36 + samples.length * 2, true);
  writeString(8, 'WAVE');
  writeString(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, 'data');
  view.setUint32(40, samples.length * 2, true);
  let offset = 44;
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([view], { type: 'audio/wav' });
}

function setupAudioPreview() {
  const fileInput = qs('#fileInput');
  if (!fileInput) return;
  fileInput.addEventListener('change', async () => {
    currentFile = fileInput.files[0] || null;
    if (currentFile) drawWaveform(await currentFile.arrayBuffer());
  });
}

function setupTextPage() {
  if (pageMode() !== 'text') return;
  const btn = qs('#predictBtn');
  if (!btn) return;
  btn.addEventListener('click', async () => {
    const transcript = qs('#transcript')?.value || '';
    const fd = new FormData();
    fd.append('transcript', transcript);
    const j = await submitPredict(fd);
    renderPrediction(j);
  });
}

function setupAudioPage() {
  if (pageMode() !== 'audio') return;
  const btn = qs('#predictBtn');
  if (!btn) return;
  btn.addEventListener('click', async () => {
    const input = qs('#fileInput');
    const file = input?.files[0];
    if (!file) return alert('Choose a WAV file first.');
    currentFile = file;
    const fd = new FormData();
    fd.append('file', file);
    const j = await submitPredict(fd);
    renderPrediction(j);
  });
  setupAudioPreview();
}

function setupCombinedPage() {
  if (pageMode() !== 'combined') return;
  const btn = qs('#predictBtn');
  if (!btn) return;
  btn.addEventListener('click', async () => {
    const file = qs('#fileInput')?.files[0];
    const transcript = qs('#transcript')?.value || '';
    const fd = new FormData();
    if (file) { currentFile = file; fd.append('file', file); }
    fd.append('transcript', transcript);
    const j = await submitPredict(fd);
    renderPrediction(j);
  });
  setupAudioPreview();
}

function setupBatchPage() {
  if (pageMode() !== 'batch') return;
  const btn = qs('#batchBtn');
  if (!btn) return;
  btn.addEventListener('click', async () => {
    const files = qs('#batchFiles')?.files || [];
    if (!files.length) return alert('Choose one or more WAV files.');
    const fd = new FormData();
    Array.from(files).forEach(file => fd.append('files', file));
    const res = await fetch('/predict_batch', { method: 'POST', body: fd });
    const j = await res.json();
    if (Array.isArray(j.results)) {
      j.results = j.results.map(item => {
        const predicted = normalizeLabel(item.predicted);
        return { ...item, predicted, emoji: emojiForLabel(predicted), scores: normalizeScores(item.scores) };
      });
    }
    const result = qs('#result');
    if (result) result.textContent = JSON.stringify(j, null, 2);
  });
}

async function setupReportPage() {
  if (pageMode() !== 'report') return;
  const host = qs('#reportJson');
  if (!host) return;
  try {
    const res = await fetch('/report-data');
    const data = await res.json();
    host.textContent = JSON.stringify(data, null, 2);
  } catch (error) {
    host.textContent = 'Failed to load report data.';
    console.warn('Failed to load report page data', error);
  }
}

function setupMicPage() {
  if (pageMode() !== 'microphone') return;
  const btn = qs('#micBtn');
  if (!btn) return;
  let recording = false;
  btn.addEventListener('click', async () => {
    if (!recording) {
      try {
        recorderStream = await navigator.mediaDevices.getUserMedia({ audio: true });
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        const ac = new AudioCtx();
        const src = ac.createMediaStreamSource(recorderStream);
        recorder = ac.createScriptProcessor(4096, 1, 1);
        recorderChunks = [];
        recorder.onaudioprocess = e => recorderChunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
        src.connect(recorder);
        recorder.connect(ac.destination);
        btn.textContent = 'Stop Recording';
        recording = true;
      } catch {
        alert('Microphone access was denied.');
      }
    } else {
      recording = false;
      btn.textContent = 'Start Recording';
      if (recorderStream) recorderStream.getTracks().forEach(t => t.stop());
      if (recorder) recorder.disconnect();
      const len = recorderChunks.reduce((sum, chunk) => sum + chunk.length, 0);
      const merged = new Float32Array(len);
      let offset = 0;
      for (const chunk of recorderChunks) { merged.set(chunk, offset); offset += chunk.length; }
      const wav = encodeWav(merged, 16000);
      currentFile = new File([wav], 'mic_recording.wav', { type: 'audio/wav' });
      const fd = new FormData();
      fd.append('file', currentFile);
      const j = await submitPredict(fd);
      renderPrediction(j);
    }
  });
}

function setupTabs() {
  qsa('[data-nav]').forEach(a => {
    if (a.getAttribute('href') === window.location.pathname) a.classList.add('active');
  });
}

async function loadModelsUI() {
  const sel = qs('#modelSelect');
  if (!sel) return;
  try {
    const res = await fetch('/models');
    const j = await res.json();
    sel.innerHTML = '';
    (j.available || []).forEach(name => {
      const opt = document.createElement('option'); opt.value = name; opt.textContent = name;
      if (j.selected && j.selected === name) opt.selected = true;
      sel.appendChild(opt);
    });
    sel.addEventListener('change', async () => {
      const fd = new FormData(); fd.append('model_name', sel.value);
      await fetch('/models/select', { method: 'POST', body: fd });
      alert('Model selection requested: ' + sel.value);
    });
  } catch (e) {
    console.warn('Failed to load models', e);
  }
}

window.addEventListener('DOMContentLoaded', () => {
  setupTabs();
  renderHistory();
  setupTextPage();
  setupAudioPage();
  setupCombinedPage();
  setupBatchPage();
  setupReportPage();
  setupMicPage();
  loadModelsUI();
});
