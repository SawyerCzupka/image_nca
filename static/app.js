// static/app.js
const GRID = 72;
const DISPLAY_SIZE = 576;
const SCALE = DISPLAY_SIZE / GRID;

const canvas = document.getElementById('nca-canvas');
const ctx = canvas.getContext('2d');

let ws = null;
let isPaused = false;
let isPainting = false;
let lossData = [];

// --- Loss chart ---
const lossChart = new Chart(document.getElementById('loss-chart'), {
  type: 'line',
  data: {
    labels: [],
    datasets: [{ label: 'Loss', data: [], borderColor: '#4af', borderWidth: 1, pointRadius: 0 }]
  },
  options: {
    animation: false,
    scales: {
      x: { display: false },
      y: { beginAtZero: true, ticks: { color: '#aaa' }, grid: { color: '#333' } }
    },
    plugins: { legend: { labels: { color: '#aaa' } } }
  }
});

function updateLossChart(losses) {
  lossChart.data.labels = losses.map((_, i) => i);
  lossChart.data.datasets[0].data = losses;
  lossChart.update();
}

// --- WebSocket ---
function connectWS() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.binaryType = 'arraybuffer';

  ws.onmessage = (e) => {
    if (e.data instanceof ArrayBuffer) {
      const rgba = new Uint8ClampedArray(e.data);
      const img = new ImageData(rgba, GRID, GRID);
      // draw scaled up
      const offscreen = document.createElement('canvas');
      offscreen.width = GRID;
      offscreen.height = GRID;
      offscreen.getContext('2d').putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(offscreen, 0, 0, DISPLAY_SIZE, DISPLAY_SIZE);
    }
  };

  ws.onclose = () => setTimeout(connectWS, 1000);
}

function sendMsg(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
}

// --- Canvas painting (damage) ---
canvas.addEventListener('mousedown', (e) => {
  if (e.button === 2) { sendMsg({ type: 'reset' }); return; }
  isPainting = true;
  paintAt(e);
});
canvas.addEventListener('mousemove', (e) => { if (isPainting) paintAt(e); });
canvas.addEventListener('mouseup', () => { isPainting = false; });
canvas.addEventListener('mouseleave', () => { isPainting = false; });
canvas.addEventListener('contextmenu', (e) => e.preventDefault());

function paintAt(e) {
  const rect = canvas.getBoundingClientRect();
  const x = Math.floor((e.clientX - rect.left) / SCALE);
  const y = Math.floor((e.clientY - rect.top) / SCALE);
  const r = parseInt(document.getElementById('brush-size').value);
  sendMsg({ type: 'damage', x, y, radius: r });
}

// --- Controls ---
document.getElementById('btn-reset').onclick = () => sendMsg({ type: 'reset' });

const btnPause = document.getElementById('btn-pause');
btnPause.onclick = () => {
  isPaused = !isPaused;
  btnPause.textContent = isPaused ? 'Resume' : 'Pause';
  sendMsg({ type: isPaused ? 'pause' : 'resume' });
};

const speedSlider = document.getElementById('speed');
const fpsLabel = document.getElementById('fps-label');
speedSlider.oninput = () => {
  const fps = parseInt(speedSlider.value);
  fpsLabel.textContent = `${fps} fps`;
  sendMsg({ type: 'speed', fps });
};

// --- Training form ---
document.getElementById('train-form').onsubmit = async (e) => {
  e.preventDefault();
  const form = new FormData();
  const fileInput = document.getElementById('train-image');
  if (fileInput.files[0]) form.append('image', fileInput.files[0]);
  form.append('experiment', document.getElementById('experiment').value);
  form.append('rotate', document.getElementById('rotate').checked);
  form.append('steps', document.getElementById('train-steps').value);
  await fetch('/train', { method: 'POST', body: form });
  document.getElementById('train-status').textContent = 'Training started...';
};

// --- Poll training status ---
setInterval(async () => {
  const r = await fetch('/train/status');
  const d = await r.json();
  if (d.running || d.step > 0) {
    const pct = d.total_steps > 0 ? ((d.step / d.total_steps) * 100).toFixed(1) : 0;
    document.getElementById('train-status').textContent =
      `Step ${d.step}/${d.total_steps} (${pct}%) | Loss: ${d.loss?.toFixed(5) ?? '—'} | ${d.running ? 'running' : 'done'}`;
  }
}, 1000);

// --- Poll loss history ---
setInterval(async () => {
  // piggyback loss from train status (add to local array)
  const r = await fetch('/train/status');
  const d = await r.json();
  if (d.loss !== null) {
    lossData.push(d.loss);
    if (lossData.length > 500) lossData = lossData.slice(-500);
    updateLossChart(lossData);
  }
}, 1000);

// --- Checkpoint loading ---
async function refreshCheckpoints() {
  const r = await fetch('/checkpoints');
  const names = await r.json();
  const sel = document.getElementById('checkpoint-select');
  sel.innerHTML = '<option value="">-- select --</option>';
  names.forEach(n => { const o = document.createElement('option'); o.value = n; o.textContent = n; sel.appendChild(o); });
}

document.getElementById('btn-refresh-ckpts').onclick = refreshCheckpoints;
document.getElementById('btn-load').onclick = async () => {
  const name = document.getElementById('checkpoint-select').value;
  if (!name) return;
  const form = new FormData();
  form.append('checkpoint', name);
  await fetch('/model/load', { method: 'POST', body: form });
};

// --- Init ---
connectWS();
refreshCheckpoints();
