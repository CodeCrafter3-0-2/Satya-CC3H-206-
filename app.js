// ════════════════════════════════════════════════════════
//  SentryOS — Main Application Script
// ════════════════════════════════════════════════════════
// Use dynamic host so localhost/127.0.0.1 always matches the server
const API    = `${location.protocol}//${location.host}`;
const WS_URL = `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`;

// ── State ─────────────────────────────────────────────
let ws = null;
let cameraStream = null;
let frameInterval = null;
let currentIncidentId = null;
let currentFIRText = '';
let fps = 0, fpsCounter = 0, lastFpsTime = Date.now();

// ── DOM Refs ──────────────────────────────────────────
const webcamView       = document.getElementById('webcamView');
const captureCanvas    = document.getElementById('captureCanvas');
const liveFeedView     = document.getElementById('liveFeedView');
const liveFeedLarge    = document.getElementById('liveFeedLarge');
const webcamViewLarge  = document.getElementById('webcamViewLarge');
const synthHud         = document.getElementById('synthHud');
const firCode          = document.getElementById('firCode');
const detectionPills   = document.getElementById('detectionPills');
const assessmentDesc   = document.getElementById('assessmentDesc');
const alertListDash    = document.getElementById('alertListDash');
const liveDetectionLog = document.getElementById('liveDetectionLog');
const detCountNum      = document.getElementById('detCountNum');
const liveTagMain      = document.getElementById('liveTagMain');
const fpsDisplay       = document.getElementById('fpsDisplay');
const latencyDisplay   = document.getElementById('latencyDisplay');
const sysIndicator     = document.getElementById('sysIndicator');
const sysStatusTitle   = document.getElementById('sysStatusTitle');
const sysStatusSub     = document.getElementById('sysStatusSub');
const alertsCount      = document.getElementById('alertsCount');

// ── Clock ─────────────────────────────────────────────
function updateClock() {
  document.getElementById('liveClock').textContent =
    new Date().toLocaleTimeString('en-IN', { hour12: false });
}
setInterval(updateClock, 1000);
updateClock();

// ── Navigation ────────────────────────────────────────
function navigate(pageName) {
  document.querySelectorAll('.nav-item').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.page').forEach(el => el.classList.remove('active'));

  const navEl = document.querySelector(`.nav-item[data-page="${pageName}"]`);
  const pageEl = document.getElementById(`page-${pageName}`);
  if (navEl) navEl.classList.add('active');
  if (pageEl) pageEl.classList.add('active');

  // page-specific data loads
  if (pageName === 'dashboard') loadStats();
  if (pageName === 'alerts')    loadAlerts();
  if (pageName === 'vault')     loadVault();
  if (pageName === 'fir')       loadFIRList();
}

document.querySelectorAll('.nav-item[data-page]').forEach(el => {
  el.addEventListener('click', e => {
    e.preventDefault();
    navigate(el.dataset.page);
  });
});

// ── Stats ─────────────────────────────────────────────
async function loadStats() {
  try {
    const r = await fetch(`${API}/api/stats`);
    const d = await r.json();
    document.getElementById('m-total').textContent   = d.total_incidents;
    document.getElementById('m-high').textContent    = d.high_severity;
    document.getElementById('m-alerts').textContent  = d.total_alerts;
    document.getElementById('m-resolved').textContent= d.resolved;
    alertsCount.textContent = d.total_alerts;
  } catch { /* backend not yet reachable */ }
}
setInterval(loadStats, 10000);

// ── Camera / WebSocket ────────────────────────────────
async function startCamera() {
  if (cameraStream) return;
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, frameRate: { ideal: 30 } }
    });

    // Feed raw webcam to BOTH video elements so the user sees zero-lag video
    webcamView.srcObject       = cameraStream;
    webcamViewLarge.srcObject  = cameraStream;
    await webcamView.play();
    await webcamViewLarge.play();

    // Show the live video element; hide the placeholder img
    liveFeedView.style.display    = 'none';
    liveFeedLarge.style.display   = 'none';
    webcamView.style.display      = 'block';
    webcamViewLarge.style.display = 'block';

    // Inject AI overlay canvas above the video
    let overlayCanvas = document.getElementById('aiOverlay');
    if (!overlayCanvas) {
      overlayCanvas = document.createElement('canvas');
      overlayCanvas.id = 'aiOverlay';
      overlayCanvas.style.cssText = 'position:absolute;top:0;left:0;width:100%;height:100%;pointer-events:none;z-index:3;';
      const vc = document.getElementById('videoContainer');
      if (vc) vc.appendChild(overlayCanvas);
    }

    synthHud.style.display = 'none';
    // Show CONNECTING until WS confirms open
    liveTagMain.textContent = 'CONNECTING';
    liveTagMain.style.background = '#555';
    document.getElementById('feedNodeLabel').textContent = 'EDGE NODE: LAPTOP-CAM';
    setSystemStatus('', 'Camera Active', 'Connecting to AI backend…');
    assessmentDesc.textContent = 'Connected to camera. Establishing AI pipeline…';

    connectWebSocket();
  } catch (err) {
    alert('Camera access denied or unavailable: ' + err.message);
  }
}

function stopCamera() {
  if (frameInterval) clearInterval(frameInterval);
  if (ws) ws.close();
  if (cameraStream) { cameraStream.getTracks().forEach(t => t.stop()); cameraStream = null; }
  ws = null;
  liveTagMain.textContent = 'OFFLINE';
  liveTagMain.style.background = '#555';
  setSystemStatus('', 'Camera Stopped', 'Stream offline');
}

function connectWebSocket() {
  ws = new WebSocket(WS_URL);

  ws.onopen = () => {
    // NOW set LIVE — confirmed WS connection
    liveTagMain.textContent = 'LIVE';
    liveTagMain.style.background = 'var(--red)';
    setSystemStatus('online', 'AI Backend Connected', 'YOLOv8n Road Safety active');
    assessmentDesc.textContent = 'AI pipeline active. Analysing feed…';
    detectionPills.innerHTML = '<span class="pill neutral">Scanning…</span>';
    // Kick off the request-response chain
    sendFrame();
    // Safety net: re-kick every 600ms if chain stalls
    if (frameInterval) clearInterval(frameInterval);
    frameInterval = setInterval(() => {
      if (ws && ws.readyState === WebSocket.OPEN && cameraStream) sendFrame();
    }, 600);
  };

  ws.onmessage = (event) => {
    let payload;
    try { payload = JSON.parse(event.data); } catch { return; }

    // fps counter
    fpsCounter++;
    const now = Date.now();
    if (now - lastFpsTime >= 1000) {
      fps = fpsCounter; fpsCounter = 0; lastFpsTime = now;
      fpsDisplay.textContent = fps;
    }

    // Draw AI detections on canvas overlay
    drawDetections(payload.detections || [], payload.threats || []);

    const threats = payload.threats || [];
    const dets    = payload.detections || [];
    const audio   = payload.audio || null;
    detCountNum.textContent = dets.length;

    if (threats.length > 0) {
      const highThreats = threats.filter(t => t.severity === 'high');
      const medThreats  = threats.filter(t => t.severity === 'medium');
      detectionPills.innerHTML =
        threats.map(t => {
          const cls = t.severity === 'high' ? 'danger' : t.severity === 'medium' ? 'warning' : 'good';
          return `<span class="pill ${cls}">⚠ ${t.threat.replace(/_/g,' ')}</span>`;
        }).join('') +
        (dets.length ? `<span class="pill neutral">${dets.length} objects</span>` : '') +
        (audio && audio.label !== 'AMBIENT' ? `<span class="pill neutral">🎙 ${audio.label} ${Math.round(audio.confidence*100)}%</span>` : '');
      const sevLabel = highThreats.length > 0 ? '🔴 HIGH ALERT' : '🟡 MEDIUM ALERT';
      assessmentDesc.textContent =
        `${sevLabel} — ${highThreats.length} HIGH + ${medThreats.length} MEDIUM threats. ` +
        threats.map(t => t.description).join(' | ');
    } else if (dets.length > 0) {
      const labels = [...new Set(dets.map(d => d.label))];
      detectionPills.innerHTML = labels.map(l =>
        `<span class="pill good">${l.toUpperCase()}</span>`).join('') +
        `<span class="pill neutral">${dets.length} object(s)</span>` +
        (audio && audio.label !== 'AMBIENT' ? `<span class="pill neutral">🎙 ${audio.label}</span>` : '');
      assessmentDesc.textContent = 'Scene clear — objects detected, no road-safety threats flagged.';
    } else {
      // Show audio AI result even when no visual detections
      const audioLabel = audio && audio.label !== 'AMBIENT'
        ? `🎙 Audio: ${audio.label} (${Math.round(audio.confidence*100)}%) | ` : '';
      detectionPills.innerHTML =
        `<span class="pill good">👁 Scene Clear</span>` +
        (audio && audio.label !== 'AMBIENT'
          ? `<span class="pill ${audio.severity === 'high' ? 'danger' : 'warning'}">🎙 ${audio.label}</span>` : '');
      assessmentDesc.textContent = audioLabel + 'No visual anomalies detected. Monitoring active.';
    }

    if (payload.alerts && payload.alerts.length > 0) {
      payload.alerts.forEach(a => {
        currentIncidentId = a.incident_id;
        if (a.fir_data) { currentFIRText = a.fir_data; firCode.textContent = a.fir_data; }
        pushAlert(alertListDash, a);
        if (a.threats && a.threats.length > 0) {
          a.threats.forEach(t => {
            pushAlert(liveDetectionLog, {
              time: a.time, node: 'ROAD_CAM',
              msg: `⚠ ${t.threat.replace(/_/g,' ')}: ${t.description.slice(0,60)}…`,
              type: t.severity
            });
          });
        } else { pushAlert(liveDetectionLog, a); }
        alertsCount.textContent = parseInt(alertsCount.textContent || 0) + 1;
        loadStats();
      });
    }

    // Continue request-response chain
    sendFrame();
  };

  ws.onerror = () => setSystemStatus('alert', 'Backend Unreachable', 'Retrying…');
  ws.onclose = () => {
    if (frameInterval) { clearInterval(frameInterval); frameInterval = null; }
    if (cameraStream) setTimeout(connectWebSocket, 2000);
  };
}

function sendFrame() {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  // If video not ready yet, retry shortly — prevents the chain from dying silently
  if (!cameraStream || webcamView.readyState < webcamView.HAVE_ENOUGH_DATA) {
    setTimeout(sendFrame, 120);
    return;
  }
  const t0 = Date.now();
  captureCanvas.width = 320; captureCanvas.height = 240;
  try {
    captureCanvas.getContext('2d').drawImage(webcamView, 0, 0, 320, 240);
    const dataUrl = captureCanvas.toDataURL('image/jpeg', 0.45);
    if (dataUrl.length > 100) ws.send(dataUrl);
  } catch(e) { setTimeout(sendFrame, 200); }
  latencyDisplay.textContent = (Date.now() - t0) + ' ms';
}

// Draw YOLOv8 detections as a canvas overlay on the raw video
function drawDetections(dets, threats) {
  const canvas = document.getElementById('aiOverlay');
  if (!canvas) return;
  const vc = document.getElementById('videoContainer');
  if (!vc) return;
  canvas.width  = vc.clientWidth;
  canvas.height = vc.clientHeight;
  const ctx  = canvas.getContext('2d');
  const scaleX = canvas.width  / 320;  // match capture resolution
  const scaleY = canvas.height / 240;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const threatBoxes = new Set();
  threats.forEach(t => t.boxes.forEach(b => threatBoxes.add(b.join(','))));

  dets.forEach(d => {
    const [x1, y1, x2, y2] = d.bbox;
    const isThreat = threatBoxes.has(d.bbox.join(','));
    const color = isThreat ? '#FF2A55' : '#00E5FF';
    const cx1 = x1*scaleX, cy1 = y1*scaleY, cw = (x2-x1)*scaleX, ch = (y2-y1)*scaleY;

    // Bounding box
    ctx.strokeStyle = color;
    ctx.lineWidth   = 2;
    ctx.strokeRect(cx1, cy1, cw, ch);

    // Corner accents
    const ln = 10;
    ctx.lineWidth = 3;
    [[cx1,cy1,1,1],[cx1+cw,cy1,-1,1],[cx1,cy1+ch,1,-1],[cx1+cw,cy1+ch,-1,-1]].forEach(([x,y,dx,dy]) => {
      ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x+dx*ln, y); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x, y+dy*ln); ctx.stroke();
    });

    // Label
    const tag = `${d.label.toUpperCase()} ${(d.confidence*100).toFixed(0)}%`;
    ctx.font         = 'bold 11px Inter, sans-serif';
    ctx.fillStyle    = color;
    ctx.fillRect(cx1, cy1 - 18, ctx.measureText(tag).width + 8, 18);
    ctx.fillStyle    = '#000';
    ctx.fillText(tag, cx1 + 4, cy1 - 5);
  });

  // Threat banners at top
  threats.forEach((t, i) => {
    const banner = `⚠ ${t.threat.replace(/_/g,' ')} [${t.severity.toUpperCase()}]`;
    ctx.fillStyle    = t.severity === 'high' ? 'rgba(255,42,85,0.85)' : 'rgba(255,176,32,0.85)';
    ctx.fillRect(0, i*26, canvas.width, 26);
    ctx.fillStyle    = '#fff';
    ctx.font         = '600 12px Inter, sans-serif';
    ctx.fillText(banner, 10, i*26 + 17);
  });
}

// ── Alerts ────────────────────────────────────────────
async function loadAlerts() {
  try {
    const r = await fetch(`${API}/api/alerts`);
    const data = await r.json();
    const tbody = document.getElementById('alertsTableBody');
    if (!tbody) return;
    tbody.innerHTML = data.length === 0
      ? '<tr><td colspan="5" style="text-align:center;color:var(--muted);padding:24px">No alerts recorded yet.</td></tr>'
      : data.map(a => `
        <tr>
          <td style="font-family:monospace;font-size:.8rem">${a.timestamp}</td>
          <td>${a.node}</td>
          <td>${a.message}</td>
          <td><span class="sev-badge ${a.severity}">${a.severity.toUpperCase()}</span></td>
          <td style="font-family:monospace;font-size:.77rem;color:var(--muted)">${a.incident_id || '—'}</td>
        </tr>`).join('');
    alertsCount.textContent = data.length;
  } catch { }
}

function pushAlert(listEl, a) {
  if (!listEl) return;
  const li = document.createElement('li');
  li.className = `alert-item ${a.type || a.severity || 'medium'}`;
  li.innerHTML = `
    <div class="alert-time">${a.time || a.timestamp?.split(' ')[1] || ''}</div>
    <div>
      <div class="alert-msg">${a.msg || a.message}</div>
      <div class="alert-node">NODE: ${a.node}</div>
    </div>`;
  listEl.insertBefore(li, listEl.firstChild);
  if (listEl.children.length > 6) listEl.removeChild(listEl.lastChild);
}

// ── Vault ─────────────────────────────────────────────
async function loadVault() {
  const grid = document.getElementById('vaultGrid');
  if (!grid) return;
  grid.innerHTML = '<p style="color:var(--muted);padding:20px">Loading vault…</p>';
  try {
    const sev = document.getElementById('vaultSeverityFilter')?.value || '';
    let url = `${API}/api/vault?limit=40`;
    if (sev) url += `&severity=${sev}`;
    const r = await fetch(url);
    const data = await r.json();
    if (data.length === 0) {
      grid.innerHTML = '<p style="color:var(--muted);padding:20px">No evidence records yet. Start the live feed to capture incidents.</p>';
      return;
    }
    grid.innerHTML = data.map(rec => `
      <div class="glass-panel vault-card" onclick="openIncident('${rec.id}')">
        <img src="${API}${rec.image_path}" alt="Evidence" onerror="this.style.display='none'">
        <div class="vault-badges">
          <span class="sev-badge ${rec.severity}">${rec.severity.toUpperCase()}</span>
          ${rec.resolved ? '<span class="pill good" style="font-size:.72rem">RESOLVED</span>' : ''}
        </div>
        <div class="vault-meta"><strong>${rec.id}</strong></div>
        <div class="vault-meta">${rec.timestamp}</div>
        <div class="vault-hash">SHA-256: ${rec.sha256?.slice(0,32)}…</div>
        <div class="vault-summary">${rec.summary || ''}</div>
      </div>`).join('');
  } catch (e) {
    grid.innerHTML = '<p style="color:var(--red)">Failed to load vault — is the backend running?</p>';
  }
}

// ── Incident Modal ────────────────────────────────────
let _modalIncidentId = null;
async function openIncident(id) {
  _modalIncidentId = id;
  try {
    const r = await fetch(`${API}/api/vault/${id}`);
    const rec = await r.json();
    document.getElementById('incidentModalTitle').textContent = `Incident: ${rec.id}`;
    document.getElementById('incidentModalImg').src = `${API}${rec.image_path}`;
    document.getElementById('incidentModalFIR').textContent = rec.fir_text || 'No FIR data.';
    document.getElementById('incidentModal').classList.add('open');
  } catch { alert('Could not load incident.'); }
}

function dispatchFromModal() { closeModal(); currentIncidentId = _modalIncidentId; dispatchEmergency(); }
async function resolveFromModal() {
  if (!_modalIncidentId) return;
  await fetch(`${API}/api/vault/${_modalIncidentId}/resolve`, { method: 'POST' });
  document.getElementById('incidentModal').classList.remove('open');
  loadVault();
}
async function deleteFromModal() {
  if (!_modalIncidentId || !confirm('Delete this incident record permanently?')) return;
  await fetch(`${API}/api/vault/${_modalIncidentId}`, { method: 'DELETE' });
  document.getElementById('incidentModal').classList.remove('open');
  loadVault(); loadStats();
}
function closeModal() {
  document.getElementById('dispatchModal').classList.remove('open');
  document.getElementById('incidentModal').classList.remove('open');
}

// ── Dispatch ─────────────────────────────────────────
function dispatchEmergency() {
  document.getElementById('modalIncidentId').textContent = currentIncidentId || 'MANUAL';
  document.getElementById('dispatchModal').classList.add('open');
}
async function confirmDispatch() {
  const units = [];
  if (document.getElementById('dispPolice').checked)  units.push('POLICE');
  if (document.getElementById('dispAmb').checked)     units.push('AMBULANCE');
  if (document.getElementById('dispWomen').checked)   units.push('WOMEN_HELPLINE');
  if (document.getElementById('dispFire').checked)    units.push('FIRE_BRIGADE');
  try {
    await fetch(`${API}/api/dispatch`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ incident_id: currentIncidentId, units })
    });
    closeModal();
    const btn = document.getElementById('btnDispatch');
    if (btn) {
      btn.textContent = '✓ DISPATCHED';
      btn.style.background = 'var(--green)';
      btn.style.color = '#000';
      setTimeout(() => {
        btn.textContent = 'Dispatch Police & EMS';
        btn.style.background = '';
        btn.style.color = '';
      }, 4000);
    }
    loadAlerts(); loadStats();
  } catch { alert('Dispatch failed — backend unreachable.'); }
}

// ── FIR ──────────────────────────────────────────────
async function loadFIRList() {
  try {
    const r = await fetch(`${API}/api/vault?limit=40`);
    const data = await r.json();
    const list = document.getElementById('firIncidentList');
    if (!list) return;
    list.innerHTML = data.length === 0
      ? '<li style="color:var(--muted);font-size:.85rem">No incidents yet.</li>'
      : data.map(rec => `
          <li class="incident-list-item" onclick="loadFIR('${rec.id}', this)">
            <strong>${rec.id}</strong><br>
            <span style="font-size:.76rem;color:var(--muted)">${rec.timestamp} · ${rec.severity}</span>
          </li>`).join('');
  } catch { }
}

async function loadFIR(id, el) {
  document.querySelectorAll('.incident-list-item').forEach(i => i.classList.remove('active'));
  if (el) el.classList.add('active');
  try {
    const r = await fetch(`${API}/api/fir/${id}`);
    const d = await r.json();
    const area = document.getElementById('firEditorArea');
    if (area) { area.value = d.fir; currentFIRText = d.fir; }
  } catch { }
}

function copyFIR() {
  const text = currentFIRText || document.getElementById('firEditorArea')?.value || firCode.textContent;
  navigator.clipboard.writeText(text).then(() => alert('FIR copied to clipboard!'));
}

function downloadFIR() {
  const text = document.getElementById('firEditorArea')?.value || currentFIRText;
  if (!text || text.startsWith('Select')) { alert('No FIR loaded.'); return; }
  const blob = new Blob([text], { type: 'text/plain' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `FIR_${currentIncidentId || 'draft'}.txt`;
  a.click();
}

// ── Misc ──────────────────────────────────────────────
function setSystemStatus(cls, title, sub) {
  sysIndicator.className = 'status-indicator' + (cls ? ' ' + cls : '');
  sysStatusTitle.textContent = title;
  sysStatusSub.textContent   = sub;
}

// ── Search ────────────────────────────────────────────
document.getElementById('globalSearch').addEventListener('keyup', function () {
  const q = this.value.toLowerCase();
  if (!q) return;
  // focus vault on any search
  navigate('vault');
  loadVault();
});

// ── Init ──────────────────────────────────────────────
loadStats();
// Auto-start camera (browser will show permission dialog)
startCamera();
