"""FastAPI application and live-monitor dashboard for SmartBin Vision."""

from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from PIL import Image, ImageDraw, ImageFont

from backend.database import (
    clear_predictions,
    delete_prediction,
    get_db_path,
    get_recent_logs,
    get_stats,
    init_db,
    insert_prediction,
)
from backend.inference import (
    CLASSES,
    ClassifierProtocol,
    InvalidImageError,
    ModelNotLoadedError,
    SmartBinClassifier,
    validate_and_load_image,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CAPTURE_DIR = PROJECT_ROOT / "esp32_test_set"
DEFAULT_CAPTURES_DIR = PROJECT_ROOT / "captures"
DEFAULT_ASSETS_DIR = PROJECT_ROOT / "assets"

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ESP32-S3 SmartBin Vision — Live Monitor</title>
  <style>
    :root {
      --bg: #0b1120;
      --panel: #151f32;
      --panel-alt: #0f172a;
      --border: #26354d;
      --text: #f8fafc;
      --muted: #94a3b8;
      --ok: #22c55e;
      --warn: #f59e0b;
      --accent: #38bdf8;
      --accent-2: #818cf8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 20px;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    .container { max-width: 1200px; margin: 0 auto; }
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
      margin-bottom: 18px;
    }
    h1 { margin: 0; font-size: 1.45rem; }
    .controls { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
    .badge {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 6px 12px;
      border-radius: 999px;
      background: var(--panel);
      border: 1px solid var(--border);
      font-size: 0.85rem;
    }
    .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--warn); }
    .dot.ok { background: var(--ok); }
    button {
      background: var(--accent);
      color: #082f49;
      border: none;
      border-radius: 8px;
      padding: 8px 13px;
      font-weight: 600;
      font-size: 0.85rem;
      cursor: pointer;
      transition: opacity 0.15s ease;
    }
    button:hover { opacity: 0.9; }
    button.secondary {
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
    }
    button.active {
      background: var(--ok);
      color: #052e16;
    }
    button.danger {
      background: #ef4444;
      color: #ffffff;
    }
    button.btn-sm {
      padding: 4px 10px;
      font-size: 0.78rem;
      border-radius: 6px;
    }
    .section-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 12px;
      flex-wrap: wrap;
    }
    .section-head h2 { margin: 0; }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
    }
    .section { margin-bottom: 18px; }
    h2 { font-size: 1.02rem; margin: 0 0 12px 0; color: var(--accent); }
    .vision-grid {
      display: grid;
      grid-template-columns: 1.15fr 1fr;
      gap: 18px;
      align-items: start;
    }
    @media (max-width: 860px) {
      .vision-grid { grid-template-columns: 1fr; }
    }
    .camera-frame {
      position: relative;
      background: #020617;
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      min-height: 270px;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .camera-frame img {
      width: 100%;
      max-height: 360px;
      object-fit: contain;
      display: block;
      transition: transform 0.2s ease;
    }
    .camera-frame img.flipped {
      transform: rotate(180deg);
    }
    .camera-placeholder {
      color: var(--muted);
      font-size: 0.9rem;
      padding: 32px;
      text-align: center;
    }
    .overlay-bar {
      position: absolute;
      left: 0;
      right: 0;
      bottom: 0;
      background: rgba(2, 6, 23, 0.82);
      backdrop-filter: blur(4px);
      border-top: 1px solid rgba(56, 189, 248, 0.35);
      padding: 10px 14px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 8px;
      font-size: 0.88rem;
    }
    .overlay-class {
      font-weight: 700;
      text-transform: uppercase;
      color: var(--accent);
      letter-spacing: 0.04em;
    }
    .toolbar {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 10px;
    }
    .snapshot-msg {
      margin-top: 8px;
      font-size: 0.82rem;
      color: var(--ok);
      min-height: 1.1em;
    }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 10px;
      margin-bottom: 14px;
    }
    .kpi {
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px;
    }
    .label {
      color: var(--muted);
      font-size: 0.74rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    .value {
      font-size: 1.35rem;
      font-weight: 700;
      margin-top: 4px;
    }
    .bar-list { display: flex; flex-direction: column; gap: 10px; }
    .bar-row { display: flex; flex-direction: column; gap: 4px; }
    .bar-head {
      display: flex;
      justify-content: space-between;
      font-size: 0.86rem;
      text-transform: capitalize;
    }
    .bar-track {
      height: 12px;
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 999px;
      overflow: hidden;
    }
    .bar-fill {
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, var(--accent), var(--accent-2));
      transition: width 0.25s ease;
    }
    .bar-fill.top {
      background: linear-gradient(90deg, #22c55e, #38bdf8);
    }
    table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
    th, td { text-align: left; padding: 9px 8px; border-bottom: 1px solid var(--border); vertical-align: middle; }
    th { color: var(--muted); font-weight: 600; }
    .pill {
      display: inline-block;
      padding: 2px 10px;
      border-radius: 999px;
      background: rgba(56, 189, 248, 0.15);
      color: var(--accent);
      font-weight: 600;
      text-transform: capitalize;
    }
    .thumb {
      width: 56px;
      height: 42px;
      object-fit: cover;
      border-radius: 6px;
      border: 1px solid var(--border);
      display: block;
    }
    .muted { color: var(--muted); font-size: 0.82rem; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>ESP32-S3 SmartBin Vision — Live Monitor</h1>
        <div class="muted" id="last-updated">Connecting...</div>
      </div>
      <div class="controls">
        <div class="badge">
          <span class="dot" id="model-dot"></span>
          <span id="model-status">Checking health...</span>
        </div>
        <button type="button" id="pause-btn" class="secondary" onclick="togglePolling()">Pause Live Refresh</button>
        <button type="button" onclick="refreshAll()">Refresh Now</button>
      </div>
    </header>

    <div class="card section">
      <h2>Live Camera Vision Panel</h2>
      <div class="vision-grid">
        <div>
          <div class="camera-frame">
            <img id="live-img" alt="Latest ESP32-S3-CAM capture" style="display:none;" />
            <div id="live-placeholder" class="camera-placeholder">Waiting for first ESP32-S3-CAM capture...</div>
            <div class="overlay-bar" id="overlay-bar">
              <span>Class: <span class="overlay-class" id="ov-class">-</span></span>
              <span>Confidence: <strong id="ov-conf">-</strong></span>
              <span>Latency: <strong id="ov-latency">-</strong></span>
              <span>Log: <strong id="ov-logid">-</strong></span>
            </div>
          </div>
          <div class="toolbar">
            <button type="button" id="flip-btn" class="secondary" onclick="toggleFlip()">Flip 180°</button>
            <button type="button" onclick="saveDocSnapshot()">Save Annotated Snapshot to assets/</button>
            <button type="button" class="secondary" onclick="downloadAnnotatedPng()">Download Annotated PNG</button>
          </div>
          <div class="snapshot-msg" id="snapshot-msg"></div>
        </div>

        <div>
          <div class="kpi-grid">
            <div class="kpi">
              <div class="label">Total Predictions</div>
              <div class="value" id="total-predictions">0</div>
            </div>
            <div class="kpi">
              <div class="label">Avg Inference Latency</div>
              <div class="value" id="avg-latency">0.0 ms</div>
            </div>
            <div class="kpi">
              <div class="label">Model Version</div>
              <div class="value" style="font-size:1.05rem;" id="model-version">-</div>
            </div>
            <div class="kpi">
              <div class="label">Active Device</div>
              <div class="value" style="font-size:1.05rem;" id="active-device">-</div>
            </div>
          </div>

          <div class="label" style="margin-bottom:8px;">4-Class Confidence Breakdown</div>
          <div class="bar-list" id="prob-bars"></div>
        </div>
      </div>
    </div>

    <div class="card section">
      <h2>Class Distribution (SQL GROUP BY)</h2>
      <table>
        <thead>
          <tr>
            <th>Class</th>
            <th>Count</th>
            <th>Avg Confidence</th>
            <th>Avg Inference (ms)</th>
          </tr>
        </thead>
        <tbody id="stats-body">
          <tr><td colspan="4" class="muted">No predictions recorded yet.</td></tr>
        </tbody>
      </table>
    </div>

    <div class="card section">
      <div class="section-head">
        <h2>Recent Predictions</h2>
        <button type="button" class="danger" onclick="clearAllLogs()">Clear All History</button>
      </div>
      <table>
        <thead>
          <tr>
            <th>Capture</th>
            <th>ID</th>
            <th>Device</th>
            <th>Class</th>
            <th>Confidence</th>
            <th>Latency</th>
            <th>Timestamp (UTC)</th>
            <th>Actions</th>
          </tr>
        </thead>
        <tbody id="logs-body">
          <tr><td colspan="8" class="muted">Waiting for predictions...</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <script>
    const CLASSES = ['cardboard', 'metal', 'paper', 'plastic'];
    let isPolling = true;
    let isFlipped = false;
    let latestState = null;
    let lastRenderedLogId = null;

    function togglePolling() {
      isPolling = !isPolling;
      const btn = document.getElementById('pause-btn');
      btn.textContent = isPolling ? 'Pause Live Refresh' : 'Resume Live Refresh';
      btn.classList.toggle('active', !isPolling);
      if (isPolling) refreshAll();
    }

    function toggleFlip() {
      isFlipped = !isFlipped;
      document.getElementById('live-img').classList.toggle('flipped', isFlipped);
      document.getElementById('flip-btn').classList.toggle('active', isFlipped);
    }

    function renderProbabilityBars(probabilities, predictedClass) {
      const container = document.getElementById('prob-bars');
      const probs = probabilities || {};
      container.innerHTML = CLASSES.map(cls => {
        const val = Number(probs[cls] || 0);
        const pct = Math.max(0, Math.min(100, val * 100));
        const isTop = cls === predictedClass;
        return `
          <div class="bar-row">
            <div class="bar-head">
              <span>${cls}</span>
              <strong>${pct.toFixed(1)}%</strong>
            </div>
            <div class="bar-track">
              <div class="bar-fill ${isTop ? 'top' : ''}" style="width:${pct.toFixed(1)}%"></div>
            </div>
          </div>
        `;
      }).join('');
    }

    async function saveDocSnapshot() {
      const msgEl = document.getElementById('snapshot-msg');
      msgEl.style.color = '#94a3b8';
      msgEl.textContent = 'Saving annotated snapshot...';
      try {
        const res = await fetch('/save-doc-snapshot', { method: 'POST' });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || 'Failed to save snapshot');
        }
        msgEl.style.color = '#22c55e';
        msgEl.textContent = 'Saved to assets/' + data.filename;
      } catch (err) {
        msgEl.style.color = '#f59e0b';
        msgEl.textContent = 'Snapshot error: ' + err.message;
      }
    }

    function downloadAnnotatedPng() {
      const img = document.getElementById('live-img');
      if (!latestState || !latestState.available || !img.complete || img.naturalWidth === 0) {
        document.getElementById('snapshot-msg').textContent = 'No live image available to download yet.';
        return;
      }
      const scale = img.naturalWidth < 640 ? 2 : 1;
      const w = img.naturalWidth * scale;
      const h = img.naturalHeight * scale;
      const bannerH = 56;
      const canvas = document.createElement('canvas');
      canvas.width = w;
      canvas.height = h + bannerH;
      const ctx = canvas.getContext('2d');

      ctx.save();
      if (isFlipped) {
        ctx.translate(w, h);
        ctx.rotate(Math.PI);
      }
      ctx.drawImage(img, 0, 0, w, h);
      ctx.restore();

      ctx.fillStyle = '#0f172a';
      ctx.fillRect(0, h, w, bannerH);
      ctx.fillStyle = '#38bdf8';
      ctx.fillRect(0, h, w, 3);
      ctx.fillStyle = '#f8fafc';
      ctx.font = 'bold 17px system-ui, -apple-system, sans-serif';
      const confPct = (Number(latestState.confidence || 0) * 100).toFixed(1);
      const lat = Number(latestState.inference_ms || 0).toFixed(1);
      const label = `SmartBin Vision | ${String(latestState.predicted_class).toUpperCase()} (${confPct}%) | ${lat} ms | ${latestState.device_id}`;
      ctx.fillText(label, 14, h + 35, w - 28);

      const link = document.createElement('a');
      link.download = `smartbin_${latestState.predicted_class}_log${latestState.id}.png`;
      link.href = canvas.toDataURL('image/png');
      link.click();
    }

    async function deleteLog(logId) {
      const msgEl = document.getElementById('snapshot-msg');
      try {
        const res = await fetch('/logs/' + encodeURIComponent(logId), { method: 'DELETE' });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || 'Failed to delete log');
        }
        lastRenderedLogId = null;
        await refreshAll();
      } catch (err) {
        msgEl.style.color = '#f59e0b';
        msgEl.textContent = 'Delete error: ' + err.message;
      }
    }

    async function clearAllLogs() {
      if (!window.confirm('Clear all prediction logs and captured preview images?')) {
        return;
      }
      const msgEl = document.getElementById('snapshot-msg');
      try {
        const res = await fetch('/logs', { method: 'DELETE' });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || 'Failed to clear history');
        }
        lastRenderedLogId = null;
        msgEl.style.color = '#22c55e';
        msgEl.textContent = `Cleared ${data.deleted_count} prediction(s).`;
        await refreshAll();
      } catch (err) {
        msgEl.style.color = '#f59e0b';
        msgEl.textContent = 'Clear error: ' + err.message;
      }
    }

    async function refreshAll() {
      try {
        const [healthRes, statsRes, logsRes, latestRes] = await Promise.all([
          fetch('/health'),
          fetch('/stats'),
          fetch('/logs?limit=20'),
          fetch('/latest')
        ]);
        const health = await healthRes.json();
        const stats = await statsRes.json();
        const logs = await logsRes.json();
        const latest = await latestRes.json();
        latestState = latest;

        const dot = document.getElementById('model-dot');
        const statusText = document.getElementById('model-status');
        dot.classList.toggle('ok', Boolean(health.model_loaded));
        statusText.textContent = health.model_loaded ? 'ONNX Model Ready' : 'Model Not Loaded';
        document.getElementById('model-version').textContent = health.model_version || '-';

        document.getElementById('total-predictions').textContent = stats.total_predictions ?? 0;
        document.getElementById('avg-latency').textContent =
          ((stats.avg_inference_ms ?? 0).toFixed(2)) + ' ms';

        const liveImg = document.getElementById('live-img');
        const placeholder = document.getElementById('live-placeholder');
        if (latest && latest.available) {
          document.getElementById('ov-class').textContent = latest.predicted_class;
          document.getElementById('ov-conf').textContent = (latest.confidence * 100).toFixed(1) + '%';
          document.getElementById('ov-latency').textContent = latest.inference_ms.toFixed(1) + ' ms';
          document.getElementById('ov-logid').textContent = '#' + latest.id;
          document.getElementById('active-device').textContent = latest.device_id || '-';
          renderProbabilityBars(latest.probabilities, latest.predicted_class);

          if (latest.image_url) {
            if (lastRenderedLogId !== latest.id || liveImg.style.display === 'none') {
              liveImg.src = '/latest-image?t=' + Date.now();
              lastRenderedLogId = latest.id;
            }
            liveImg.style.display = 'block';
            placeholder.style.display = 'none';
          } else {
            liveImg.removeAttribute('src');
            liveImg.style.display = 'none';
            placeholder.style.display = 'block';
            lastRenderedLogId = null;
          }
        } else {
          document.getElementById('ov-class').textContent = '-';
          document.getElementById('ov-conf').textContent = '-';
          document.getElementById('ov-latency').textContent = '-';
          document.getElementById('ov-logid').textContent = '-';
          document.getElementById('active-device').textContent = '-';
          liveImg.removeAttribute('src');
          liveImg.style.display = 'none';
          placeholder.style.display = 'block';
          lastRenderedLogId = null;
          renderProbabilityBars({}, null);
        }

        const statsBody = document.getElementById('stats-body');
        if (!stats.by_class || stats.by_class.length === 0) {
          statsBody.innerHTML = '<tr><td colspan="4" class="muted">No predictions recorded yet.</td></tr>';
        } else {
          statsBody.innerHTML = stats.by_class.map(row => `
            <tr>
              <td><span class="pill">${row.predicted_class}</span></td>
              <td>${row.count}</td>
              <td>${(row.avg_confidence * 100).toFixed(1)}%</td>
              <td>${row.avg_inference_ms.toFixed(2)} ms</td>
            </tr>
          `).join('');
        }

        const logsBody = document.getElementById('logs-body');
        if (!logs || logs.length === 0) {
          logsBody.innerHTML = '<tr><td colspan="8" class="muted">Waiting for predictions...</td></tr>';
        } else {
          logsBody.innerHTML = logs.map(row => `
            <tr>
              <td>${row.image_url
                ? `<a href="${row.image_url}" target="_blank" title="Open full JPEG"><img class="thumb" src="${row.image_url}" alt="log ${row.id}" /></a>`
                : '<span class="muted">-</span>'
              }</td>
              <td>#${row.id}</td>
              <td>${row.device_id}</td>
              <td><span class="pill">${row.predicted_class}</span></td>
              <td>${(row.confidence * 100).toFixed(1)}%</td>
              <td>${row.inference_ms.toFixed(2)} ms</td>
              <td class="muted">${row.created_at}</td>
              <td><button type="button" class="danger btn-sm" onclick="deleteLog(${row.id})">Delete</button></td>
            </tr>
          `).join('');
        }

        document.getElementById('last-updated').textContent =
          'Last updated: ' + new Date().toLocaleTimeString() + (isPolling ? ' (Live 1s)' : ' (Paused)');
      } catch (err) {
        document.getElementById('last-updated').textContent = 'Poll error: ' + err;
      }
    }

    renderProbabilityBars({}, null);
    refreshAll();
    setInterval(() => {
      if (isPolling) refreshAll();
    }, 1000);
  </script>
</body>
</html>
"""


def get_classifier(request: Request) -> ClassifierProtocol:
    """Dependency returning the active classifier from app state."""
    return request.app.state.classifier


def _resolve_db_path(request: Request) -> Path:
    explicit = getattr(request.app.state, "db_path", None)
    resolved = get_db_path(explicit)
    init_db(resolved)
    return resolved


def _resolve_dir(request: Request, attr_name: str, env_var: str, default_path: Path) -> Path:
    explicit = getattr(request.app.state, attr_name, None)
    if explicit is not None:
        return Path(explicit)
    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        return Path(env_val)
    return default_path


def _resolve_capture_dir(request: Request) -> Path:
    return _resolve_dir(request, "capture_dir", "SMARTBIN_CAPTURE_DIR", DEFAULT_CAPTURE_DIR)


def _resolve_captures_dir(request: Request) -> Path:
    return _resolve_dir(request, "captures_dir", "SMARTBIN_CAPTURES_DIR", DEFAULT_CAPTURES_DIR)


def _resolve_assets_dir(request: Request) -> Path:
    return _resolve_dir(request, "assets_dir", "SMARTBIN_ASSETS_DIR", DEFAULT_ASSETS_DIR)


def _load_banner_font(size: int) -> ImageFont.ImageFont:
    for candidate in ("segoeui.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _render_annotated_snapshot(
    image_bytes: bytes,
    predicted_class: str,
    confidence: float,
    inference_ms: float,
    device_id: str,
) -> bytes:
    """Compose a crisp dark-banner annotated PNG from raw camera JPEG bytes."""
    with Image.open(io.BytesIO(image_bytes)) as src:
        img = src.convert("RGB")
    if img.width < 640:
        scale = 2
        img = img.resize((img.width * scale, img.height * scale), Image.Resampling.BILINEAR)

    banner_height = 56
    canvas = Image.new("RGB", (img.width, img.height + banner_height), color=(15, 23, 42))
    canvas.paste(img, (0, 0))

    draw = ImageDraw.Draw(canvas)
    draw.rectangle([(0, img.height), (img.width, img.height + 3)], fill=(56, 189, 248))

    banner_text = (
        f"SmartBin Vision | {predicted_class.upper()} ({confidence * 100:.1f}%) "
        f"| {inference_ms:.1f} ms | {device_id}"
    )
    font = _load_banner_font(18)
    bbox = draw.textbbox((0, 0), banner_text, font=font)
    text_w = bbox[2] - bbox[0]
    if text_w > img.width - 24:
        font = _load_banner_font(14)
        bbox = draw.textbbox((0, 0), banner_text, font=font)
    text_h = bbox[3] - bbox[1]
    text_y = img.height + (banner_height - text_h) // 2 - 2
    draw.text((14, text_y), banner_text, fill=(248, 250, 252), font=font)

    out_buf = io.BytesIO()
    canvas.save(out_buf, format="PNG")
    return out_buf.getvalue()


def _write_latest_atomic(captures_dir: Path, image_bytes: bytes) -> None:
    """Atomically write latest.jpg inside captures_dir."""
    captures_dir.mkdir(parents=True, exist_ok=True)
    latest_path = captures_dir / "latest.jpg"
    tmp_path = captures_dir / f".latest_{uuid4().hex}.tmp"
    tmp_path.write_bytes(image_bytes)
    os.replace(tmp_path, latest_path)


def _persist_capture_jpeg(captures_dir: Path, log_id: int, image_bytes: bytes) -> None:
    """Save log_{log_id}.jpg and atomically refresh latest.jpg."""
    captures_dir.mkdir(parents=True, exist_ok=True)
    log_path = captures_dir / f"log_{log_id}.jpg"
    log_path.write_bytes(image_bytes)
    _write_latest_atomic(captures_dir, image_bytes)


def _image_url_if_exists(captures_dir: Path, log_id: int) -> Optional[str]:
    if (captures_dir / f"log_{log_id}.jpg").is_file():
        return f"/images/{log_id}"
    return None


def create_app(
    classifier: Optional[ClassifierProtocol] = None,
    db_path: Optional[Union[str, Path]] = None,
    capture_dir: Optional[Union[str, Path]] = None,
    captures_dir: Optional[Union[str, Path]] = None,
    assets_dir: Optional[Union[str, Path]] = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        init_db(getattr(application.state, "db_path", None))
        if getattr(application.state, "classifier", None) is None:
            application.state.classifier = SmartBinClassifier()
        yield

    application = FastAPI(
        title="ESP32-S3 SmartBin Vision API",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.classifier = classifier if classifier is not None else SmartBinClassifier()
    application.state.db_path = Path(db_path) if db_path is not None else None
    application.state.capture_dir = Path(capture_dir) if capture_dir is not None else None
    application.state.captures_dir = Path(captures_dir) if captures_dir is not None else None
    application.state.assets_dir = Path(assets_dir) if assets_dir is not None else None

    @application.get("/", response_class=HTMLResponse)
    async def dashboard() -> HTMLResponse:
        """Serve the standalone live-monitor dashboard."""
        return HTMLResponse(content=DASHBOARD_HTML)

    @application.get("/health")
    async def health(
        clf: ClassifierProtocol = Depends(get_classifier),
    ) -> dict[str, Any]:
        """Report service health and ONNX model load status."""
        return {
            "status": "ok",
            "model_loaded": bool(clf.model_loaded),
            "model_version": str(clf.model_version),
            "classes": list(clf.classes),
        }

    @application.post("/predict")
    async def predict(
        request: Request,
        file: UploadFile = File(...),
        device_id_form: Optional[str] = Form(default=None, alias="device_id"),
        clf: ClassifierProtocol = Depends(get_classifier),
    ) -> dict[str, Any]:
        """Classify an uploaded waste image, persist JPEG + log, and return prediction."""
        resolved_device_id = (
            (device_id_form or "").strip()
            or request.query_params.get("device_id", "").strip()
            or "esp32s3-cam-01"
        )
        image_bytes = await file.read()
        try:
            result = clf.predict(image_bytes)
        except InvalidImageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ModelNotLoadedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        timestamp = datetime.now(timezone.utc).isoformat()
        resolved_db = _resolve_db_path(request)
        log_id = insert_prediction(
            device_id=resolved_device_id,
            predicted_class=result.predicted_class,
            confidence=result.confidence,
            inference_ms=result.inference_ms,
            probabilities=result.probabilities,
            created_at=timestamp,
            db_path=resolved_db,
        )
        captures_root = _resolve_captures_dir(request)
        _persist_capture_jpeg(captures_root, log_id, image_bytes)

        return {
            "log_id": log_id,
            "device_id": resolved_device_id,
            "predicted_class": result.predicted_class,
            "confidence": result.confidence,
            "probabilities": result.probabilities,
            "inference_ms": result.inference_ms,
            "timestamp": timestamp,
            "image_url": f"/images/{log_id}",
        }

    @application.post("/capture")
    async def capture(
        request: Request,
        label: str = Query(...),
        file: UploadFile = File(...),
    ) -> dict[str, Any]:
        """Save a labeled ESP32-S3-CAM image to esp32_test_set/<label>/."""
        normalized_label = label.strip().lower()
        if normalized_label not in CLASSES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid label '{label}'. Must be one of {CLASSES}.",
            )

        image_bytes = await file.read()
        try:
            validate_and_load_image(image_bytes)
        except InvalidImageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        capture_root = _resolve_capture_dir(request)
        label_dir = capture_root / normalized_label
        label_dir.mkdir(parents=True, exist_ok=True)

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        dest_path = label_dir / f"{normalized_label}_{stamp}_{uuid4().hex[:8]}.jpg"
        dest_path.write_bytes(image_bytes)

        count_for_label = sum(
            1
            for item in label_dir.iterdir()
            if item.is_file() and item.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        return {
            "saved_path": str(dest_path),
            "label": normalized_label,
            "count_for_label": count_for_label,
        }

    @application.get("/logs")
    async def logs(
        request: Request,
        limit: int = Query(default=20, ge=1, le=500),
    ) -> list[dict[str, Any]]:
        """Return recent prediction rows ordered newest first, enriched with image_url."""
        resolved_db = _resolve_db_path(request)
        captures_root = _resolve_captures_dir(request)
        rows = get_recent_logs(limit=limit, db_path=resolved_db)
        for row in rows:
            row["image_url"] = _image_url_if_exists(captures_root, row["id"])
        return rows

    @application.delete("/logs/{log_id}")
    async def delete_log_entry(request: Request, log_id: int) -> dict[str, Any]:
        """Delete a single prediction row and sync its capture JPEG and latest.jpg."""
        resolved_db = _resolve_db_path(request)
        if not delete_prediction(log_id, db_path=resolved_db):
            raise HTTPException(status_code=404, detail=f"Prediction log {log_id} not found.")

        captures_root = _resolve_captures_dir(request)
        (captures_root / f"log_{log_id}.jpg").unlink(missing_ok=True)

        latest_path = captures_root / "latest.jpg"
        remaining = get_recent_logs(limit=1, db_path=resolved_db)
        if remaining:
            newest_img = captures_root / f"log_{remaining[0]['id']}.jpg"
            if newest_img.is_file():
                _write_latest_atomic(captures_root, newest_img.read_bytes())
            else:
                latest_path.unlink(missing_ok=True)
        else:
            latest_path.unlink(missing_ok=True)

        return {"deleted_id": log_id, "status": "deleted"}

    @application.delete("/logs")
    async def clear_all_logs(request: Request) -> dict[str, Any]:
        """Clear all prediction rows and remove captured JPEGs inside captures_dir."""
        resolved_db = _resolve_db_path(request)
        deleted_count = clear_predictions(db_path=resolved_db)

        captures_root = _resolve_captures_dir(request)
        if captures_root.is_dir():
            (captures_root / "latest.jpg").unlink(missing_ok=True)
            for jpg_file in captures_root.glob("log_*.jpg"):
                if jpg_file.is_file():
                    jpg_file.unlink(missing_ok=True)

        return {"deleted_count": deleted_count, "status": "cleared"}

    @application.get("/latest")
    async def latest(request: Request) -> dict[str, Any]:
        """Return the newest prediction row with image_url, or {available: false}."""
        resolved_db = _resolve_db_path(request)
        rows = get_recent_logs(limit=1, db_path=resolved_db)
        if not rows:
            return {"available": False}
        row = rows[0]
        captures_root = _resolve_captures_dir(request)
        return {
            **row,
            "available": True,
            "image_url": _image_url_if_exists(captures_root, row["id"]),
        }

    @application.get("/latest-image")
    async def latest_image(request: Request) -> Response:
        """Serve the most recently captured JPEG with no-store caching."""
        latest_path = _resolve_captures_dir(request) / "latest.jpg"
        if not latest_path.is_file():
            raise HTTPException(status_code=404, detail="No live image captured yet.")
        return Response(
            content=latest_path.read_bytes(),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @application.get("/images/{log_id}")
    async def image_by_log_id(request: Request, log_id: int) -> Response:
        """Serve a persisted capture JPEG by prediction log_id."""
        img_path = _resolve_captures_dir(request) / f"log_{log_id}.jpg"
        if not img_path.is_file():
            raise HTTPException(status_code=404, detail=f"Image for log {log_id} not found.")
        return Response(
            content=img_path.read_bytes(),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @application.post("/save-doc-snapshot")
    async def save_doc_snapshot(request: Request) -> dict[str, Any]:
        """Render an annotated PNG from latest.jpg + latest prediction into assets/."""
        captures_root = _resolve_captures_dir(request)
        latest_path = captures_root / "latest.jpg"
        if not latest_path.is_file():
            raise HTTPException(status_code=404, detail="No captured image available yet.")

        resolved_db = _resolve_db_path(request)
        rows = get_recent_logs(limit=1, db_path=resolved_db)
        if not rows:
            raise HTTPException(status_code=404, detail="No prediction record available yet.")

        row = rows[0]
        predicted_class = str(row["predicted_class"])
        confidence = float(row["confidence"])
        inference_ms = float(row["inference_ms"])
        device_id = str(row["device_id"])

        png_bytes = _render_annotated_snapshot(
            image_bytes=latest_path.read_bytes(),
            predicted_class=predicted_class,
            confidence=confidence,
            inference_ms=inference_ms,
            device_id=device_id,
        )

        assets_root = _resolve_assets_dir(request)
        assets_root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        filename = f"live_demo_{predicted_class}_{stamp}.png"
        dest_path = assets_root / filename
        dest_path.write_bytes(png_bytes)

        return {
            "saved_path": str(dest_path),
            "filename": filename,
            "predicted_class": predicted_class,
            "confidence": confidence,
        }

    @application.get("/stats")
    async def stats(request: Request) -> dict[str, Any]:
        """Return SQL GROUP BY analytics across all logged predictions."""
        resolved_db = _resolve_db_path(request)
        return get_stats(db_path=resolved_db)

    return application


app = create_app()
