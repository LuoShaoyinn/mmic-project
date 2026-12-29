#!/usr/bin/env python3
"""Self-contained WebUI for simulating and executing ball throws on the Robodyno arm.

Features:
  - Interactive 2D ground target picker (with 0.36-0.92 m solvable ring) + X/Y/Z & ball mass inputs
  - Live MuJoCo simulation + embedded MP4 video preview + landing accuracy metrics
  - One-click Execute on the physical arm via SSH (mmic-robodyno) or local --fake dry-run

Usage:
  MUJOCO_GL=egl PYTHONPATH=src uv run python src/scripts/throw/throw_webui.py --port 8765
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import numpy as np

from scripts.throw.eval_throw import render_video, run_episode
from scripts.throw.throw_controller import TraditionalThrowController

VIDEO_DIR = Path(tempfile.gettempdir()) / "mmic_throw_webui"
VIDEO_DIR.mkdir(parents=True, exist_ok=True)
_SIM_LOCK = threading.Lock()
_EXEC_LOCK = threading.Lock()

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Robodyno Ball-Throw Control</title>
<style>
  :root {
    --bg: #0f172a; --panel: #1e293b; --border: #334155;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
    --green: #22c55e; --red: #ef4444; --amber: #f59e0b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, sans-serif;
    background: var(--bg); color: var(--text); padding: 20px;
  }
  h1 { margin: 0 0 16px; font-size: 1.4rem; display: flex; align-items: center; gap: 10px; }
  .badge { font-size: 0.75rem; background: #0ea5e933; color: var(--accent); padding: 3px 8px; border-radius: 99px; }
  .grid { display: grid; grid-template-columns: 380px 1fr; gap: 20px; max-width: 1200px; margin: 0 auto; }
  @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 12px; padding: 16px;
  }
  .card h2 { margin: 0 0 12px; font-size: 1rem; color: var(--accent); }
  .row { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; margin-bottom: 10px; }
  .row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 10px; }
  label { display: block; font-size: 0.78rem; color: var(--muted); margin-bottom: 4px; }
  input[type="number"], input[type="text"] {
    width: 100%; padding: 8px; border-radius: 6px; border: 1px solid var(--border);
    background: #0f172a; color: var(--text); font-size: 0.95rem;
  }
  canvas {
    width: 100%; aspect-ratio: 1 / 1; background: #0b1220;
    border: 1px solid var(--border); border-radius: 8px; cursor: crosshair; display: block;
    margin-bottom: 10px;
  }
  .btns { display: flex; gap: 10px; margin-top: 12px; }
  button {
    flex: 1; padding: 10px 14px; border: none; border-radius: 8px;
    font-weight: 600; font-size: 0.95rem; cursor: pointer; transition: opacity 0.15s;
  }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  .btn-sim { background: var(--accent); color: #0f172a; }
  .btn-exec { background: var(--green); color: #052e16; }
  .btn-exec.danger { background: var(--amber); color: #1c1917; }
  video {
    width: 100%; border-radius: 8px; background: #000;
    border: 1px solid var(--border); max-height: 460px;
  }
  .metrics {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-top: 12px;
  }
  .metric {
    background: #0f172a; border: 1px solid var(--border); border-radius: 8px;
    padding: 8px 10px; text-align: center;
  }
  .metric .k { font-size: 0.72rem; color: var(--muted); }
  .metric .v { font-size: 1.05rem; font-weight: 700; margin-top: 2px; }
  .log {
    margin-top: 12px; background: #0b1220; border: 1px solid var(--border);
    border-radius: 8px; padding: 10px; font-family: ui-monospace, monospace;
    font-size: 0.8rem; white-space: pre-wrap; max-height: 180px; overflow-y: auto;
    color: #cbd5e1;
  }
  .check { display: flex; align-items: center; gap: 6px; font-size: 0.82rem; color: var(--muted); margin-top: 8px; }
</style>
</head>
<body>
  <div style="max-width:1200px; margin:0 auto;">
    <h1>Robodyno Ball-Throw Control <span class="badge">MuJoCo Sim + Real Arm</span></h1>
  </div>
  <div class="grid">
    <div class="card">
      <h2>1. Target &amp; Ball Parameters</h2>
      <canvas id="map" width="340" height="340"></canvas>
      <div class="row">
        <div><label>Target X [m]</label><input id="tx" type="number" step="0.02" value="0.70" /></div>
        <div><label>Target Y [m]</label><input id="ty" type="number" step="0.02" value="0.00" /></div>
        <div><label>Target Z [m]</label><input id="tz" type="number" step="0.02" value="0.02" /></div>
      </div>
      <div class="row2">
        <div><label>Ball Mass [g]</label><input id="mass" type="number" step="0.1" value="2.7" /></div>
        <div><label>Speed Gain</label><input id="gain" type="number" step="0.05" value="1.00" /></div>
      </div>
      <div class="check">
        <input id="fake" type="checkbox" />
        <label for="fake" style="margin:0; cursor:pointer;">Dry-run (--fake, no hardware)</label>
      </div>
      <div class="btns">
        <button id="btnSim" class="btn-sim">Simulate</button>
        <button id="btnExec" class="btn-exec" disabled>Execute on Arm</button>
      </div>
    </div>

    <div class="card">
      <h2>2. MuJoCo Simulation Preview</h2>
      <video id="vid" controls autoplay loop muted playsinline></video>
      <div class="metrics">
        <div class="metric"><div class="k">Landed XY [m]</div><div id="mLand" class="v">—</div></div>
        <div class="metric"><div class="k">Error [cm]</div><div id="mErr" class="v">—</div></div>
        <div class="metric"><div class="k">v_plan / v_rel</div><div id="mVel" class="v">—</div></div>
        <div class="metric"><div class="k">Azimuth ψ</div><div id="mPsi" class="v">—</div></div>
      </div>
      <div id="log" class="log">Click "Simulate" to preview the throw in MuJoCo, then "Execute on Arm".</div>
    </div>
  </div>

<script>
const canvas = document.getElementById('map');
const ctx = canvas.getContext('2d');
const txEl = document.getElementById('tx');
const tyEl = document.getElementById('ty');
const tzEl = document.getElementById('tz');
const massEl = document.getElementById('mass');
const gainEl = document.getElementById('gain');
const fakeEl = document.getElementById('fake');
const btnSim = document.getElementById('btnSim');
const btnExec = document.getElementById('btnExec');
const vid = document.getElementById('vid');
const logEl = document.getElementById('log');

const MAX_R = 1.25;
let lastLanded = null;

function toCanvas(x, y) {
  const cx = canvas.width / 2, cy = canvas.height / 2;
  const s = (canvas.width / 2 - 14) / MAX_R;
  return [cx + x * s, cy - y * s];
}
function fromCanvas(px, py) {
  const cx = canvas.width / 2, cy = canvas.height / 2;
  const s = (canvas.width / 2 - 14) / MAX_R;
  return [(px - cx) / s, -(py - cy) / s];
}

function drawMap() {
  const w = canvas.width, h = canvas.height;
  const cx = w / 2, cy = h / 2;
  const s = (w / 2 - 14) / MAX_R;
  ctx.clearRect(0, 0, w, h);

  // Solvable ring (0.36 - 0.92 m)
  ctx.beginPath();
  ctx.arc(cx, cy, 0.92 * s, 0, Math.PI * 2);
  ctx.fillStyle = 'rgba(34, 197, 94, 0.16)';
  ctx.fill();
  ctx.beginPath();
  ctx.arc(cx, cy, 0.36 * s, 0, Math.PI * 2);
  ctx.fillStyle = '#0b1220';
  ctx.fill();

  // Grid rings
  ctx.strokeStyle = '#334155';
  ctx.lineWidth = 1;
  for (const r of [0.36, 0.60, 0.92]) {
    ctx.beginPath();
    ctx.arc(cx, cy, r * s, 0, Math.PI * 2);
    ctx.stroke();
  }
  // Axes (+X red, +Y green)
  ctx.lineWidth = 2;
  ctx.strokeStyle = '#ef4444';
  ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + 0.35 * s, cy); ctx.stroke();
  ctx.strokeStyle = '#22c55e';
  ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx, cy - 0.35 * s); ctx.stroke();

  // Base dot
  ctx.fillStyle = '#38bdf8';
  ctx.beginPath(); ctx.arc(cx, cy, 5, 0, Math.PI * 2); ctx.fill();

  // Landed dot
  if (lastLanded) {
    const [lx, ly] = toCanvas(lastLanded[0], lastLanded[1]);
    ctx.fillStyle = '#f59e0b';
    ctx.beginPath(); ctx.arc(lx, ly, 5, 0, Math.PI * 2); ctx.fill();
  }

  // Target crosshair
  const tx = parseFloat(txEl.value) || 0, ty = parseFloat(tyEl.value) || 0;
  const [px, py] = toCanvas(tx, ty);
  ctx.strokeStyle = '#ef4444'; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(px, py, 7, 0, Math.PI * 2); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(px - 10, py); ctx.lineTo(px + 10, py); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(px, py - 10); ctx.lineTo(px, py + 10); ctx.stroke();

  ctx.fillStyle = '#94a3b8'; ctx.font = '11px monospace';
  ctx.fillText('Green ring: 0.36–0.92 m solvable', 8, h - 8);
  ctx.fillStyle = '#ef4444'; ctx.fillText('+X', cx + 0.38 * s, cy + 4);
  ctx.fillStyle = '#22c55e'; ctx.fillText('+Y', cx - 8, cy - 0.39 * s);
}

canvas.addEventListener('click', (e) => {
  const rect = canvas.getBoundingClientRect();
  const px = (e.clientX - rect.left) * (canvas.width / rect.width);
  const py = (e.clientY - rect.top) * (canvas.height / rect.height);
  const [x, y] = fromCanvas(px, py);
  txEl.value = x.toFixed(2);
  tyEl.value = y.toFixed(2);
  lastLanded = null;
  btnExec.disabled = true;
  drawMap();
});
[txEl, tyEl, tzEl, massEl, gainEl].forEach(el => el.addEventListener('input', () => {
  lastLanded = null;
  btnExec.disabled = true;
  drawMap();
}));

function getPayload() {
  return {
    target: [parseFloat(txEl.value), parseFloat(tyEl.value), parseFloat(tzEl.value)],
    ball_mass_g: parseFloat(massEl.value),
    speed_gain: parseFloat(gainEl.value),
    fake: fakeEl.checked,
  };
}

btnSim.addEventListener('click', async () => {
  btnSim.disabled = true; btnExec.disabled = true;
  logEl.textContent = 'Running MuJoCo simulation and rendering video...';
  try {
    const res = await fetch('/api/simulate', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(getPayload()),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Simulation failed');
    vid.src = data.video_url + '?t=' + Date.now();
    document.getElementById('mLand').textContent = data.landed ? `${data.landed[0].toFixed(2)}, ${data.landed[1].toFixed(2)}` : 'N/A';
    document.getElementById('mErr').textContent = data.err_cm != null ? `${data.err_cm.toFixed(1)}` : 'N/A';
    document.getElementById('mVel').textContent = `${data.v0_plan.toFixed(2)} / ${data.v_rel.toFixed(2)}`;
    document.getElementById('mPsi').textContent = `${data.psi_deg.toFixed(1)}°`;
    lastLanded = data.landed;
    drawMap();
    logEl.textContent = `Simulation done in ${data.elapsed_s.toFixed(2)} s.\n` +
      `Target: [${data.target.map(v=>v.toFixed(2)).join(', ')}] m | Ball: ${data.ball_mass_g} g\n` +
      `Landed: ${data.landed ? '[' + data.landed.map(v=>v.toFixed(3)).join(', ') + '] m' : 'N/A'} | Error: ${data.err_cm != null ? data.err_cm.toFixed(1) + ' cm' : 'N/A'}`;
    btnExec.disabled = false;
  } catch (err) {
    logEl.textContent = 'ERROR: ' + err.message;
  } finally {
    btnSim.disabled = false;
  }
});

btnExec.addEventListener('click', async () => {
  const p = getPayload();
  const mode = p.fake ? 'DRY-RUN (--fake)' : 'REAL ARM (mmic-robodyno)';
  if (!confirm(`Execute throw on ${mode}?\nTarget: [${p.target.join(', ')}] m, Ball: ${p.ball_mass_g} g\n\nMake sure the area is clear and the ball is ready!`)) return;
  btnExec.disabled = true; btnSim.disabled = true;
  logEl.textContent = `Executing on ${mode}... (moving to startup -> throwing -> returning)`;
  try {
    const res = await fetch('/api/execute', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(p),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Execution failed');
    logEl.textContent = `Execution finished (rc=${data.returncode}):\n` + data.output;
  } catch (err) {
    logEl.textContent = 'ERROR: ' + err.message;
  } finally {
    btnExec.disabled = false; btnSim.disabled = false;
  }
});

drawMap();
</script>
</body>
</html>
"""


class ThrowWebHandler(BaseHTTPRequestHandler):
    ssh_host: str = "mmic-robodyno"
    remote_dir: str = "~/mmic-project"

    def log_message(self, fmt: str, *args) -> None:
        pass  # keep console clean

    def _send_json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path == "/" or path == "/index.html":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path.startswith("/video/"):
            fname = Path(path).name
            fpath = VIDEO_DIR / fname
            if fpath.is_file():
                data = fpath.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

        self.send_error(404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            req = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": f"Invalid JSON: {exc}"})
            return

        if self.path == "/api/simulate":
            self._handle_simulate(req)
        elif self.path == "/api/execute":
            self._handle_execute(req)
        else:
            self.send_error(404)

    def _handle_simulate(self, req: dict) -> None:
        try:
            target = np.asarray(req["target"], dtype=float)
            ball_mass_g = float(req.get("ball_mass_g", 2.7))
            ball_mass = ball_mass_g / 1000.0
            speed_gain = float(req.get("speed_gain", 1.0))

            t0 = time.perf_counter()
            with _SIM_LOCK:
                ctrl = TraditionalThrowController(speed_gain=speed_gain)
                plan = ctrl.plan(target, ball_mass)
                info, _ = run_episode(target, ball_mass=ball_mass)
                video_name = "sim_preview.mp4"
                render_video([target], VIDEO_DIR / video_name, ball_mass=ball_mass, fps=50)
            elapsed = time.perf_counter() - t0

            self._send_json(200, {
                "target": target.tolist(),
                "ball_mass_g": ball_mass_g,
                "landed": info["landed"].tolist() if info["landed"] is not None else None,
                "err_cm": float(info["err_cm"]) if np.isfinite(info["err_cm"]) else None,
                "v0_plan": float(info["v0_plan"]),
                "v_rel": float(info["v_rel"]),
                "psi_deg": float(np.rad2deg(plan.psi)),
                "video_url": f"/video/{video_name}",
                "elapsed_s": elapsed,
            })
        except Exception as exc:
            self._send_json(400, {"error": str(exc)})

    def _handle_execute(self, req: dict) -> None:
        try:
            target = [float(v) for v in req["target"]]
            ball_mass = float(req.get("ball_mass_g", 2.7)) / 1000.0
            speed_gain = float(req.get("speed_gain", 1.0))
            fake = bool(req.get("fake", False))

            with _EXEC_LOCK:
                if fake:
                    cmd = [
                        "uv", "run", "python", "src/scripts/throw/real_throw.py",
                        "--fake", "--no-prompt",
                        "--target", str(target[0]), str(target[1]), str(target[2]),
                        "--ball_mass", str(ball_mass),
                        "--speed-gain", str(speed_gain),
                    ]
                    env = os.environ.copy()
                    env["PYTHONPATH"] = "src"
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, env=env)
                else:
                    remote_cmd = (
                        f"cd {self.remote_dir} && "
                        f"PYTHONPATH=src python3 src/scripts/throw/real_throw.py --no-prompt "
                        f"--target {target[0]} {target[1]} {target[2]} "
                        f"--ball_mass {ball_mass} --speed-gain {speed_gain}"
                    )
                    proc = subprocess.run(
                        ["ssh", "-o", "BatchMode=yes", self.ssh_host, remote_cmd],
                        capture_output=True, text=True, timeout=90,
                    )

            output = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
            self._send_json(200 if proc.returncode == 0 else 500, {
                "returncode": proc.returncode,
                "output": output.strip(),
                "error": output.strip() if proc.returncode != 0 else None,
            })
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})


def main() -> None:
    parser = argparse.ArgumentParser(description="WebUI for Robodyno ball-throwing sim & real execution.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1; use 0.0.0.0 for LAN)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--ssh-host", default="mmic-robodyno", help="SSH host for real arm execution")
    args = parser.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")
    ThrowWebHandler.ssh_host = args.ssh_host
    server = ThreadingHTTPServer((args.host, args.port), ThrowWebHandler)
    print(f"Robodyno Ball-Throw WebUI running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down WebUI.")
        server.server_close()


if __name__ == "__main__":
    main()
