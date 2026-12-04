"""Run the street-drive benchmarks in a dedicated Chrome window (own temporary profile), so they use
whatever GPU Windows gives chrome.exe, independent of the browser that drives the agent.

    .venv/Scripts/python.exe scripts/bench_run.py            # Vite dev server must be on :5179
    -> reports/bench_<date>.json

Each page POSTs its summary to a local receiver (?report=...); the window is closed after each run.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import threading
import time
from datetime import date
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PORT = 5181
BASE = "http://localhost:5179"
RUNS = {
    "cesium": f"{BASE}/?corridor=jakarta_360_test&bench=1",
    "playcanvas_webgl2": f"{BASE}/bench.html?run=1&device=webgl2",
    "playcanvas_webgpu": f"{BASE}/bench.html?run=1",
}
results: dict[str, dict] = {}
current = {"name": ""}


class Receiver(BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        self.send_response(204); self.send_header("Access-Control-Allow-Origin", "*"); self.end_headers()

    def do_POST(self):
        results[current["name"]] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200); self.send_header("Access-Control-Allow-Origin", "*"); self.end_headers()

    def log_message(self, *a):
        pass


def main() -> None:
    srv = HTTPServer(("127.0.0.1", PORT), Receiver)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    for name, url in RUNS.items():
        current["name"] = name
        prof = tempfile.mkdtemp(prefix="bench_chrome_")
        p = subprocess.Popen([CHROME, f"--user-data-dir={prof}", "--no-first-run", "--no-default-browser-check",
                              "--window-size=1280,1000", "--window-position=0,0",
                              "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
                              "--disable-backgrounding-occluded-windows",
                              # measure the renderer, not the display refresh rate
                              "--disable-gpu-vsync", "--disable-frame-rate-limit",
                              f"--app={url}&report=http://127.0.0.1:{PORT}/"])
        t0 = time.time()
        while name not in results and time.time() - t0 < 300:
            time.sleep(1)
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
        time.sleep(2)
        shutil.rmtree(prof, ignore_errors=True)
        print(name, json.dumps(results.get(name, "TIMEOUT")))
    out = ROOT / "reports" / f"bench_{date.today().isoformat()}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=1))
    print("->", out)
    srv.shutdown()


if __name__ == "__main__":
    main()
