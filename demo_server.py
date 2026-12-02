"""Browser demo for the presentation.

Double-click "Run Demo.command" (macOS), or run:   .venv/bin/python demo_server.py
It starts a small web server on 127.0.0.1 (this computer only) and opens demo.html in the browser.
The page's buttons run the real scripts live and stream their output. Only the fixed steps in STEPS
can be run. Uses the standard library only.
"""
import json
import os
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "demo.html"
FIG = ROOT / "figures"
DATA = ROOT / "data" / "ipl_json.zip"
STEPS = {
    "small": ["src/small_example.py"],
    "tests": ["tests/test_methods.py"],
    "run_all": ["src/run_all.py"],
}
OUTPUTS = ["figures", "docs/report"]   # rewritten by run_all.py; restored afterwards if they were clean
RUNNING = threading.Lock()


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True).returncode
    except OSError:
        return -1


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_body(self, body, ctype, code=200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self.send_body(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif path == "/status":
            info = {"data": DATA.exists(), "python": sys.version.split()[0]}
            self.send_body(json.dumps(info).encode(), "application/json")
        elif path.startswith("/fig/"):
            name = path[len("/fig/"):]
            f = FIG / name
            if name.endswith(".png") and "/" not in name and f.is_file():
                self.send_body(f.read_bytes(), "image/png")
            else:
                self.send_body(b"not found", "text/plain", 404)
        elif path.startswith("/run/"):
            self.run_step(path[len("/run/"):])
        else:
            self.send_body(b"not found", "text/plain", 404)

    def run_step(self, step):
        if step not in STEPS:
            return self.send_body(b"unknown step", "text/plain", 404)
        if not RUNNING.acquire(blocking=False):
            return self.send_body(b"another step is still running", "text/plain", 409)
        proc = None
        try:
            restore = step == "run_all" and git("diff", "--quiet", "--", *OUTPUTS) == 0
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            env = dict(os.environ, PYTHONUNBUFFERED="1", MPLBACKEND="Agg")
            proc = subprocess.Popen([sys.executable, "-u", *STEPS[step]], cwd=ROOT, env=env, text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
            for line in proc.stdout:
                self.wfile.write(line.encode())
                self.wfile.flush()
            code = proc.wait()
            if restore:
                git("restore", "--", *OUTPUTS)
            self.wfile.write(f"\n__EXIT__ {code}\n".encode())
        except (BrokenPipeError, ConnectionResetError):
            if proc and proc.poll() is None:
                proc.kill()
        finally:
            RUNNING.release()


def main():
    for port in range(8765, 8776):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    else:
        sys.exit("No free port between 8765 and 8775.")
    url = f"http://127.0.0.1:{port}/"
    print(f"Demo page: {url}\nLeave this window open during the demo; press Ctrl+C to stop.")
    if not DATA.exists():
        print("Warning: data/ipl_json.zip is missing; step 3 will download it (needs internet).")
    if "--no-browser" not in sys.argv:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
