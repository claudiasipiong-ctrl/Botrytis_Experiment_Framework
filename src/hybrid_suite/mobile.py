"""LAN browser prototype measuring upload through presentation on the client."""
from __future__ import annotations

import io
import json
import re
import secrets
import socket
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Lock
from urllib.parse import urlsplit

from PIL import Image

from hybrid_suite.android import open_emulator
from hybrid_suite.state import PAIRS, read
from hybrid_suite.video import draw_predictions, jpeg
from utils.durable import atomic_json
from utils.hashing import sha256_bytes, sha256_file, sha256_json
from utils.timing import summarize_ms

TRIALS = 10
UI_ROOT = Path(__file__).parent / "ui"
UI_ASSETS = {
    "canopia.css": "text/css; charset=utf-8",
    "medicion.js": "text/javascript; charset=utf-8",
    "canopia.webp": "image/webp",
    "instrument-sans.woff2": "font/woff2",
    "instrument-serif.woff2": "font/woff2",
}


def serve(evaluation, folder, key, inputs, port=8765, host="0.0.0.0", announce=print):
    from hybrid_suite.video import frame_rgb
    import cv2
    import numpy as np
    import gc

    folder.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(24)
    page = (UI_ROOT / "index.html").read_bytes().replace(b"__ASSET_BASE__", f"/{token}".encode("ascii"))
    frontend_revision = sha256_json({name: sha256_file(UI_ROOT / name) for name in ["index.html", *UI_ASSETS]})
    samples = []
    clips = sorted(inputs.glob("sintetico-*.avi"))
    if len(clips) != TRIALS:
        raise RuntimeError("Faltan clips de entrada del prototipo.")
    for path in clips:
        cap = cv2.VideoCapture(str(path))
        try:
            samples.append(jpeg(frame_rgb(cap)))
        finally:
            cap.release()
    digests = list(map(sha256_bytes, samples))
    pending = {}
    active = {}
    trial_lock = Lock()
    client_seen = Event()
    restart_file = folder / "restart.json"
    recording = folder
    if restart_file.is_file():
        generation = read(restart_file).get("generation", "")
        if not re.fullmatch(r"[a-f0-9]{16}", generation):
            raise RuntimeError("Estado de reinicio móvil inválido.")
        recording = folder / "recordings" / generation

    def client_trials(client, hybrid):
        def exists(i):
            path = recording / "trials" / f"{hybrid}-{i}.json"
            if not path.is_file():
                return False
            row = read(path)
            if (row["key"], row["client"], row["device"]) != (key, client, read(recording / "client.json")["device"]):
                raise RuntimeError("Registro de cliente incompatible con la comparación.")
            return True
        return [i for i in range(TRIALS) if not exists(i)]

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body, content_type, **headers):
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Referrer-Policy", "no-referrer")
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(body)
            except (ConnectionError, TimeoutError):
                # A canceled probe or request must not abort the listener or report another error.
                self.close_connection = True

        def json(self, payload, status=200):
            self.send(status, json.dumps(payload).encode(), "application/json")

        def log_message(self, *_args):
            # Keep the token out of file and console logs.
            return

        def body(self, maximum):
            self.connection.settimeout(20)
            size = int(self.headers.get("Content-Length", 0 if maximum == 0 else -1))
            if not 0 <= size <= maximum:
                raise ValueError("Tamaño no válido.")
            data = self.rfile.read(size)
            if len(data) != size:
                raise ValueError("Solicitud incompleta.")
            return data

        def dispatch(self, post=False):
            entered = time.perf_counter()
            path = urlsplit(self.path).path.strip("/").split("/")
            if not post and path == ["healthz"]:
                self.json({"status": "ready"})
                return
            if not secrets.compare_digest(path[0].encode("utf-8"), token.encode("ascii")):
                self.json({"error": "Ruta incorrecta o expirada. Use la URL completa de la consola."}, 404)
                return
            client_seen.set()
            with trial_lock:
                self.dispatch_trial(path[1:], post, entered)

        def dispatch_trial(self, action, post, entered):
            nonlocal recording
            receipt = recording / "client.json"
            try:
                if not post and action == []:
                    self.send(200, page, "text/html; charset=utf-8")
                elif not post and len(action) == 2 and action[0] == "assets" and action[1] in UI_ASSETS:
                    name = action[1]
                    self.send(200, (UI_ROOT / name).read_bytes(), UI_ASSETS[name])
                elif not post and action == ["client"]:
                    self.json({"trials": TRIALS})
                elif not post and len(action) == 2 and action[0] == "input":
                    i = int(action[1])
                    if not 0 <= i < TRIALS:
                        raise ValueError("Índice no válido.")
                    self.send(200, samples[i], "image/jpeg")
                elif not post and len(action) == 2 and action[0] == "schedule":
                    client = action[1]
                    if len(client) != 32 or any(c not in "abcdef0123456789" for c in client):
                        raise ValueError("Cliente inválido.")
                    if receipt.is_file() and read(receipt)["client"] != client:
                        raise ValueError("Use el mismo navegador/dispositivo de la medición anterior.")
                    remaining = {hybrid: client_trials(client, hybrid) for hybrid in PAIRS}
                    self.json({hybrid: indices for hybrid, indices in remaining.items() if indices})
                elif post and action == ["reset"]:
                    body = json.loads(self.body(8192))
                    profile = read(receipt) if receipt.is_file() else None
                    if profile is None or profile["client"] != body.get("client") or profile["key"] != key:
                        raise ValueError("Solo el navegador que inició la medición puede reiniciarla.")
                    if (folder / "summary.json").is_file():
                        raise ValueError("La medición ya está cerrada.")
                    generation = secrets.token_hex(8)
                    previous = recording
                    # A restored snapshot can contain discarded samples at the old path.
                    atomic_json(restart_file, {"generation": generation})
                    recording = folder / "recordings" / generation
                    pending.clear()
                    active.clear()
                    for hybrid in PAIRS:
                        for index in range(TRIALS):
                            (previous / "trials" / f"{hybrid}-{index}.json").unlink(missing_ok=True)
                    receipt.unlink()
                    self.json({"reset": True})
                elif post and len(action) == 2 and action[0] == "activate" and action[1] in PAIRS:
                    hybrid = action[1]
                    self.body(0)
                    if active.get("hybrid") != hybrid:
                        import torch
                        active.clear()
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        models = evaluation.load(hybrid)
                        point = evaluation.point(hybrid)
                        with Image.open(io.BytesIO(samples[0])) as image:
                            for _ in range(int(evaluation.cfg["benchmark"]["warmup_iterations"])):
                                evaluation.frame(image.convert("RGB"), models, point)
                        active.update(hybrid=hybrid, models=models, point=point)
                    self.json({"warm": True})
                elif post and len(action) == 3 and action[0] == "infer" and action[1] == active.get("hybrid"):
                    i = int(action[2])
                    body = self.body(2_000_000)
                    if not 0 <= i < TRIALS or sha256_bytes(body) != digests[i]:
                        raise ValueError("La muestra difiere de la entrada sintética fijada.")
                    with Image.open(io.BytesIO(body)) as image:
                        rgb = image.convert("RGB")
                    preds, stages = evaluation.frame(rgb, active["models"], active["point"])
                    output = jpeg(draw_predictions(rgb, preds, action[1]))
                    nonce = secrets.token_hex(16)
                    pending.clear()
                    pending[nonce] = {"hybrid": action[1], "sample": i, "input_sha256": digests[i],
                                      "server_ms": (time.perf_counter() - entered) * 1000, **stages}
                    self.send(200, output, "image/jpeg", **{"X-Trial": nonce})
                elif post and action == ["report"]:
                    body = json.loads(self.body(8192))
                    row = pending.get(body["nonce"])
                    if row is None:
                        raise ValueError("Medición caducada.")
                    client = body["client"]
                    device = {k: body[k] for k in ("platform", "ua", "width", "height", "dpr")}
                    if device["ua"] != self.headers.get("User-Agent"):
                        raise ValueError("Identidad de navegador incoherente.")
                    if not np.isfinite(body["client_ms"]) or body["client_ms"] <= 0:
                        raise ValueError("Tiempo de cliente inválido.")
                    viewport = {k: device[k] for k in ("width", "height")}
                    if receipt.is_file():
                        profile = read(receipt)
                        original = profile["device"]
                        # Chrome's toolbar can resize the viewport after the first prediction.
                        # Keep the original receipt intact and record actual dimensions per trial.
                        if (profile["client"] != client or profile["key"] != key
                                or any(device[k] != original[k] for k in ("platform", "ua", "dpr"))):
                            raise ValueError("El navegador o la escala de pantalla difieren de la medición anterior.")
                        device = original
                    else:
                        atomic_json(receipt, {"client": client, "device": device, "key": key})
                    file = recording / "trials" / f"{row['hybrid']}-{row['sample']}.json"
                    if not file.is_file():
                        atomic_json(file, {**row, "client": client, "device": device, "viewport": viewport,
                                           "client_ms": body["client_ms"], "key": key, "frontend_revision": frontend_revision})
                    pending.pop(body["nonce"])
                    self.json({"recorded": True})
                else:
                    self.json({"error": "Petición no válida"}, 400)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                try:
                    self.json({"error": str(exc)}, 400)
                except OSError:
                    pass

        def do_GET(self):
            self.dispatch()

        def do_POST(self):
            self.dispatch(post=True)

    class ConnectionLimitedServer(ThreadingHTTPServer):
        def get_request(self):
            connection, address = super().get_request()
            connection.settimeout(20)
            return connection, address

    with ConnectionLimitedServer((host, port), Handler) as server:
        server.timeout = 1
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
                udp.connect(("192.0.2.1", 9))
                ip = udp.getsockname()[0]
        except OSError:
            ip = socket.gethostname()
        local_url = f"http://127.0.0.1:{server.server_port}/{token}"
        announce(f"Abra en el móvil conectado a la misma red: http://{ip}:{server.server_port}/{token}", flush=True)
        announce(f"URL exacta para el emulador con ADB Reverse: {local_url}", flush=True)
        announce(f"Diagnóstico local: http://127.0.0.1:{server.server_port}/healthz", flush=True)
        retry_adb, adb_status = open_emulator(local_url, server.server_port)
        announce(adb_status, flush=True)
        next_adb_check = time.monotonic() + 8
        while True:
            evaluation.clock.check()
            server.handle_request()
            if retry_adb and not client_seen.is_set() and time.monotonic() >= next_adb_check:
                retry_adb, message = open_emulator(local_url, server.server_port)
                if message != adb_status:
                    announce(message, flush=True)
                    adb_status = message
                next_adb_check = time.monotonic() + 8
            with trial_lock:
                receipt = recording / "client.json"
                if not receipt.exists():
                    continue
                profile = read(receipt)
                if any(client_trials(profile["client"], hybrid) for hybrid in PAIRS):
                    continue
                trial_paths = [recording / "trials" / f"{hybrid}-{i}.json" for hybrid in PAIRS for i in range(TRIALS)]
                rows = [read(path) for path in trial_paths]
                summary = {hybrid: {k: summarize_ms([r[k] for r in rows if r["hybrid"] == hybrid])
                           for k in ("client_ms", "server_ms", "pipeline_ms")} for hybrid in PAIRS}
                atomic_json(folder / "summary.json", {"key": key, "host": socket.gethostname(), "client": profile["device"],
                            "definition": "browser request through a second animation frame after drawing; includes transfer and browser decode",
                            "frontend_revisions": sorted({row.get("frontend_revision", "legacy") for row in rows}),
                            "results": summary, "trials": rows})
                outputs = [folder / "summary.json", receipt, *trial_paths]
                if restart_file.is_file():
                    outputs.append(restart_file)
                return [path.relative_to(folder).as_posix() for path in outputs]
