# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2026 Edward Ashdown
"""Portable Multi-Agent Supervisory OpenAI Router for Inkling 2 Mini on RDNA4 (gfx1201).

Manages single-GPU residency with drain-safe live model switching (`threading.Condition`),
SSE keepalive heartbeats while switching or queuing, optional Windows working-set trimming,
and Wave 14B runtime tuning defaults for Full IQ4_NL + Zero-Unfusion DSpark Tree speculation.

Configuration (environment variables):
  INKLING_HOST          Router bind host (default: 127.0.0.1)
  INKLING_PORT          Router public port (default: 18173)
  INKLING_CHILD_PORT    Internal ie-serve port (default: 18174)
  INKLING_MODEL_DIR     Directory containing .gguf models (default: ./models)
  INKLING_BIN_DIR       Directory containing ie-serve[.exe] & *.hsaco (default: ./build/rdna4-bin)
  INKLING_KV_CACHE_DIR  Optional disk KV cache directory (default: ./kv-cache)
  INKLING_LOG_DIR       Log directory (default: ./logs)
  INKLING_ROCM_BIN      Optional semicolon/colon-separated ROCm SDK DLL/bin dirs
  INKLING_HIP_DEVICE    GPU index for HIP_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES (default: 0)
  INKLING_DXGI_ADAPTER  DXGI adapter index for IE_DXGI_ADAPTER (default: INKLING_HIP_DEVICE)
  INKLING_DEFAULT_MODEL Initial profile ID to load (default: inkling-2-mini-uncensored)
  INKLING_GLOB_KV       Global-layer KV mode: "q4rot" (~22.5 GiB) or "f16" (~28.2 GiB) (default: q4rot)
"""
from __future__ import annotations

import ctypes
import http.server
import json
import os
import socket
import socketserver
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
LISTEN_HOST = os.environ.get("INKLING_HOST", "127.0.0.1")
LISTEN_PORT = int(os.environ.get("INKLING_PORT", "18173"))
CHILD_PORT = int(os.environ.get("INKLING_CHILD_PORT", "18174"))
CHILD_BASE = f"http://{LISTEN_HOST}:{CHILD_PORT}"

MODEL_ROOT = Path(os.environ.get("INKLING_MODEL_DIR", str(ROOT_DIR / "models")))
BIN_DIR = Path(os.environ.get("INKLING_BIN_DIR", str(ROOT_DIR / "build" / "rdna4-bin")))
KV_CACHE_DIR = Path(os.environ.get("INKLING_KV_CACHE_DIR", str(ROOT_DIR / "kv-cache")))
LOG_DIR = Path(os.environ.get("INKLING_LOG_DIR", str(ROOT_DIR / "logs")))
KV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

EXE_NAME = "ie-serve.exe" if os.name == "nt" else "ie-serve"
RDNA4_SERVER_EXE = BIN_DIR / EXE_NAME
DSPARK_Q4K = MODEL_ROOT / "Inkling-2-Mini-DSpark-Q4_K.gguf"

HIP_DEV = os.environ.get("INKLING_HIP_DEVICE", "0")
DXGI_ADAPTER = os.environ.get("INKLING_DXGI_ADAPTER", HIP_DEV)
GLOB_KV = os.environ.get("INKLING_GLOB_KV", "q4rot")

PROFILES: dict[str, dict] = {
    "inkling-2-mini-uncensored": {
        "display_name": "Inkling 2 Mini Uncensored Full IQ4_NL RDNA4 Native (256K + DSpark Tree)",
        "model": MODEL_ROOT / "Inkling-2-Mini-Uncensored-IQ4_NL-fast.gguf",
        "mmproj": MODEL_ROOT / "mmproj-Inkling-2-Mini-Uncensored-F16.gguf",
        "context": 262144,
        "parallel": 16,
        "kv_unified": True,
        "chunk": 1024,
        "glob_kv": GLOB_KV,
        "draft_model": DSPARK_Q4K,
        "draft_max": 5,
        "draft_pmin": 0.55,
    },
    "inkling-2-mini-q8-compact": {
        "display_name": "Inkling 2 Mini Aligned Full IQ4_NL RDNA4 Native (256K + DSpark Tree)",
        "model": MODEL_ROOT / "Inkling-2-Mini-Aligned-IQ4_NL-fast.gguf",
        "mmproj": MODEL_ROOT / "mmproj-Inkling-2-Mini-Q8_0.gguf",
        "context": 262144,
        "parallel": 16,
        "kv_unified": True,
        "chunk": 1024,
        "glob_kv": GLOB_KV,
        "draft_model": DSPARK_Q4K,
        "draft_max": 5,
        "draft_pmin": 0.55,
    },
}


def _pick_default_model() -> str:
    env_def = os.environ.get("INKLING_DEFAULT_MODEL", "inkling-2-mini-uncensored")
    if env_def in PROFILES and PROFILES[env_def]["model"].is_file():
        return env_def
    for k, prof in PROFILES.items():
        if prof["model"].is_file():
            return k
    return env_def if env_def in PROFILES else "inkling-2-mini-uncensored"


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _rocm_env() -> dict[str, str]:
    env = os.environ.copy()
    extra_bins = os.environ.get("INKLING_ROCM_BIN", "").strip()
    if extra_bins:
        sep = ";" if os.name == "nt" else ":"
        env["PATH"] = extra_bins + sep + env.get("PATH", "")
    env["HIP_VISIBLE_DEVICES"] = HIP_DEV
    env["ROCR_VISIBLE_DEVICES"] = HIP_DEV
    env["IE_DXGI_ADAPTER"] = DXGI_ADAPTER
    env["IE_STREAM_PACE"] = "0"
    env["IE_CHUNK_FORCE"] = "1"
    env["IE_MOE_CACHE_SLOTS"] = "0"
    env["IE_DS_SPLIT"] = "1"
    env["IE_DS_SHORTLIST"] = "1"
    env["IE_DS_ROPE_OTF"] = "0"
    env["IE_DS_GLOB_WIN"] = "auto16k"
    env["IE_DS_KV_GROW"] = "0"
    env["IE_EMBED_HOST"] = "0"
    env["IE_INK_SLAB_COLOR"] = "1"
    env["IE_DS_FORESPARK"] = "1"
    env["IE_DS_FS_DVC"] = "1.60"
    env["IE_DS_FS_D0MIN"] = "1.75"
    env["IE_DS_TREE"] = "3"
    env["IE_DS_TREE_P2"] = "0.10"
    env["IE_INK_HEAD_256WG"] = "1"
    env["IE_SAM_HI_TEMP_ML"] = "9"
    env["IE_INKLING_Q8_REPACK_ALL"] = "1"
    env["IE_INK_R17_FLUTE_VER"] = "1"
    env["IE_DISK_CACHE"] = str(KV_CACHE_DIR)
    env["IE_DISK_CACHE_GB"] = os.environ.get("INKLING_DISK_CACHE_GB", "20")
    env["IE_RAM_CACHE_GB"] = "0"
    env["IE_DISK_PINNED_GB"] = "0"
    env["IE_DISK_PREWARM"] = "0"
    env["IE_DISK_RAM_GB"] = "0"
    env["IE_DISK_QUEUE_GB"] = "0.5"
    env["IE_DISK_LZ4"] = "1"
    return env


def _port_open(port: int) -> bool:
    with socket.socket() as sk:
        sk.settimeout(0.8)
        return sk.connect_ex((LISTEN_HOST, port)) == 0


def _trim_process_working_set(pid: int) -> bool:
    """Release clean post-load file-backed GGUF mmap pages from host RAM working set on Windows."""
    if os.name != "nt" or not pid:
        return False
    try:
        k32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        h = k32.OpenProcess(0x0500, False, int(pid))
        if not h:
            return False
        try:
            return bool(psapi.EmptyWorkingSet(h))
        finally:
            k32.CloseHandle(h)
    except Exception:
        return False


def _child_healthy() -> bool:
    try:
        with urllib.request.urlopen(CHILD_BASE + "/health", timeout=2) as r:
            return json.load(r).get("status") == "ok"
    except Exception:
        return False


class ModelManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._proc: subprocess.Popen | None = None
        self._active_id: str | None = None
        self._loading_id: str | None = None
        self._switching: bool = False
        self._inflight: int = 0
        self._waiting: int = 0
        self._last_switch_s: float = 0.0
        self._log_fh = None

    @property
    def active_id(self) -> str | None:
        return self._active_id

    def status_dict(self) -> dict:
        with self._lock:
            default_id = _pick_default_model()
            prof = PROFILES.get(self._active_id or default_id, {})
            return {
                "status": "ok",
                "hip_device": HIP_DEV,
                "active_model": self._active_id,
                "loading_model": self._loading_id,
                "switching": self._switching,
                "inflight": self._inflight,
                "waiting": self._waiting,
                "n_slots": prof.get("parallel", 1),
                "kv_unified": bool(prof.get("kv_unified", False)),
                "context_pool": prof.get("context", 0),
                "glob_kv": prof.get("glob_kv", GLOB_KV),
                "last_switch_s": self._last_switch_s,
            }

    def stop_child(self) -> None:
        with self._lock:
            if self._proc is not None:
                pid = self._proc.pid
                _log(f"Stopping active ie-serve child (pid={pid}, model={self._active_id})...")
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=15)
                except Exception:
                    try:
                        self._proc.kill()
                        self._proc.wait(timeout=10)
                    except Exception:
                        pass
                self._proc = None
            if self._log_fh is not None:
                try:
                    self._log_fh.close()
                except Exception:
                    pass
                self._log_fh = None
            self._active_id = None
            deadline = time.monotonic() + 20
            while _port_open(CHILD_PORT) and time.monotonic() < deadline:
                time.sleep(0.5)

    def _spawn_child_locked(self, target: str, heartbeat_cb=None) -> str:
        self._loading_id = target
        self._switching = True
        t0 = time.monotonic()
        try:
            self.stop_child()
            if not RDNA4_SERVER_EXE.is_file():
                raise FileNotFoundError(
                    f"Engine binary missing: {RDNA4_SERVER_EXE}. Build it with scripts/build-windows-rocm10.ps1 or build-linux-rocm.sh"
                )
            prof = PROFILES[target]
            if not prof["model"].is_file():
                raise FileNotFoundError(f"Model file missing: {prof['model']}. Run scripts/download-models.ps1")

            env = _rocm_env()
            gkv = prof.get("glob_kv", "q4rot")
            if gkv != "f16":
                env["IE_INK_GLOB_KV"] = gkv
                env["IE_KV_GROW"] = "1"
                env["IE_KV_VMM"] = "0"
            else:
                env.pop("IE_INK_GLOB_KV", None)
                env["IE_KV_GROW"] = "0"
                env["IE_KV_VMM"] = "0"

            cmd = [
                str(RDNA4_SERVER_EXE),
                str(prof["model"]),
                "--backend", "gpu",
                "--hsaco", str(BIN_DIR / "ie_kernels.hsaco"),
                "--host", LISTEN_HOST,
                "--port", str(CHILD_PORT),
                "--name", target,
                "--ctx", str(prof["context"]),
                "--chunk", str(prof.get("chunk", 1024)),
                "--dry-multiplier", "0.8",
                "--dry-base", "1.75",
                "--dry-allowed-length", "24",
                "--tool-temp", "0",
                "--effort", "high",
                "--queue", str(prof.get("parallel", 16)),
            ]
            if prof.get("draft_model") and prof["draft_model"].is_file():
                cmd += [
                    "--dspark", str(prof["draft_model"]),
                    "--draft", str(prof.get("draft_max", 5)),
                    "--draft-pmin", str(prof.get("draft_pmin", 0.55)),
                ]
            if prof.get("mmproj") and prof["mmproj"].is_file():
                cmd += ["--mmproj", str(prof["mmproj"])]

            log_path = LOG_DIR / f"child-{target}.log"
            self._log_fh = log_path.open("w", encoding="utf-8")
            _log(
                f"Starting '{target}' on GPU {HIP_DEV} (np={prof['parallel']}, "
                f"ctx={prof['context']}, glob_kv={gkv})..."
            )
            popen_kw: dict = {
                "cwd": str(BIN_DIR),
                "stdout": self._log_fh,
                "stderr": subprocess.STDOUT,
                "env": env,
            }
            if os.name == "nt":
                popen_kw["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.NORMAL_PRIORITY_CLASS
            self._proc = subprocess.Popen(cmd, **popen_kw)

            deadline = time.monotonic() + 540
            last_hb = time.monotonic()
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    raise RuntimeError(f"ie-serve exited early (code={self._proc.returncode}); check {log_path}")
                if _child_healthy():
                    trimmed = _trim_process_working_set(self._proc.pid)
                    self._active_id = target
                    self._last_switch_s = round(time.monotonic() - t0, 2)
                    _log(f"Model '{target}' ready in {self._last_switch_s}s (ws_trimmed={trimmed}).")
                    return target
                if heartbeat_cb and time.monotonic() - last_hb >= 4.0:
                    try:
                        heartbeat_cb()
                    except Exception:
                        pass
                    last_hb = time.monotonic()
                self._cond.wait(timeout=1.0)

            self.stop_child()
            raise TimeoutError(f"Timed out waiting for '{target}' to become healthy")
        finally:
            self._loading_id = None
            self._switching = False
            self._cond.notify_all()

    def ensure_loaded(self, model_id: str, heartbeat_cb=None) -> str:
        target = model_id if model_id in PROFILES else _pick_default_model()
        with self._lock:
            deadline = time.monotonic() + 540
            last_hb = time.monotonic()
            while True:
                if (
                    not self._switching
                    and self._active_id == target
                    and self._proc is not None
                    and self._proc.poll() is None
                    and _child_healthy()
                ):
                    return target
                if self._switching or self._inflight > 0:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Timed out waiting for model switch or active streams")
                    if heartbeat_cb and time.monotonic() - last_hb >= 4.0:
                        try:
                            heartbeat_cb()
                        except Exception:
                            pass
                        last_hb = time.monotonic()
                    self._cond.wait(timeout=1.0)
                    continue
                return self._spawn_child_locked(target, heartbeat_cb=heartbeat_cb)

    @contextmanager
    def acquire_request(self, model_id: str, heartbeat_cb=None):
        target = model_id if model_id in PROFILES else (self._active_id or _pick_default_model())
        with self._lock:
            self._waiting += 1
            try:
                deadline = time.monotonic() + 540
                last_hb = time.monotonic()
                while True:
                    if (
                        not self._switching
                        and self._active_id == target
                        and self._proc is not None
                        and self._proc.poll() is None
                    ):
                        if self._inflight < max(4, PROFILES[target]["parallel"] * 2):
                            self._inflight += 1
                            break
                    if not self._switching and self._inflight == 0:
                        self._spawn_child_locked(target, heartbeat_cb=heartbeat_cb)
                        continue
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out waiting for slot on '{target}'")
                    if heartbeat_cb and time.monotonic() - last_hb >= 4.0:
                        try:
                            heartbeat_cb()
                        except Exception:
                            pass
                        last_hb = time.monotonic()
                    self._cond.wait(timeout=1.0)
            finally:
                self._waiting -= 1
        try:
            yield target
        finally:
            with self._lock:
                self._inflight = max(0, self._inflight - 1)
                self._cond.notify_all()


MANAGER = ModelManager()


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class RouterHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def _send_json(self, code: int, obj: dict) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path in ("/health", "/v1/health"):
            return self._send_json(200, MANAGER.status_dict())
        if self.path in ("/v1/models", "/models"):
            now = int(time.time())
            data = [
                {
                    "id": mid,
                    "object": "model",
                    "created": now,
                    "owned_by": "inkling-r9700-local",
                    "meta": {
                        "n_ctx_train": prof["context"],
                        "n_slots": prof["parallel"],
                        "kv_unified": prof["kv_unified"],
                        "display_name": prof["display_name"],
                        "loaded": MANAGER.active_id == mid,
                    },
                }
                for mid, prof in PROFILES.items()
            ]
            return self._send_json(200, {"object": "list", "data": data})

        if MANAGER.active_id is None:
            MANAGER.ensure_loaded(_pick_default_model())
        try:
            with urllib.request.urlopen(CHILD_BASE + self.path, timeout=30) as resp:
                body = resp.read()
                self.send_response(resp.status)
                self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
        except urllib.error.HTTPError as e:
            self._send_json(e.code, {"error": {"message": f"upstream HTTP {e.code}"}})
        except Exception as e:
            self._send_json(502, {"error": {"message": str(e)}})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            return self._send_json(400, {"error": {"message": "invalid JSON body"}})

        if self.path == "/router/switch":
            target = payload.get("model") or _pick_default_model()
            if target not in PROFILES:
                return self._send_json(400, {"error": {"message": f"unknown model {target!r}"}})
            try:
                loaded = MANAGER.ensure_loaded(target)
                return self._send_json(200, {"ok": True, "active_model": loaded, "switch_s": MANAGER._last_switch_s})
            except Exception as e:
                return self._send_json(500, {"error": {"message": str(e)}})

        req_model = payload.get("model") or MANAGER.active_id or _pick_default_model()
        target = req_model if req_model in PROFILES else (MANAGER.active_id or _pick_default_model())
        is_stream = bool(payload.get("stream"))
        headers_sent = False
        need_wait = (MANAGER.active_id != target) or MANAGER._switching

        def _hb():
            if headers_sent:
                self.wfile.write(b": switching-or-queued\n\n")
                self.wfile.flush()

        if is_stream and need_wait:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            headers_sent = True
            _hb()

        try:
            with MANAGER.acquire_request(target, heartbeat_cb=_hb if headers_sent else None) as active:
                payload["model"] = active
                req = urllib.request.Request(
                    CHILD_BASE + self.path,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=600) as resp:
                    if is_stream:
                        if not headers_sent:
                            self.send_response(resp.status)
                            self.send_header("Content-Type", resp.headers.get("Content-Type", "text/event-stream; charset=utf-8"))
                            self.send_header("Cache-Control", "no-cache")
                            self.send_header("Connection", "close")
                            self.end_headers()
                            headers_sent = True
                        while True:
                            line = resp.readline()
                            if not line:
                                break
                            self.wfile.write(line)
                            self.wfile.flush()
                    else:
                        body = resp.read()
                        self.send_response(resp.status)
                        self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
                        self.send_header("Content-Length", str(len(body)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(body)
        except urllib.error.HTTPError as e:
            err_body = e.read()
            if headers_sent:
                try:
                    self.wfile.write(f"data: {err_body.decode('utf-8', 'ignore')}\n\ndata: [DONE]\n\n".encode("utf-8"))
                    self.wfile.flush()
                except Exception:
                    pass
            else:
                self.send_response(e.code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(err_body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass
        except Exception as exc:
            if headers_sent:
                try:
                    self.wfile.write(f"data: {json.dumps({'error': {'message': str(exc)}})}\n\ndata: [DONE]\n\n".encode("utf-8"))
                    self.wfile.flush()
                except Exception:
                    pass
            else:
                self._send_json(503, {"error": {"message": str(exc)}})


def main() -> None:
    preload = _pick_default_model()
    _log(f"Inkling 2 Mini RDNA4 Router listening on http://{LISTEN_HOST}:{LISTEN_PORT} (GPU={HIP_DEV}, glob_kv={GLOB_KV})")
    if preload in PROFILES and PROFILES[preload]["model"].is_file():
        threading.Thread(target=lambda: MANAGER.ensure_loaded(preload), daemon=True).start()
    httpd = ThreadedHTTPServer((LISTEN_HOST, LISTEN_PORT), RouterHandler)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        MANAGER.stop_child()


if __name__ == "__main__":
    main()
