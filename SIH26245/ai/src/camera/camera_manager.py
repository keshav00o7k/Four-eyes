from __future__ import annotations
import os, re, threading, time
from dataclasses import dataclass, field
from typing import Callable, Optional, Union
from urllib.parse import urlsplit
import cv2

Source = Union[int, str]

@dataclass(frozen=True)
class CameraConfig:
    device_id: str
    name: str
    source: Source
    location: str = ""
    enabled: bool = True
    reconnect_delay: float = 2.0
    max_reconnect_delay: float = 30.0
    read_timeout_ms: int = 5000
    allowed_hosts: tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def from_dict(cls, item: dict) -> "CameraConfig":
        source = item.get("source")
        if isinstance(source, str):
            # Expand ${ENV_VAR}; fail closed if the variable is missing.
            for key in re.findall(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", source):
                value = os.environ.get(key)
                if not value:
                    raise ValueError(f"Environment variable {key} is not set")
                source = source.replace("${" + key + "}", value)
            source = source.strip()
            if source.isdigit(): source = int(source)
        if not isinstance(source, (int, str)) or (isinstance(source, str) and not source):
            raise ValueError("Camera source must be a USB index or stream URL")
        cfg = cls(
            device_id=str(item["device_id"]), name=str(item.get("name", item["device_id"])),
            source=source, location=str(item.get("location", "")),
            enabled=bool(item.get("enabled", True)),
            reconnect_delay=float(item.get("reconnect_delay", 2)),
            max_reconnect_delay=float(item.get("max_reconnect_delay", 30)),
            read_timeout_ms=int(item.get("read_timeout_ms", 5000)),
            allowed_hosts=tuple(item.get("allowed_hosts", ()))
        )
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", cfg.device_id):
            raise ValueError(f"Invalid device_id: {cfg.device_id}")
        if cfg.reconnect_delay <= 0 or cfg.max_reconnect_delay < cfg.reconnect_delay:
            raise ValueError("Invalid reconnect delay configuration")
        if isinstance(source, str):
            parsed = urlsplit(source)
            if parsed.scheme.lower() not in {"rtsp", "rtsps", "http", "https"} or not parsed.hostname:
                raise ValueError("Only rtsp/rtsps/http/https stream URLs are allowed")
            if parsed.username or parsed.password:
                raise ValueError("Do not embed credentials in stream URLs; use a protected secret store")
            if cfg.allowed_hosts and parsed.hostname not in cfg.allowed_hosts:
                raise ValueError(f"Host {parsed.hostname} is not in allowed_hosts")
        return cfg

@dataclass
class CameraStatus:
    device_id: str
    connected: bool = False
    last_frame_time: Optional[float] = None
    frames_received: int = 0
    reconnects: int = 0
    last_error: Optional[str] = None

class _CameraWorker:
    def __init__(self, config: CameraConfig, on_frame: Callable):
        self.config, self.on_frame = config, on_frame
        self.status = CameraStatus(config.device_id)
        self._stop = threading.Event()
        self._thread = None
        self._cap = None

    def start(self):
        self._thread = threading.Thread(target=self._run, name=f"camera-{self.config.device_id}", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._cap is not None: self._cap.release()
        if self._thread: self._thread.join(timeout=5)
        self.status.connected = False

    def _open(self):
        # OpenCV backend; network streams must be reachable from this edge machine.
        cap = cv2.VideoCapture(self.config.source, cv2.CAP_FFMPEG if isinstance(self.config.source, str) else cv2.CAP_ANY)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError("Could not open camera source")
        self._cap = cap
        self.status.connected = True
        self.status.last_error = None

    def _run(self):
        delay = self.config.reconnect_delay
        while not self._stop.is_set():
            try:
                if self._cap is None or not self._cap.isOpened():
                    self._open()
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    raise RuntimeError("Camera frame read failed")
                now = time.time()
                self.status.last_frame_time = now
                self.status.frames_received += 1
                self.on_frame(self.config, frame, now)
                delay = self.config.reconnect_delay
            except Exception as exc:
                self.status.connected = False
                self.status.last_error = str(exc)
                self.status.reconnects += 1
                if self._cap is not None:
                    self._cap.release(); self._cap = None
                self._stop.wait(delay)
                delay = min(delay * 2, self.config.max_reconnect_delay)
        if self._cap is not None: self._cap.release()
        self.status.connected = False

class CameraManager:
    """Runs one capture worker per camera; callback receives (config, frame, timestamp)."""
    def __init__(self, configs: list[CameraConfig], on_frame: Callable, max_cameras: int = 16):
        if not configs: raise ValueError("At least one camera must be configured")
        if len(configs) > max_cameras: raise ValueError(f"Maximum supported cameras is {max_cameras}")
        ids = [c.device_id for c in configs]
        if len(ids) != len(set(ids)): raise ValueError("Camera device_id values must be unique")
        self.workers = {c.device_id: _CameraWorker(c, on_frame) for c in configs if c.enabled}
        if not self.workers: raise ValueError("No enabled cameras in configuration")

    @classmethod
    def from_json(cls, path: str, on_frame: Callable, max_cameras: int = 16):
        import json
        with open(path, encoding="utf-8") as f: data = json.load(f)
        if not isinstance(data, dict) or not isinstance(data.get("cameras"), list):
            raise ValueError("Config must contain a cameras array")
        configs = [CameraConfig.from_dict(x) for x in data["cameras"]]
        return cls(configs, on_frame, max_cameras)

    def start(self):
        for worker in self.workers.values(): worker.start()

    def stop(self):
        for worker in self.workers.values(): worker.stop()

    def statuses(self):
        return {device_id: vars(worker.status).copy() for device_id, worker in self.workers.items()}
