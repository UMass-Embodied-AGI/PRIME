from __future__ import annotations

import base64
import hashlib
from pathlib import Path
import time

from .protocol import dumps, jsonable


class RunLogger:
    def __init__(self, directory, config):
        self.directory = Path(directory)
        if self.directory.exists() and any(self.directory.iterdir()):
            raise FileExistsError(f"Output directory is not empty: {directory}")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.images = self.directory / "images"
        self.images.mkdir()
        self.started = time.monotonic()
        self.events = (self.directory / "events.jsonl").open("w", encoding="utf-8")
        self.write_json("config.json", config.to_dict())

    def _externalize(self, value):
        if isinstance(value, str) and value.startswith("data:image/") and ";base64," in value:
            header, encoded = value.split(",", 1)
            content = base64.b64decode(encoded, validate=True)
            suffix = ".png" if "image/png" in header else ".jpg"
            digest = hashlib.sha256(content).hexdigest()
            path = self.images / (digest + suffix)
            if not path.exists():
                path.write_bytes(content)
            return {"path": path.relative_to(self.directory).as_posix(), "sha256": digest, "mime_type": header[5:].split(";")[0]}
        if isinstance(value, dict):
            return {k: self._externalize(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._externalize(v) for v in value]
        return value

    def write_json(self, name, value):
        (self.directory / name).write_text(dumps(self._externalize(jsonable(value))) + "\n", encoding="utf-8")

    def record(self, kind, payload):
        self.events.write(dumps({"event": kind, "wall_time_seconds": time.monotonic() - self.started,
                                 "payload": self._externalize(jsonable(payload))}) + "\n")
        self.events.flush()

    def close(self):
        self.events.close()
