import json
import socket
from itertools import count
from threading import Lock
from time import perf_counter

import numpy as np


class ProtocolError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


class MinecraftClient:
    """One controller connection using line-delimited JSON."""

    def __init__(self, port: int = 8765, timeout: float = 25.0):
        self._socket = socket.create_connection(("127.0.0.1", port), timeout)
        self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._reader = self._socket.makefile("rb")
        self._ids = count(1)
        self._lock = Lock()
        self._closed = False
        self.last_round_trip = 0.0
        self.last_json_decode = 0.0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def request(self, command: str, **fields) -> dict:
        if "id" in fields:
            raise ValueError("Request IDs are assigned by MinecraftClient")
        with self._lock:
            if self._closed:
                raise ConnectionError("Minecraft client is closed")
            request_id = str(next(self._ids))
            packet = json.dumps(
                {"id": request_id, "command": command, **fields},
                separators=(",", ":"), allow_nan=False,
            ).encode("utf-8")
            if len(packet) > 16_384:
                raise ValueError("Request exceeds 16384 bytes")
            try:
                started = perf_counter()
                self._socket.sendall(packet + b"\n")
                line = self._reader.readline(16_000_001)
                self.last_round_trip = perf_counter() - started
                if not line.endswith(b"\n") or len(line) > 16_000_000:
                    raise ConnectionError("Incomplete or oversized response from Minecraft")
                started = perf_counter()
                reply = json.loads(line)
                self.last_json_decode = perf_counter() - started
                if not isinstance(reply, dict) or reply.get("id") != request_id:
                    raise ConnectionError("Unexpected response from Minecraft")
            except (OSError, ValueError):
                self._close()
                raise
            if not reply["ok"]:
                error = reply["error"]
                raise ProtocolError(error["code"], error["message"])
            return reply

    def ping(self) -> dict:
        return self.request("ping")

    def get_state(self) -> dict:
        return self.request("get_state")["observation"]

    def configure(self, **settings) -> dict:
        return self.request("configure", **settings)["settings"]

    def generate_map(self, *, seed, difficulty="medium", platforms=10, min_size=None,
                     max_size=None, min_gap=None, max_gap=None, min_height_delta=None,
                     max_height_delta=None, turn_probability=None) -> dict:
        if type(seed) is not int or not -(1 << 63) <= seed < (1 << 63):
            raise ValueError("seed must be a signed 64-bit integer")
        options = {
            "min_size": min_size, "max_size": max_size, "min_gap": min_gap, "max_gap": max_gap,
            "min_height_delta": min_height_delta, "max_height_delta": max_height_delta,
            "turn_probability": turn_probability,
        }
        return self.request("generate_map", seed=str(seed), difficulty=difficulty, platforms=platforms,
                            **{key: value for key, value in options.items() if value is not None})

    def get_map_metadata(self) -> dict:
        return self.request("get_map_metadata")["map"]

    def reset(self, *, seed: int | None = None) -> dict:
        fields = {} if seed is None else {"seed": str(seed)}
        return self.request("reset", **fields)

    def step(self, action: dict, ticks: int | None = None) -> dict:
        fields = {} if ticks is None else {"ticks": ticks}
        return self.request("step", action=action, **fields)

    def pause(self):
        self.request("pause")

    def resume(self):
        self.request("resume")

    def close(self):
        with self._lock:
            self._close()

    def _close(self):
        if not self._closed:
            self._closed = True
            self._reader.close()
            self._socket.close()


def decode_blocks(blocks: dict) -> np.ndarray:
    """Return [X, Y, Z, 4] int32 with registry ID, collision, air and liquid."""
    palette = np.asarray(
        [[index, flags & 1, (flags >> 1) & 1, (flags >> 2) & 1]
         for index, _, flags in blocks["palette"]],
        dtype=np.int32,
    )
    indices = np.asarray(blocks["indices"], dtype=np.intp)
    return palette[indices].reshape(*blocks["shape"], 4)
