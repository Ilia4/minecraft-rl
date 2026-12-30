"""Streaming inspection and statistics for RLR1 population replays."""

import argparse
import csv
import io
import json
import struct
import zlib
from pathlib import Path


_HEADER = struct.Struct(">iiiii")
_FRAME = struct.Struct(">qqqffi")
_AGENT = struct.Struct(">iBi6d6fBB2fbBB")
REASONS = (None, "goal", "fall", "death", "step_limit", "unloaded")


def _read(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise EOFError("Incomplete RLR1 block")
    return data


def _json(stream):
    (size,) = struct.unpack(">i", _read(stream, 4))
    if not 0 <= size <= 1_048_576:
        raise ValueError("Invalid RLR1 JSON length")
    return json.loads(_read(stream, size))


class Replay:
    """Scan block offsets once and decode only the blocks needed for a seek."""

    def __init__(self, path, *, recover=False):
        self.path = Path(path)
        self.index = []
        self.complete = False
        self.frame_count = 0
        with self.path.open("rb") as stream:
            if _read(stream, 4) != b"RLR1":
                raise ValueError("Unsupported replay format")
            self.metadata = _json(stream)
            end = self.path.stat().st_size
            while stream.tell() < end:
                try:
                    first = _read(stream, 4)
                    if first == b"\xff" * 4:
                        self.complete = stream.tell() == end
                        break
                    start, count, raw, packed, checksum = _HEADER.unpack(first + _read(stream, 16))
                    if (start != self.frame_count or not 0 <= count <= 32
                            or not 0 < raw <= 26_000_000 or not 0 < packed <= 26_000_000
                            or stream.tell() + packed > end):
                        raise ValueError("Invalid RLR1 block header")
                    offset = stream.tell()
                    if recover:
                        self._inflate(stream, raw, packed, checksum)
                    else:
                        stream.seek(packed, 1)
                    self.index.append((start, count, offset, raw, packed, checksum))
                    self.frame_count += count
                except (EOFError, ValueError, zlib.error):
                    if not recover:
                        raise
                    break
            if not self.complete and not recover:
                raise ValueError("Replay has no clean footer; open with recover=True")

    @staticmethod
    def _inflate(stream, raw, packed, checksum):
        decoder = zlib.decompressobj()
        payload = decoder.decompress(_read(stream, packed), raw + 1)
        if (len(payload) != raw or not decoder.eof or decoder.unused_data
                or zlib.crc32(payload) != checksum & 0xFFFFFFFF):
            raise ValueError("RLR1 block integrity check failed")
        return payload

    def records(self, *, first_frame=0):
        with self.path.open("rb") as stream:
            for start, count, offset, raw, packed, checksum in self.index:
                if start + count < first_frame:
                    continue
                stream.seek(offset)
                block = io.BytesIO(self._inflate(stream, raw, packed, checksum))
                number = start
                while kind := block.read(1):
                    if kind == b"\x02":
                        yield {"type": "rewards", **_json(block)}
                        continue
                    if kind not in (b"\x01", b"\x03"):
                        raise ValueError("Unknown RLR1 record")
                    tick, world, time, rain, thunder, changes = _FRAME.unpack(_read(block, _FRAME.size))
                    if not 0 <= changes <= 2_000_000:
                        raise ValueError("Invalid number of changed blocks")
                    deltas = tuple(struct.iter_unpack(">qi", _read(block, 12 * changes)))
                    agents = []
                    for expected in self.metadata["agent_ids"]:
                        actor = _AGENT.unpack(_read(block, _AGENT.size))
                        ident, skin, ticks = actor[:3]
                        flags, keys, yaw, pitch, slot, reason, length = actor[15:]
                        if ident != expected or skin >= 50 or reason >= len(REASONS):
                            raise ValueError("Invalid RLR1 actor")
                        visits = int.from_bytes(_read(block, length), "little")
                        agents.append(dict(id=ident, skin=skin, ticks=ticks, position=actor[3:6],
                                           velocity=actor[6:9], rotation=actor[9:13], walk=actor[13:15], flags=flags,
                                           action=(keys, yaw, pitch, slot), reason=REASONS[reason],
                                           checkpoints=[i for i in range(visits.bit_length()) if visits & (1 << i)]))
                    if number >= first_frame:
                        yield dict(type="reset" if kind == b"\x03" else "frame", frame=number,
                                   population_tick=tick, world_tick=world, time=time,
                                   rain=rain, thunder=thunder, deltas=deltas, agents=agents)
                    number += 1
                if number != start + count:
                    raise ValueError("RLR1 frame count does not match block index")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--recover", action="store_true")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    replay = Replay(args.replay, recover=args.recover)
    result = {"metadata": replay.metadata, "frames": replay.frame_count, "complete": replay.complete}
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("tick", "id", "x", "y", "z", "vx", "vy", "vz", "reason",
                             "checkpoints", "reward", "return"))
            pending = None

            def write_frame(frame, stamp=None):
                for i, agent in enumerate(frame["agents"]):
                    writer.writerow((frame["population_tick"], agent["id"], *agent["position"],
                                     *agent["velocity"], agent["reason"],
                                     " ".join(map(str, agent["checkpoints"])),
                                     stamp["reward"][i] if stamp else None,
                                     stamp["return"][i] if stamp else None))

            for record in replay.records():
                if record["type"] == "rewards":
                    if pending and pending["population_tick"] == record["population_tick"]:
                        write_frame(pending, record)
                        pending = None
                else:
                    if pending:
                        write_frame(pending)
                    pending = record
            if pending:
                write_frame(pending)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
