"""Wire format for the LPSim live visualization frame stream (.lpf).

Frame layout (little-endian):

    header (24 bytes):
        magic          char[4]   b"LPSV"
        version        uint32    1
        t              float64   simulated time in seconds
        count          uint32    number of vehicles
        payload_bytes  uint32    count * 24

    payload (columnar, count * 24 bytes):
        id[count]      int32
        lon[count]     float64
        lat[count]     float64
        speed[count]   float32
"""

import struct

import numpy as np

FRAME_MAGIC = b"LPSV"
FRAME_VERSION = 1
# magic(4) | version(u32) | t(f64) | count(u32) | payload_bytes(u32)
FRAME_HEADER = struct.Struct("<4sIdII")
# per vehicle: id(i32) | lon(f64) | lat(f64) | speed(f32)
VEHICLE_BYTES = 4 + 8 + 8 + 4


class RawFrameScanner:
    """Incremental scanner that splits a stream into raw .lpf frame bytes."""

    def __init__(self):
        self._buf = bytearray()

    def reset(self):
        self._buf.clear()

    def feed(self, chunk):
        """Feed bytes; return [(t, raw_frame_bytes), ...] for complete frames."""
        self._buf.extend(chunk)
        frames = []
        start = 0
        while len(self._buf) - start >= FRAME_HEADER.size:
            magic, version, t, count, payload_bytes = FRAME_HEADER.unpack_from(
                self._buf, start
            )
            if (
                magic != FRAME_MAGIC
                or version != FRAME_VERSION
                or payload_bytes != count * VEHICLE_BYTES
            ):
                start += 1
                continue
            need = FRAME_HEADER.size + payload_bytes
            if len(self._buf) - start < need:
                break
            frames.append((t, bytes(self._buf[start : start + need])))
            start += need
        if start:
            del self._buf[:start]
        return frames


class FrameDecoder:
    """Incremental decoder for concatenated frames from a byte stream."""

    def __init__(self):
        self._buf = bytearray()

    def reset(self):
        self._buf.clear()

    def feed(self, chunk):
        """Feed bytes; return any complete frames decoded so far."""
        self._buf.extend(chunk)
        frames = []
        while len(self._buf) >= FRAME_HEADER.size:
            magic, version, t, count, payload_bytes = FRAME_HEADER.unpack_from(
                self._buf, 0
            )
            if (
                magic != FRAME_MAGIC
                or version != FRAME_VERSION
                or payload_bytes != count * VEHICLE_BYTES
            ):
                # resync: drop one byte and retry
                del self._buf[0]
                continue
            need = FRAME_HEADER.size + payload_bytes
            if len(self._buf) < need:
                break
            if count == 0:
                frames.append({"t": t, "v": []})
            else:
                payload = bytes(self._buf[FRAME_HEADER.size : need])
                off = 0
                ids = np.frombuffer(payload, "<i4", count, off)
                off += 4 * count
                lons = np.frombuffer(payload, "<f8", count, off)
                off += 8 * count
                lats = np.frombuffer(payload, "<f8", count, off)
                off += 8 * count
                speeds = np.frombuffer(payload, "<f4", count, off)
                frames.append(
                    {
                        "t": t,
                        "v": list(
                            zip(
                                ids.tolist(),
                                np.round(lons, 6).tolist(),
                                np.round(lats, 6).tolist(),
                                np.round(speeds, 1).tolist(),
                            )
                        ),
                    }
                )
            del self._buf[:need]
        return frames
