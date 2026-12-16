"""Wire format for the LPSim live visualization frame stream (.lpf).

The stream is a concatenation of little-endian frames.

Header (24 bytes, all versions):
    magic          char[4]   b"LPSV"
    version        uint32    1 = per-vehicle, 2 = per-segment
    t              float64   simulated time in seconds
    count          uint32    number of records
    payload_bytes  uint32    byte length of the payload

Version 2 payload (current, per occupied road segment, count * 8 bytes):
    edge_id[count]  uint32   network edges.csv uniqueid
    speed[count]    float32  average vehicle speed on the segment (m/s)
    Empty segments are omitted and rendered by the client at speed 0.

Version 1 payload (legacy, per vehicle, count * 24 bytes):
    id[count]       int32
    lon[count]      float64
    lat[count]      float64
    speed[count]    float32
"""

import struct

import numpy as np

FRAME_MAGIC = b"LPSV"
FRAME_VERSION_VEHICLES = 1
FRAME_VERSION_SEGMENTS = 2
FRAME_VERSION = FRAME_VERSION_SEGMENTS
# magic(4) | version(u32) | t(f64) | count(u32) | payload_bytes(u32)
FRAME_HEADER = struct.Struct("<4sIdII")
# legacy per vehicle: id(i32) | lon(f64) | lat(f64) | speed(f32)
VEHICLE_BYTES = 4 + 8 + 8 + 4
# per occupied segment: edge_id(u32) | speed(f32)
SEGMENT_BYTES = 4 + 4


def expected_payload_bytes(version, count):
    if version == FRAME_VERSION_VEHICLES:
        return count * VEHICLE_BYTES
    if version == FRAME_VERSION_SEGMENTS:
        return count * SEGMENT_BYTES
    return None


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
            expected = expected_payload_bytes(version, count)
            if magic != FRAME_MAGIC or expected is None or payload_bytes != expected:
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
            expected = expected_payload_bytes(version, count)
            if magic != FRAME_MAGIC or expected is None or payload_bytes != expected:
                # resync: drop one byte and retry
                del self._buf[0]
                continue
            need = FRAME_HEADER.size + payload_bytes
            if len(self._buf) < need:
                break
            if count == 0:
                key = "v" if version == FRAME_VERSION_VEHICLES else "segments"
                frames.append({"t": t, key: []})
            else:
                payload = bytes(self._buf[FRAME_HEADER.size : need])
                off = 0
                if version == FRAME_VERSION_SEGMENTS:
                    edge_ids = np.frombuffer(payload, "<u4", count, off)
                    off += 4 * count
                    speeds = np.frombuffer(payload, "<f4", count, off)
                    frames.append(
                        {
                            "t": t,
                            "segments": list(
                                zip(
                                    edge_ids.tolist(),
                                    np.round(speeds, 3).tolist(),
                                )
                            ),
                        }
                    )
                else:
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
