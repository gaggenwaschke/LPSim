"""Wire format for the LPSim live visualization frame stream (.lpf).

The stream is a concatenation of little-endian frames.

Header (24 bytes, all versions):
    magic          char[4]   b"LPSV"
    version        uint32    1 = per-vehicle, 2 = legacy per-segment,
                              3 = per-segment with active agents,
                              4 = per-segment with agents and timestep
    t              float64   simulated time in seconds
    count          uint32    number of segment records
    payload_bytes  uint32    byte length of the payload

Version 4 payload (current, 8 + count * 8 bytes):
    active_agents   uint32   number of active simulated agents
    time_step       float32  simulation timestep in seconds
    edge_id[count]  uint32   network edges.csv uniqueid
    speed[count]    float32  average vehicle speed on the segment (m/s)
    Empty segments are omitted and rendered by the client at speed 0.

Version 3 payload (legacy, 4 + count * 8 bytes):
    active_agents   uint32
    edge_id[count]  uint32
    speed[count]    float32

Version 2 payload (legacy, per occupied road segment, count * 8 bytes):
    edge_id[count]  uint32
    speed[count]    float32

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
FRAME_VERSION_SEGMENTS = 4
FRAME_VERSION_SEGMENTS_AGENTS = 3
FRAME_VERSION_SEGMENTS_LEGACY = 2
FRAME_VERSION = FRAME_VERSION_SEGMENTS
# magic(4) | version(u32) | t(f64) | count(u32) | payload_bytes(u32)
FRAME_HEADER = struct.Struct("<4sIdII")
# legacy per vehicle: id(i32) | lon(f64) | lat(f64) | speed(f32)
VEHICLE_BYTES = 4 + 8 + 8 + 4
# per occupied segment: edge_id(u32) | speed(f32)
SEGMENT_BYTES = 4 + 4
AGENT_HEADER_BYTES = 4
TIMESTEP_BYTES = 4


def expected_payload_bytes(version, count):
    if version == FRAME_VERSION_VEHICLES:
        return count * VEHICLE_BYTES
    if version == FRAME_VERSION_SEGMENTS_LEGACY:
        return count * SEGMENT_BYTES
    if version == FRAME_VERSION_SEGMENTS_AGENTS:
        return AGENT_HEADER_BYTES + count * SEGMENT_BYTES
    if version == FRAME_VERSION_SEGMENTS:
        return AGENT_HEADER_BYTES + TIMESTEP_BYTES + count * SEGMENT_BYTES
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
            if version == FRAME_VERSION_VEHICLES:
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
            else:
                payload = bytes(self._buf[FRAME_HEADER.size : need])
                off = 0
                active_agents = None
                timestep = None
                if version in (FRAME_VERSION_SEGMENTS_AGENTS, FRAME_VERSION_SEGMENTS):
                    active_agents = struct.unpack_from("<I", payload, off)[0]
                    off += AGENT_HEADER_BYTES
                if version == FRAME_VERSION_SEGMENTS:
                    timestep = struct.unpack_from("<f", payload, off)[0]
                    off += TIMESTEP_BYTES
                edge_ids = np.frombuffer(payload, "<u4", count, off)
                off += 4 * count
                speeds = np.frombuffer(payload, "<f4", count, off)
                frame = {
                    "t": t,
                    "segments": list(
                        zip(
                            edge_ids.tolist(),
                            np.round(speeds, 3).tolist(),
                        )
                    ),
                }
                if active_agents is not None:
                    frame["active_agents"] = active_agents
                if timestep is not None:
                    frame["timestep"] = timestep
                frames.append(frame)
            del self._buf[:need]
        return frames
