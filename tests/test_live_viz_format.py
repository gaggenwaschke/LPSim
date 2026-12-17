import struct
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "viz"))

from frame_format import (
    FRAME_HEADER,
    FRAME_MAGIC,
    FRAME_VERSION,
    FRAME_VERSION_SEGMENTS,
    FRAME_VERSION_VEHICLES,
    SEGMENT_BYTES,
    VEHICLE_BYTES,
    FrameDecoder,
    RawFrameScanner,
)

# Golden frame shared with tests/test_live_viz.cpp: two vehicles at t=18010.0.
GOLDEN_FRAME = bytes.fromhex(
    "4c50535601000000000000008096d14002000000300000002a00000007000000"
    "0000000000a05ec00000000000205ec00000000000a042400000000000004340"
    "0000b04000004841"
)
GOLDEN_EMPTY = bytes.fromhex("4c50535601000000000000000099d1400000000000000000")
# Golden segment frame shared with tests/test_live_viz.cpp: two occupied
# segments at t=18010.0 (ids 100/200, average speeds 8.0/12.5 m/s), five active
# agents, and a 0.5 s simulation timestep.
GOLDEN_SEGMENT_FRAME = bytes.fromhex(
    "4c50535604000000000000008096d1400200000018000000050000000000003f"
    "64000000c80000000000004100004841"
)
GOLDEN_SEGMENT_EMPTY = bytes.fromhex(
    "4c50535604000000000000000099d1400000000008000000000000000000003f"
)


def encode_frame(t, ids, lons, lats, speeds):
    count = len(ids)
    assert len(lons) == len(lats) == len(speeds) == count
    header = FRAME_HEADER.pack(
        FRAME_MAGIC, FRAME_VERSION_VEHICLES, t, count, count * VEHICLE_BYTES
    )
    if count == 0:
        return header
    payload = (
        struct.pack(f"<{count}i", *ids)
        + struct.pack(f"<{count}d", *lons)
        + struct.pack(f"<{count}d", *lats)
        + struct.pack(f"<{count}f", *speeds)
    )
    return header + payload


def encode_segment_frame(t, edge_ids, speeds, active_agents, timestep):
    count = len(edge_ids)
    assert len(speeds) == count
    header = FRAME_HEADER.pack(
        FRAME_MAGIC,
        FRAME_VERSION_SEGMENTS,
        t,
        count,
        8 + count * SEGMENT_BYTES,
    )
    payload = struct.pack("<If", active_agents, timestep)
    if count > 0:
        payload += struct.pack(f"<{count}I", *edge_ids)
        payload += struct.pack(f"<{count}f", *speeds)
    return header + payload


def test_header_constants():
    assert FRAME_MAGIC == b"LPSV"
    assert FRAME_VERSION == 4
    assert FRAME_VERSION_SEGMENTS == 4
    assert FRAME_VERSION_VEHICLES == 1
    assert FRAME_HEADER.size == 24
    assert VEHICLE_BYTES == 24
    assert SEGMENT_BYTES == 8


def test_encode_matches_golden_frame():
    assert (
        encode_frame(
            18010.0,
            [42, 7],
            [-122.5, -120.5],
            [37.25, 38.0],
            [5.5, 12.5],
        )
        == GOLDEN_FRAME
    )
    assert encode_frame(18020.0, [], [], [], []) == GOLDEN_EMPTY


def test_decode_golden_frame():
    decoder = FrameDecoder()
    frames = decoder.feed(GOLDEN_FRAME)
    assert frames == [
        {
            "t": 18010.0,
            "v": [
                (42, -122.5, 37.25, 5.5),
                (7, -120.5, 38.0, 12.5),
            ],
        }
    ]


def test_encode_decode_roundtrip_precision():
    ids = [0, -1, 2**31 - 1, -(2**31)]
    lons = [-122.4194155, 0.0, 180.0, -180.0]
    lats = [37.7749295, -90.0, 45.123456789, 37.0]
    speeds = [0.0, 1.23456, 33.333332, 120.5]
    raw = encode_frame(12345.5, ids, lons, lats, speeds)
    frames = FrameDecoder().feed(raw)
    assert len(frames) == 1
    assert frames[0]["t"] == 12345.5
    got_ids = [v[0] for v in frames[0]["v"]]
    got_lons = [v[1] for v in frames[0]["v"]]
    got_lats = [v[2] for v in frames[0]["v"]]
    got_speeds = [v[3] for v in frames[0]["v"]]
    assert got_ids == ids
    assert got_lons == np.round(lons, 6).tolist()
    assert got_lats == np.round(lats, 6).tolist()
    assert got_speeds == np.round(np.asarray(speeds, dtype=np.float32), 1).tolist()


def test_decode_empty_frame():
    frames = FrameDecoder().feed(GOLDEN_EMPTY)
    assert frames == [{"t": 18020.0, "v": []}]


def test_stream_splits_at_every_boundary():
    stream = GOLDEN_FRAME + GOLDEN_EMPTY + GOLDEN_FRAME
    for split in range(len(stream) + 1):
        decoder = FrameDecoder()
        frames = decoder.feed(stream[:split]) + decoder.feed(stream[split:])
        assert [f["t"] for f in frames] == [18010.0, 18020.0, 18010.0]
        assert frames[0]["v"] == frames[2]["v"]


def test_byte_by_byte_feed():
    stream = GOLDEN_FRAME + GOLDEN_EMPTY
    decoder = FrameDecoder()
    frames = []
    for i in range(len(stream)):
        frames.extend(decoder.feed(stream[i : i + 1]))
    assert [f["t"] for f in frames] == [18010.0, 18020.0]


def test_partial_frame_is_buffered_until_complete():
    decoder = FrameDecoder()
    assert decoder.feed(GOLDEN_FRAME[:-1]) == []
    assert decoder.feed(GOLDEN_FRAME[-1:]) == [
        {"t": 18010.0, "v": [(42, -122.5, 37.25, 5.5), (7, -120.5, 38.0, 12.5)]}
    ]


def test_resync_skips_leading_garbage():
    decoder = FrameDecoder()
    frames = decoder.feed(b"\x00garbage-before-magic" + GOLDEN_FRAME)
    assert len(frames) == 1
    assert frames[0]["t"] == 18010.0


def test_resync_rejects_bad_version_and_payload_size():
    bad_version = bytearray(GOLDEN_FRAME)
    struct.pack_into("<I", bad_version, 4, 2)
    bad_payload = bytearray(GOLDEN_FRAME)
    struct.pack_into("<I", bad_payload, 20, 23)
    decoder = FrameDecoder()
    frames = decoder.feed(bytes(bad_version) + bytes(bad_payload) + GOLDEN_FRAME)
    assert len(frames) == 1
    assert frames[0]["t"] == 18010.0
    assert frames[0]["v"][0][0] == 42


def test_reset_discards_partial_bytes():
    decoder = FrameDecoder()
    assert decoder.feed(GOLDEN_FRAME[:30]) == []
    decoder.reset()
    assert decoder.feed(GOLDEN_FRAME) == [
        {"t": 18010.0, "v": [(42, -122.5, 37.25, 5.5), (7, -120.5, 38.0, 12.5)]}
    ]


def test_raw_scanner_returns_complete_frames_without_decoding_payload():
    scanner = RawFrameScanner()
    frames = scanner.feed(GOLDEN_FRAME + GOLDEN_EMPTY)
    assert frames == [(18010.0, GOLDEN_FRAME), (18020.0, GOLDEN_EMPTY)]


def test_raw_scanner_splits_at_every_boundary():
    stream = GOLDEN_FRAME + GOLDEN_EMPTY + GOLDEN_FRAME
    for split in range(len(stream) + 1):
        scanner = RawFrameScanner()
        frames = scanner.feed(stream[:split]) + scanner.feed(stream[split:])
        assert [t for t, _ in frames] == [18010.0, 18020.0, 18010.0]
        assert frames[0][1] == GOLDEN_FRAME
        assert frames[1][1] == GOLDEN_EMPTY
        assert frames[2][1] == GOLDEN_FRAME


def test_raw_scanner_resyncs_and_buffers_partial_frames():
    scanner = RawFrameScanner()
    assert scanner.feed(b"\x00garbage" + GOLDEN_FRAME[:-1]) == []
    frames = scanner.feed(GOLDEN_FRAME[-1:])
    assert frames == [(18010.0, GOLDEN_FRAME)]


@pytest.mark.parametrize("count", [0, 1, 5])
def test_roundtrip_counts(count):
    ids = list(range(count))
    lons = [-122.0 - i for i in range(count)]
    lats = [37.0 + i for i in range(count)]
    speeds = [float(i) for i in range(count)]
    frames = FrameDecoder().feed(encode_frame(1.0, ids, lons, lats, speeds))
    assert len(frames) == 1
    assert len(frames[0]["v"]) == count


def test_encode_segment_matches_golden_frame():
    assert (
        encode_segment_frame(18010.0, [100, 200], [8.0, 12.5], 5, 0.5)
        == GOLDEN_SEGMENT_FRAME
    )
    assert encode_segment_frame(18020.0, [], [], 0, 0.5) == GOLDEN_SEGMENT_EMPTY


def test_decode_segment_golden_frame():
    frames = FrameDecoder().feed(GOLDEN_SEGMENT_FRAME)
    assert frames == [
        {
            "t": 18010.0,
            "active_agents": 5,
            "timestep": 0.5,
            "segments": [(100, 8.0), (200, 12.5)],
        }
    ]


def test_decode_segment_empty_frame():
    assert FrameDecoder().feed(GOLDEN_SEGMENT_EMPTY) == [
        {"t": 18020.0, "active_agents": 0, "timestep": 0.5, "segments": []}
    ]


def test_segment_roundtrip_and_stream_boundaries():
    stream = GOLDEN_SEGMENT_FRAME + GOLDEN_SEGMENT_EMPTY + GOLDEN_SEGMENT_FRAME
    for split in range(len(stream) + 1):
        decoder = FrameDecoder()
        frames = decoder.feed(stream[:split]) + decoder.feed(stream[split:])
        assert [f["t"] for f in frames] == [18010.0, 18020.0, 18010.0]
        assert frames[0]["segments"] == frames[2]["segments"]
        assert frames[0]["active_agents"] == frames[2]["active_agents"]
        assert frames[0]["timestep"] == frames[2]["timestep"]


def test_raw_scanner_accepts_segment_frames():
    scanner = RawFrameScanner()
    frames = scanner.feed(GOLDEN_SEGMENT_FRAME + GOLDEN_SEGMENT_EMPTY)
    assert frames == [
        (18010.0, GOLDEN_SEGMENT_FRAME),
        (18020.0, GOLDEN_SEGMENT_EMPTY),
    ]
