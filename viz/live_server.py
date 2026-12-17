#!/usr/bin/env python3
"""
LPSim live visualizer bridge: tails the simulator's binary frame dump
and streams raw binary frames to the browser over HTTP.

Usage (while a simulation with LIVE_VIZ=true is running):

    uv run --locked python viz/live_server.py --frames viz_out/live_frames.lpf \
        --network data/networks/sf_bay_area --port 8080 --max-fps 30

Then open http://localhost:8080
"""

import argparse
import json
import os
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from frame_format import RawFrameScanner
from server import load_network_geojson


class FrameBroker:
    """Tails a binary frame file and fans out new raw frames."""

    READ_CHUNK_BYTES = 1024 * 1024

    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.latest_frame = None
        self.latest_t = None
        self.frame_count = 0
        self.cond = threading.Condition()
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self._stop.set()

    def _run(self):
        scanner = RawFrameScanner()
        while not self._stop.is_set():
            try:
                size = os.path.getsize(self.path)
            except OSError:
                time.sleep(0.4)
                continue
            if size < self.offset:
                # file was truncated/rotated — start over
                self.offset = 0
                scanner.reset()
            if size > self.offset:
                with open(self.path, "rb") as f:
                    f.seek(self.offset)
                    chunk = f.read(min(size - self.offset, self.READ_CHUNK_BYTES))
                    self.offset = f.tell()
                for t, frame in scanner.feed(chunk):
                    with self.cond:
                        self.latest_frame = frame
                        self.latest_t = t
                        self.frame_count += 1
                        self.cond.notify_all()
            else:
                # Poll quickly enough to keep up with the simulator's frame
                # rate; the size check is cheap and clients still rate-limit.
                time.sleep(0.02)

    def wait_for_frame(self, after_count, timeout=15.0):
        """Block until frame_count > after_count; return (count, frame)."""
        with self.cond:
            if self.frame_count <= after_count:
                self.cond.wait(timeout)
            return self.frame_count, self.latest_frame


class LiveHandler(SimpleHTTPRequestHandler):
    broker = None
    network_geojson = None
    max_fps = 30.0  # 0 = unlimited
    protocol_version = "HTTP/1.1"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(Path(__file__).parent), **kwargs)

    def log_message(self, fmt, *args):
        pass

    def _send_json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_binary(self, body, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, name, ctype):
        body = (Path(__file__).parent / name).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            return self._send_file("live.html", "text/html")
        if path == "/api/network":
            return self._send_json(self.network_geojson)
        if path == "/api/frame":
            with self.broker.cond:
                frame = self.broker.latest_frame
            if frame is None:
                return self._send_json({"error": "no frames yet"}, status=404)
            return self._send_binary(frame)
        if path == "/api/status":
            with self.broker.cond:
                status = {
                    "frames": self.broker.frame_count,
                    "latest_t": self.broker.latest_t,
                    "file": self.broker.path,
                }
            return self._send_json(status)
        if path == "/api/stream":
            return self._binary_stream()
        return super().do_GET()

    def _write_chunk(self, data):
        self.wfile.write(f"{len(data):X}\r\n".encode("ascii"))
        self.wfile.write(data)
        self.wfile.write(b"\r\n")
        self.wfile.flush()

    def _binary_stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "keep-alive")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        last = 0
        min_interval = 1.0 / self.max_fps if self.max_fps > 0 else 0.0
        next_send = 0.0
        try:
            while True:
                count, frame = self.broker.wait_for_frame(last, timeout=15.0)
                if frame is not None and count > last:
                    if min_interval > 0:
                        delay = next_send - time.monotonic()
                        if delay > 0:
                            time.sleep(delay)
                            with self.broker.cond:
                                count = self.broker.frame_count
                                frame = self.broker.latest_frame
                    if frame is not None:
                        self._write_chunk(frame)
                    last = count
                    if min_interval > 0:
                        next_send = time.monotonic() + min_interval
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True


def main():
    parser = argparse.ArgumentParser(description="LPSim live visualizer bridge")
    parser.add_argument(
        "--frames",
        default="viz_out/live_frames.lpf",
        help="Binary .lpf frame dump written by the simulator",
    )
    parser.add_argument("--network", default="data/networks/sf_bay_area")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--max-fps",
        type=float,
        default=30.0,
        help="Maximum stream updates per second (0 = unlimited; default: 30)",
    )
    args = parser.parse_args()
    if args.max_fps < 0:
        parser.error("--max-fps must be >= 0 (0 = unlimited)")

    print(f"Loading network from {args.network}...")
    geojson = load_network_geojson(args.network)
    print(f"Loaded {len(geojson['features'])} edges")

    broker = FrameBroker(args.frames)
    broker.start()
    print(f"Tailing frames from {args.frames}")

    LiveHandler.broker = broker
    LiveHandler.network_geojson = geojson
    LiveHandler.max_fps = args.max_fps
    server = ThreadingHTTPServer(("0.0.0.0", args.port), LiveHandler)
    print(f"Live visualizer running at http://localhost:{args.port}")
    print("Press Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        broker.stop()
        server.server_close()


if __name__ == "__main__":
    main()
