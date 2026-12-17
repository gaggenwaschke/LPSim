from __future__ import annotations

import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "viz"))

import live_server


def test_live_page_query_params_are_ignored_for_routing() -> None:
    live_server.LiveHandler.broker = None
    live_server.LiveHandler.network_geojson = {
        "type": "FeatureCollection",
        "features": [],
    }
    server = ThreadingHTTPServer(("127.0.0.1", 0), live_server.LiveHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/?maxFps=15") as response:
            html = response.read().decode()
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/network?x=1"
        ) as response:
            network = response.read().decode()

        assert "LPSim Live" in html
        assert "parseMaxFps" in html
        assert network == '{"type": "FeatureCollection", "features": []}'
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
