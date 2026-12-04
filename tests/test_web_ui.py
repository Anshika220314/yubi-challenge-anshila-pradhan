"""Tests for the zero-dependency interactive web UI and JSON API."""

import http.client
import json
import threading
from pathlib import Path

import pytest

from bond_engine.web import create_server, handle_price_request, load_sample_payload

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_web_ui_sample_and_price_handlers() -> None:
    sample = load_sample_payload(DATA_DIR)
    assert len(sample["bonds"]) == 6
    assert sample["elasticity"]["elasticity"] < 0.0

    resp = handle_price_request(
        {
            "bond": sample["bonds"][0],
            "settlement_date": "2026-06-15",
            "mode": "curve",
        },
        DATA_DIR,
    )
    assert resp["result"]["dirty_price"] == pytest.approx(
        resp["result"]["clean_price"] + resp["result"]["accrued_interest"]
    )
    assert len(resp["schedule"]) > 0


def test_web_ui_http_server_round_trip() -> None:
    server = create_server("127.0.0.1", 0, DATA_DIR)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/")
        r_home = conn.getresponse()
        html = r_home.read().decode("utf-8")
        assert r_home.status == 200
        assert "High-Precision Bond Pricing Engine" in html

        conn.request("GET", "/api/sample")
        r_sample = conn.getresponse()
        sample = json.loads(r_sample.read().decode("utf-8"))
        assert r_sample.status == 200
        assert len(sample["bonds"]) == 6

        body = json.dumps(
            {
                "bond": sample["bonds"][0],
                "settlement_date": "2026-06-15",
                "mode": "yield",
                "value": 0.0725,
            }
        )
        conn.request("POST", "/api/price", body=body, headers={"Content-Type": "application/json"})
        r_price = conn.getresponse()
        priced = json.loads(r_price.read().decode("utf-8"))
        assert r_price.status == 200
        assert priced["result"]["ytm"] == pytest.approx(0.0725)

        bad_body = json.dumps({"bond": {}, "settlement_date": "bad-date", "mode": "curve"})
        conn.request("POST", "/api/price", body=bad_body, headers={"Content-Type": "application/json"})
        r_bad = conn.getresponse()
        _ = r_bad.read()
        assert r_bad.status == 400
        conn.close()
    finally:
        server.shutdown()
        server.server_close()
