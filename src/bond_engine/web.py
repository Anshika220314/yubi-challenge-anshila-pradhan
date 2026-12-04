"""Zero-dependency interactive web UI for the Bond Pricing Engine."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from bond_engine.calendar import HolidayCalendar
from bond_engine.elasticity import estimate_price_elasticity
from bond_engine.io import (
    load_bond_term_sheets,
    load_demand_samples,
    load_holiday_calendar,
    load_yield_curve,
    parse_bond_dict,
)
from bond_engine.models import ValidationError
from bond_engine.pricing import price_from_curve, price_from_yield, yield_to_maturity
from bond_engine.schedule import generate_schedule

_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Yubi High-Precision Bond Pricing Engine</title>
  <style>
    :root { --bg:#0b1020; --card:#131b31; --border:#253256; --text:#e8eefc; --muted:#9fb0d6; --accent:#4ea1ff; --good:#3ddc97; --bad:#ff6b6b; }
    * { box-sizing: border-box; }
    body { margin:0; font-family: system-ui, -apple-system, sans-serif; background:var(--bg); color:var(--text); line-height:1.45; }
    header { padding:20px 28px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; }
    h1 { margin:0; font-size:20px; }
    .sub { color:var(--muted); font-size:13px; }
    main { max-width:1180px; margin:24px auto; padding:0 20px; display:grid; grid-template-columns:360px 1fr; gap:20px; }
    @media (max-width:900px) { main { grid-template-columns:1fr; } }
    .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:18px; }
    h2 { margin:0 0 12px; font-size:15px; color:var(--accent); text-transform:uppercase; letter-spacing:0.04em; }
    label { display:block; font-size:12px; color:var(--muted); margin-top:10px; margin-bottom:4px; }
    input, select { width:100%; padding:8px 10px; border-radius:6px; border:1px solid var(--border); background:#0d1426; color:var(--text); font-size:13px; }
    .row { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
    button { margin-top:14px; width:100%; padding:10px; border:none; border-radius:6px; background:var(--accent); color:#041126; font-weight:700; cursor:pointer; }
    button:hover { opacity:0.92; }
    .metrics { display:grid; grid-template-columns:repeat(auto-fit,minmax(135px,1fr)); gap:10px; margin-bottom:16px; }
    .metric { background:#0d1426; border:1px solid var(--border); border-radius:8px; padding:10px; }
    .metric .k { font-size:11px; color:var(--muted); }
    .metric .v { font-size:17px; font-weight:700; margin-top:3px; }
    table { width:100%; border-collapse:collapse; font-size:12.5px; }
    th, td { padding:7px 8px; border-bottom:1px solid var(--border); text-align:right; }
    th:first-child, td:first-child { text-align:left; }
    th { color:var(--muted); font-weight:600; }
    .err { color:var(--bad); font-size:13px; margin-top:8px; display:none; }
    .pill { display:inline-block; padding:3px 9px; border-radius:999px; background:#152847; color:var(--good); font-size:12px; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>High-Precision Bond Pricing Engine</h1>
      <div class="sub">Yubi Engineering Campus Challenge &bull; Problem 1 &bull; Deterministic Valuation, Risk &amp; Elasticity</div>
    </div>
    <span class="pill" id="statusPill">Engine Ready</span>
  </header>
  <main>
    <section class="card">
      <h2>Bond Parameters</h2>
      <label>Load Sample Preset</label>
      <select id="presetSelect"></select>
      <label>Bond ID</label>
      <input id="bond_id" value="IN_GSEC_2031" />
      <div class="row">
        <div><label>Face Value</label><input id="face_value" type="number" step="any" value="100" /></div>
        <div><label>Coupon Rate (dec)</label><input id="coupon_rate" type="number" step="any" value="0.0718" /></div>
      </div>
      <div class="row">
        <div><label>Issue Date</label><input id="issue_date" type="date" value="2024-06-15" /></div>
        <div><label>Maturity Date</label><input id="maturity_date" type="date" value="2031-06-15" /></div>
      </div>
      <div class="row">
        <div><label>Frequency</label>
          <select id="frequency">
            <option value="ANNUAL">ANNUAL</option>
            <option value="SEMIANNUAL" selected>SEMIANNUAL</option>
            <option value="QUARTERLY">QUARTERLY</option>
            <option value="MONTHLY">MONTHLY</option>
            <option value="ZERO">ZERO</option>
          </select>
        </div>
        <div><label>Day Count</label>
          <select id="day_count">
            <option value="Act/Act ICMA" selected>Act/Act ICMA</option>
            <option value="30/360">30/360</option>
            <option value="Act/365F">Act/365F</option>
          </select>
        </div>
      </div>
      <div class="row">
        <div><label>Business Day Rule</label>
          <select id="business_day_convention">
            <option value="MODIFIED_FOLLOWING" selected>MODIFIED_FOLLOWING</option>
            <option value="FOLLOWING">FOLLOWING</option>
            <option value="PRECEDING">PRECEDING</option>
            <option value="MODIFIED_PRECEDING">MODIFIED_PRECEDING</option>
            <option value="UNADJUSTED">UNADJUSTED</option>
          </select>
        </div>
        <div><label>Stub Rule</label>
          <select id="stub_convention">
            <option value="SHORT_FRONT" selected>SHORT_FRONT</option>
            <option value="LONG_FRONT">LONG_FRONT</option>
            <option value="SHORT_BACK">SHORT_BACK</option>
            <option value="LONG_BACK">LONG_BACK</option>
          </select>
        </div>
      </div>
      <div class="row">
        <div><label>Settlement Date</label><input id="settlement_date" type="date" value="2026-06-15" /></div>
        <div><label>Pricing Mode</label>
          <select id="pricing_mode">
            <option value="curve" selected>Sample Zero Curve</option>
            <option value="yield">Explicit YTM</option>
            <option value="ytm_from_clean">Solve YTM from Clean</option>
          </select>
        </div>
      </div>
      <div class="row">
        <div><label>Input YTM (dec) / Clean Price</label><input id="input_value" type="number" step="any" value="0.0725" /></div>
        <div><label>End of Month</label>
          <select id="end_of_month"><option value="false" selected>false</option><option value="true">true</option></select>
        </div>
      </div>
      <button onclick="runPrice()">Calculate Price &amp; Risk</button>
      <div class="err" id="errBox"></div>
    </section>

    <div style="display:flex; flex-direction:column; gap:20px;">
      <section class="card">
        <h2>Valuation &amp; Risk Sensitivities</h2>
        <div class="metrics" id="metricsGrid"></div>
        <div class="sub" id="elasticityLine"></div>
      </section>
      <section class="card">
        <h2>Cash-Flow Schedule</h2>
        <div style="max-height:360px; overflow:auto;">
          <table>
            <thead>
              <tr><th>#</th><th>Accrual Start</th><th>Accrual End</th><th>Pay Date</th><th>Coupon</th><th>Principal</th><th>Total</th><th>Stub</th></tr>
            </thead>
            <tbody id="schedBody"></tbody>
          </table>
        </div>
      </section>
    </div>
  </main>
  <script>
    let presets = [];
    async function init() {
      const resp = await fetch('/api/sample');
      const data = await resp.json();
      presets = data.bonds;
      const sel = document.getElementById('presetSelect');
      presets.forEach((b, idx) => {
        const opt = document.createElement('option');
        opt.value = idx;
        opt.textContent = b.bond_id + ' (' + b.day_count + ', ' + b.frequency + ')';
        sel.appendChild(opt);
      });
      sel.onchange = () => loadPreset(presets[sel.value]);
      if (data.elasticity) {
        const e = data.elasticity;
        document.getElementById('elasticityLine').textContent =
          `Sample Demand Elasticity: ${e.elasticity.toFixed(4)} | 95% Student-t CI: [${e.ci_lower.toFixed(4)}, ${e.ci_upper.toFixed(4)}] | R^2 = ${e.r_squared.toFixed(4)} (n=${e.n_observations})`;
      }
      loadPreset(presets[0]);
    }
    function loadPreset(b) {
      for (const k of ['bond_id','face_value','coupon_rate','issue_date','maturity_date','frequency','day_count','business_day_convention','stub_convention']) {
        if (b[k] !== undefined) document.getElementById(k).value = b[k];
      }
      document.getElementById('end_of_month').value = b.end_of_month ? 'true' : 'false';
      runPrice();
    }
    async function runPrice() {
      const errBox = document.getElementById('errBox');
      errBox.style.display = 'none';
      const payload = {
        bond: {
          bond_id: document.getElementById('bond_id').value,
          face_value: parseFloat(document.getElementById('face_value').value),
          coupon_rate: parseFloat(document.getElementById('coupon_rate').value),
          issue_date: document.getElementById('issue_date').value,
          maturity_date: document.getElementById('maturity_date').value,
          frequency: document.getElementById('frequency').value,
          day_count: document.getElementById('day_count').value,
          business_day_convention: document.getElementById('business_day_convention').value,
          stub_convention: document.getElementById('stub_convention').value,
          end_of_month: document.getElementById('end_of_month').value === 'true',
        },
        settlement_date: document.getElementById('settlement_date').value,
        mode: document.getElementById('pricing_mode').value,
        value: parseFloat(document.getElementById('input_value').value),
      };
      const resp = await fetch('/api/price', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload) });
      const data = await resp.json();
      if (!resp.ok) {
        errBox.textContent = data.error || 'Request failed';
        errBox.style.display = 'block';
        return;
      }
      const r = data.result;
      const cards = [
        ['Dirty Price', r.dirty_price.toFixed(5)],
        ['Clean Price', r.clean_price.toFixed(5)],
        ['Accrued Interest', r.accrued_interest.toFixed(5)],
        ['YTM (%)', r.ytm !== null ? (r.ytm * 100).toFixed(4) + '%' : 'n/a'],
        ['Mod Duration', r.modified_duration !== null ? r.modified_duration.toFixed(4) : 'n/a'],
        ['Convexity', r.convexity !== null ? r.convexity.toFixed(4) : 'n/a'],
        ['DV01', r.dv01 !== null ? r.dv01.toFixed(5) : 'n/a'],
      ];
      document.getElementById('metricsGrid').innerHTML = cards.map(([k, v]) => `<div class="metric"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
      document.getElementById('schedBody').innerHTML = data.schedule.map(cf =>
        `<tr><td>${cf.period_index}</td><td>${cf.accrual_start}</td><td>${cf.accrual_end}</td><td>${cf.payment_date}</td><td>${cf.coupon_amount.toFixed(4)}</td><td>${cf.principal_amount.toFixed(2)}</td><td>${cf.total_amount.toFixed(4)}</td><td>${cf.is_stub ? 'Yes' : 'No'}</td></tr>`
      ).join('');
    }
    init();
  </script>
</body>
</html>
"""


def handle_price_request(payload: dict[str, Any], data_dir: Path) -> dict[str, Any]:
    """Process a JSON pricing request and return valuation, risk, and schedule."""
    bond_raw = payload.get("bond")
    if not isinstance(bond_raw, dict):
        raise ValidationError("Request payload must contain a 'bond' object.")
    bond = parse_bond_dict(bond_raw, context="ui.bond")

    settle_raw = payload.get("settlement_date")
    if not isinstance(settle_raw, str):
        raise ValidationError("Request payload must contain ISO 'settlement_date'.")
    try:
        settlement = date.fromisoformat(settle_raw)
    except ValueError as exc:
        raise ValidationError(f"Invalid settlement_date '{settle_raw}'.") from exc

    cal_path = data_dir / "sample_holidays.json"
    cal = load_holiday_calendar(cal_path) if cal_path.exists() else HolidayCalendar()

    mode = str(payload.get("mode", "curve"))
    if mode == "curve":
        curve = load_yield_curve(data_dir / "sample_yield_curve.json", anchor_date=settlement)
        res = price_from_curve(bond, curve, settlement, calendar=cal)
    elif mode == "yield":
        val = float(payload["value"])
        res = price_from_yield(bond, val, settlement, calendar=cal)
    elif mode == "ytm_from_clean":
        val = float(payload["value"])
        solved = yield_to_maturity(bond, val, settlement, calendar=cal, is_clean=True)
        res = price_from_yield(bond, solved, settlement, calendar=cal)
    else:
        raise ValidationError(f"Unsupported pricing mode '{mode}'.")

    sched = generate_schedule(bond, cal)
    res_dict = asdict(res)
    res_dict["settlement_date"] = res.settlement_date.isoformat()

    sched_list = [
        {
            "period_index": cf.period_index,
            "accrual_start": cf.accrual_start.isoformat(),
            "accrual_end": cf.accrual_end.isoformat(),
            "payment_date": cf.payment_date.isoformat(),
            "coupon_amount": cf.coupon_amount,
            "principal_amount": cf.principal_amount,
            "total_amount": cf.total_amount,
            "is_stub": cf.is_stub,
        }
        for cf in sched
    ]
    return {"result": res_dict, "schedule": sched_list}


def load_sample_payload(data_dir: Path) -> dict[str, Any]:
    """Load sample bonds and elasticity summary for UI initialization."""
    bonds_raw = json.loads((data_dir / "sample_bonds.json").read_text(encoding="utf-8"))
    bonds = bonds_raw["bonds"] if isinstance(bonds_raw, dict) and "bonds" in bonds_raw else bonds_raw
    _ = load_bond_term_sheets(data_dir / "sample_bonds.json")
    prices, quantities, _ = load_demand_samples(data_dir / "sample_demand.csv")
    elasticity = asdict(estimate_price_elasticity(prices, quantities, confidence_level=0.95))
    return {"bonds": bonds, "elasticity": elasticity}


def create_server(host: str, port: int, data_dir: Path) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to `(host, port)` serving the pricing UI."""

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/" or self.path == "/index.html":
                raw = _HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if self.path == "/api/sample":
                try:
                    self._send_json(HTTPStatus.OK, load_sample_payload(data_dir))
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return

            if self.path == "/health":
                self._send_json(HTTPStatus.OK, {"status": "ok"})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/api/price":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length)
                payload = json.loads(raw_body.decode("utf-8"))
                response = handle_price_request(payload, data_dir)
                self._send_json(HTTPStatus.OK, response)
            except (ValidationError, ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    return ThreadingHTTPServer((host, port), Handler)


def serve_ui(host: str = "127.0.0.1", port: int = 8000, data_dir: Path = Path("data")) -> None:
    """Start the blocking HTTP UI server until interrupted."""
    server = create_server(host, port, data_dir)
    print(f"Bond Pricing UI listening at http://{host}:{port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
