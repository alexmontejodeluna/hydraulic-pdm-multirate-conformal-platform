"""CLI `hydro-ops`: run-all, verify-saved, score, serve."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hydraulic_pdm_ai.api.app import score_cycle_payload
from hydraulic_pdm_ai.pipeline import run_all, verify_saved_artifacts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hydro-ops", description="Hydraulic Multi-Rate PdM & Online Conformal CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run-all")
    sub.add_parser("verify-saved")
    p_sc = sub.add_parser("score")
    p_sc.add_argument("json_path", type=str)
    p_sv = sub.add_parser("serve")
    p_sv.add_argument("--host", default="127.0.0.1")
    p_sv.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    if args.cmd == "run-all":
        m = run_all()
        print(json.dumps({"status": "ok", "n_cycles": m["warehouse"]["n_cycles"], "total_samples": m["warehouse"]["total_samples"], "ledger_rows": m["audit_ledger"]["row_count"]}, indent=2))
        return 0
    if args.cmd == "verify-saved":
        res = verify_saved_artifacts()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.cmd == "score":
        payload = json.loads(Path(args.json_path).read_text(encoding="utf-8"))
        print(json.dumps(score_cycle_payload(payload), indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "serve":
        import uvicorn
        uvicorn.run("hydraulic_pdm_ai.api.app:app", host=args.host, port=args.port, reload=False)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
