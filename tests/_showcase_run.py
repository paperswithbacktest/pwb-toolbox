"""Run a strategy file once and write what parity compares: the NAV, the orders, the costs.

    python tests/_showcase_run.py <strategy.py> <out.json>

Used by ``test_showcase_parity.py`` in a fresh process per data route, so that no
in-process cache (read memo, Hub snapshots, API access) is shared between them.
"""

import json
import runpy
import sys


def main(strategy_path, out_path):
    namespace = runpy.run_path(strategy_path, run_name="__main__")
    strategy = namespace.get("strategy")
    if strategy is None:
        raise SystemExit("the strategy file left no `strategy` at module level")
    out = {
        "log_data": [
            {"date": str(item.get("date")), "value": repr(float(item.get("value")))}
            for item in getattr(strategy, "log_data", [])
        ],
        "positions": {str(k): repr(float(v)) for k, v in (strategy.get_latest_positions() or {}).items()},
    }
    report = getattr(strategy, "run_report", None)
    if isinstance(report, dict):
        out["run_report"] = json.loads(json.dumps(report, default=repr))
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=0, sort_keys=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
