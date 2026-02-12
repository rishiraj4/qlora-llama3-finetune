"""Parse outputs/loss_log.txt (raw trainer dicts) and merge into local_run.md."""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "outputs" / "loss_log.txt"
RESULTS = ROOT / "outputs" / "local_results.json"
REPORT = ROOT / "outputs" / "local_run.md"


def parse_log() -> list[dict]:
    out = []
    for i, line in enumerate(LOG.read_text().splitlines(), 1):
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            d = ast.literal_eval(line)
        except Exception:
            continue
        if "loss" not in d:
            continue
        out.append({"step": i * 10, "loss": d["loss"], "epoch": d.get("epoch")})
    return out


def main() -> int:
    loss = parse_log()
    if not loss:
        print("no loss entries found", file=sys.stderr)
        return 1

    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    results["loss_log"] = loss
    RESULTS.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    report = REPORT.read_text(encoding="utf-8")
    first, last = loss[0]["loss"], loss[-1]["loss"]
    pct = (first - last) / first * 100

    summary_block = (
        f"- Loss: **{first:.4f} → {last:.4f}** "
        f"({pct:.1f}% reduction over {loss[-1]['step']} logged steps)\n\n"
    )
    curve = ["## Loss curve", "", "| step | loss |", "|---|---|"]
    for e in loss:
        curve.append(f"| {e['step']} | {e['loss']:.4f} |")
    curve.append("")

    marker = "## Before / after generations"
    insert = summary_block + "\n".join(curve) + "\n\n"
    report = report.replace(marker, insert + marker, 1)
    REPORT.write_text(report, encoding="utf-8")
    print("merged loss curve into report")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
