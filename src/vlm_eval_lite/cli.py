from __future__ import annotations

import argparse
import json
from pathlib import Path

from .runner import run_eval


def run_cmd(args: argparse.Namespace) -> int:
    report = run_eval(
        dataset_path=Path(args.dataset),
        pred_path=Path(args.predictions),
        report_path=Path(args.report),
        leaderboard_path=Path(args.leaderboard),
    )
    print(json.dumps(report["aggregate"], ensure_ascii=False, indent=2))
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Lightweight VLM evaluation runner")
    sp = p.add_subparsers(dest="command", required=True)

    run = sp.add_parser("run", help="Run evaluation in replay mode")
    run.add_argument("--dataset", required=True, help="Ground truth JSONL")
    run.add_argument("--predictions", required=True, help="Prediction JSONL")
    run.add_argument("--report", required=True, help="Output report JSON")
    run.add_argument("--leaderboard", required=True, help="Output leaderboard Markdown")
    run.set_defaults(func=run_cmd)

    return p


def main() -> int:
    args = parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
