from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .metrics import exact_match, token_f1


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def dump_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_leaderboard(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Leaderboard",
        "",
        "| metric | score |",
        "|---|---:|",
        f"| exact_match | {report['aggregate']['exact_match']:.4f} |",
        f"| token_f1 | {report['aggregate']['token_f1']:.4f} |",
        f"| total | {report['aggregate']['total']} |",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def replay_predictions(dataset: list[dict[str, Any]], predictions: dict[str, str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in dataset:
        sample_id = str(row["id"])
        rows.append(
            {
                "id": sample_id,
                "question": row["question"],
                "gold": row["answer"],
                "pred": predictions.get(sample_id, ""),
                "image": row.get("image", ""),
            }
        )
    return rows


def run_eval(dataset_path: Path, pred_path: Path, report_path: Path, leaderboard_path: Path) -> dict[str, Any]:
    dataset = load_jsonl(dataset_path)
    pred_rows = load_jsonl(pred_path)
    pred_map = {str(x["id"]): str(x.get("prediction", "")) for x in pred_rows}

    merged = replay_predictions(dataset, pred_map)

    per_sample: list[dict[str, Any]] = []
    total_em = 0.0
    total_f1 = 0.0

    for row in merged:
        em = exact_match(row["pred"], row["gold"])
        f1 = token_f1(row["pred"], row["gold"])
        total_em += em
        total_f1 += f1
        per_sample.append(
            {
                "id": row["id"],
                "gold": row["gold"],
                "pred": row["pred"],
                "exact_match": em,
                "token_f1": f1,
            }
        )

    total = max(len(merged), 1)
    report = {
        "aggregate": {
            "exact_match": total_em / total,
            "token_f1": total_f1 / total,
            "total": len(merged),
        },
        "samples": per_sample,
    }

    dump_json(report_path, report)
    write_leaderboard(leaderboard_path, report)
    return report
