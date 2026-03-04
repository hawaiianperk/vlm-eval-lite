# vlm-eval-lite

A minimal, reproducible evaluation toolkit for multimodal QA tasks.

`vlm-eval-lite` is designed for fast iteration during research when you need:

- a simple JSONL task format
- consistent metrics (`exact_match`, `token_f1`)
- per-sample diagnostics
- Markdown leaderboard snapshots for experiment tracking

## Why

This project borrows the spirit of unified interfaces from larger benchmark suites but keeps the implementation compact and hackable.

## Install

```bash
pip install -e .
```

## Quick Start

```bash
cd vlm-eval-lite
mkdir -p artifacts
PYTHONPATH=src python -m vlm_eval_lite.cli run \
  --dataset examples/dataset.jsonl \
  --predictions examples/predictions.jsonl \
  --report artifacts/report.json \
  --leaderboard artifacts/leaderboard.md
```

## Dataset Format

Ground-truth JSONL:

```json
{"id":"q1","image":"images/a.jpg","question":"What is shown?","answer":"cat"}
```

Prediction JSONL:

```json
{"id":"q1","prediction":"cat"}
```

## Outputs

- `report.json`: aggregate + per-sample metrics
- `leaderboard.md`: quick comparison table for logs/PRs

## Roadmap

- add multimodal judge-as-a-service integration
- add task groups and slice-level metrics
- add calibration and abstention analysis

## License

MIT
