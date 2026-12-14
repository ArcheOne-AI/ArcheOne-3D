#!/usr/bin/env python3
"""Write the benchmark result tables of a finished eval run.

Reads the ``metrics.json`` of the tasks in ``<run dir>/plan.tsv`` and writes one
table per depth mode to ``summary.md``, and prints them.  A task that failed shows
``FAILED``, a missing value ``-``.  ``Mean`` averages the tasks that have a value,
and says how many if some do not.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

INTHEWILD_TASKS = ("label", "box", "point", "knowledge_reasoning",
                   "category_aware_description", "category_free_description", "spatial_reasoning")
DEPTH_MODES = ("with_depth", "wo_depth")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True,
                   help="run directory written by the eval scripts")
    p.add_argument("--output", type=Path, help="defaults to <run dir>/summary.md")
    return p.parse_args(argv)


def _read_plan(run_dir: Path) -> list[dict[str, str]]:
    """Tasks as the orchestrator ran them, or as their directories imply."""
    plan = run_dir / "plan.tsv"
    if plan.is_file():
        lines = plan.read_text(encoding="utf-8").splitlines()
        header = lines[0].split("\t")
        return [dict(zip(header, line.split("\t"))) for line in lines[1:]]
    rows = []
    for directory in sorted(path for path in run_dir.iterdir() if path.is_dir()):
        name = directory.name
        if name in {"control", "logs"}:
            continue
        depth = "wo_depth" if name.endswith("_wo_depth") else "with_depth"
        base = name.removesuffix(f"_{depth}")
        if base.startswith("bench_"):
            kind, label = "inthewild", base[len("bench_"):]
        else:
            kind, label = "inthewild", base.split("_", 1)[0]
        rows.append(dict(dir=name, depth=depth, kind=kind, label=label))
    return rows


def _load(run_dir: Path, entry: dict[str, str] | None) -> tuple[dict[str, Any], str]:
    """A task's evaluations, and what to show for values it does not have."""
    if entry is None:
        return {}, "-"
    directory = run_dir / entry["dir"]
    path = directory / "metrics.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))["evaluations"], "-"
    return {}, "FAILED" if (directory / "FAILED").exists() else "-"


def _number(value: Any) -> float | None:
    """AP of -1 means the evaluator had no GT for it."""
    if isinstance(value, (int, float)) and not math.isnan(value) and value >= 0:
        return float(value)
    return None


def _table(title: str, columns: list[str], rows: list[tuple[str, list[Any]]],
           overall: list[Any] | None = None) -> list[str]:
    """``rows``: (metric, one value per column); strings are shown as they are."""
    header = [*columns, *(["Overall"] if overall else []), "Mean"]
    out = [f"### {title}", "", "| Metric | " + " | ".join(header) + " |",
           "|---|" + "---|" * len(header)]
    for index, (metric, values) in enumerate(rows):
        numbers = [n for n in map(_number, values) if n is not None]
        mean = "-"
        if numbers:
            mean = f"{sum(numbers) / len(numbers):.4f}"
            if len(numbers) < len(values):
                mean += f" ({len(numbers)}/{len(values)})"
        cells = [*values, *([overall[index]] if overall else [])]
        shown = [f"{n:.4f}" if (n := _number(c)) is not None else (c if isinstance(c, str) else "-")
                 for c in cells]
        out.append(f"| {metric} | " + " | ".join([*shown, mean]) + " |")
    return out + [""]


def _inthewild(rows, run_dir: Path, depth: str) -> list[str]:
    by_label = {r["label"]: r for r in rows}
    columns = [t for t in INTHEWILD_TASKS if t in by_label]
    results = [_load(run_dir, by_label[t]) for t in columns]

    def values(evaluation: str) -> list[Any]:
        return [ev.get(evaluation, {}).get("metrics", {}).get("AP", missing)
                for ev, missing in results]

    return _table(f"InTheWild, {depth}", columns,
                  [("IoU AP", values("detection_bbox/3D")),
                   ("Dist AP", values("detection_dist/3D"))])


def main(argv=None) -> int:
    args = parse_args(argv)
    rows = _read_plan(args.run_dir)
    fractions = set()
    for entry in rows:
        manifest = args.run_dir / entry["dir"] / "run_manifest.json"
        if manifest.is_file():
            fraction = json.loads(manifest.read_text(encoding="utf-8")).get("sample_fraction")
            if fraction is not None:
                fractions.add(fraction)
    sample = f"a sampled fraction of {sorted(fractions)[0]:g}" if fractions else "all samples"

    lines = [f"# {args.run_dir.name}", "", f"Metrics on {sample}; AP is a fraction.", ""]
    for kind, render in (("inthewild", _inthewild),):
        for depth in DEPTH_MODES:
            selected = [r for r in rows if r["kind"] == kind and r["depth"] == depth]
            if selected:
                lines += render(selected, args.run_dir, depth)
    text = "\n".join(lines)

    output = args.output or (args.run_dir / "summary.md")
    output.write_text(text, encoding="utf-8")
    print(text, end="")
    print(f"[write] {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
