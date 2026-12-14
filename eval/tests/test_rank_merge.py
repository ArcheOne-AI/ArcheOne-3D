"""File-based merge of rank results."""
import json
import threading
import time

import pytest

from integrations.archeone_eval.run import _finish_rank, _read_shards, _wait_for_ranks


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_wait_returns_only_after_every_rank_reports(tmp_path):
    _finish_rank(tmp_path, 0)
    timer = threading.Timer(0.3, _finish_rank, (tmp_path, 1))
    timer.start()
    start = time.monotonic()
    _wait_for_ranks(tmp_path, world=2, poll=0.05)
    timer.join()
    assert time.monotonic() - start >= 0.25


def test_read_shards_merges_and_filters(tmp_path):
    _write(tmp_path / "predictions.rank0.jsonl", [{"id": 1}, {"id": 2}])
    _write(tmp_path / "predictions.rank1.jsonl", [{"id": 3}])
    assert [r["id"] for r in _read_shards(tmp_path, "predictions", 2)] == [1, 2, 3]
    assert _read_shards(tmp_path, "predictions", 2, keep=lambda r: r["id"] > 1, expected=2) == [{"id": 2}, {"id": 3}]


def test_read_shards_retries_until_expected_count(tmp_path):
    _write(tmp_path / "predictions.rank0.jsonl", [{"id": 1}])
    timer = threading.Timer(0.1, _write, (tmp_path / "predictions.rank0.jsonl", [{"id": 1}, {"id": 2}]))
    timer.start()
    assert len(_read_shards(tmp_path, "predictions", 1, expected=2, delay=0.05)) == 2
    timer.join()


def test_read_shards_reports_missing_rows(tmp_path):
    _write(tmp_path / "predictions.rank0.jsonl", [{"id": 1}])
    with pytest.raises(RuntimeError, match="expected 2"):
        _read_shards(tmp_path, "predictions", 1, expected=2, attempts=2, delay=0.01)
