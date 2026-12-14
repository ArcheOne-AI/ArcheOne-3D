#!/usr/bin/env python3
"""Print rank 0's run ID on every node, so all nodes of a run share its directory."""
from __future__ import annotations

import argparse
from datetime import timedelta

from torch.distributed import TCPStore


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--world-size", type=int, required=True)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--run-id", required=True, help="Used on rank 0, ignored elsewhere")
    p.add_argument("--timeout", type=int, default=600, help="Seconds to wait for the other nodes")
    args = p.parse_args()

    store = TCPStore(args.host, args.port, args.world_size, is_master=args.rank == 0,
                     timeout=timedelta(seconds=args.timeout))
    if args.rank == 0:
        store.set("run_id", args.run_id)
        # The store lives in this process: keep it up until every node has read.
        store.wait([f"done.{rank}" for rank in range(1, args.world_size)])
        print(args.run_id)
    else:
        print(store.get("run_id").decode())
        store.set(f"done.{args.rank}", "1")


if __name__ == "__main__":
    main()
