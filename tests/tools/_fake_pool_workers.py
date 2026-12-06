"""Worker functions for the pool tests (must be importable by spawned processes)."""
import time

import numpy as np

_STATE = {}


def init(args, side=None):
    _STATE["delay"] = args["delay"]
    _STATE["side"] = side
    if args.get("die_at_start"):
        import os
        os._exit(1)                      # every worker dies while starting, like the failed run


def run(clip):
    clip_id, _ = clip
    time.sleep(_STATE["delay"].get(clip_id, 0.01))
    if clip_id == "bad":
        raise RuntimeError("boom")
    if clip_id == "crash":
        import os
        os._exit(1)                      # the worker process dies, like an out-of-memory kill
    side = _STATE.get("side")
    if side is not None:                 # reading in parts: send 3 groups, then the result
        for i in range(3):
            side.put((clip_id, i, {"x": np.full((2, 2), i)}))
        return {"id": clip_id, "n_groups": 3}
    return {"id": clip_id, "pid_time": time.time()}
