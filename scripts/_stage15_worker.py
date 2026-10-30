"""Worker for the Stage-15 kill test: records until the process is killed."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.preprocessing import BiasEstimate  # noqa: E402
from system.build import build_system  # noqa: E402

T = 1_700_000_000.0

if __name__ == "__main__":
    s = build_system(sys.argv[1], BiasEstimate(np.zeros(3), 0.0, 30, True),
                     region_id="__none__", batch_size=20)
    s.startup()
    trip = s.start_trip(T)
    print(json.dumps({"trip": trip}), flush=True)
    i = 0
    while True:
        for _ in range(20):
            s.push_imu(T + i * 0.1, [0.0, 0.0, 9.81], [0.0, 0.0, 0.0])
            i += 1
        print(json.dumps({"written": s.stats["written"]}), flush=True)
