"""Write synthetic agentic Inspect logs (with known truth) for the examples.

    python make_logs.py <out_dir> [--disconnected] [--json]
"""

import sys

from hibayes_midas.synthetic import make_synthetic_logs

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "logs"
    truth = make_synthetic_logs(out, disconnected="--disconnected" in sys.argv, also_json="--json" in sys.argv)
    print(f"wrote {len(truth.files)} logs to {out} (truth.json alongside)")
