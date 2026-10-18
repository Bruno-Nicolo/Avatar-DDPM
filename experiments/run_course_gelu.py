"""Run the frozen GELU training and numeric comparisons, without changing the demo."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROTOCOL = PROJECT_ROOT / "experiments/results/course-gelu-training-protocol.json"


def main():
    """Stop on any failed stage; save the current stage for a long CPU run."""
    protocol = json.loads(PROTOCOL.read_text())
    for filename, expected in protocol["sha256"].items():
        if hashlib.sha256((PROJECT_ROOT / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen course-run input changed: {filename}")
    output = PROJECT_ROOT / protocol["output"]
    status_path = output / "status.json"
    if status_path.exists():
        raise ValueError("This protocol has already been started; inspect its status before resuming")

    def status(stage, **details):
        status_path.write_text(json.dumps({"stage": stage, **details}, indent=2) + "\n")

    for job in protocol["commands"]:
        status(job["stage"])
        print(job["stage"], flush=True)
        try:
            subprocess.run([sys.executable, "-m", *job["arguments"]], cwd=PROJECT_ROOT, check=True)
        except BaseException as error:
            status("failed", failed_stage=job["stage"], error=str(error))
            raise
    status("numeric_evaluation_complete", visual_review="pending", demo_changed=False)


if __name__ == "__main__":
    main()
