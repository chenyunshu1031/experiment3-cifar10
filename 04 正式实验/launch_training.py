import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


if __name__ == "__main__":
    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    stdout_path = RESULTS / "training_queue_detached.out.log"
    stderr_path = RESULTS / "training_queue_detached.err.log"
    with stdout_path.open("ab") as stdout, stderr_path.open("ab") as stderr:
        job = subprocess.Popen([sys.executable, "-u", str(ROOT / "run_training.py"), "--interaction-repeats"],
                               cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                               creationflags=flags, close_fds=True)
    print(json.dumps({"pid": job.pid, "stdout": str(stdout_path), "stderr": str(stderr_path)}))
