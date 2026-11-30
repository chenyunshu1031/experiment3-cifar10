import json
from pathlib import Path
import subprocess
import sys


from src.paths import ROOT, RESULTS


if __name__ == "__main__":
    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    stdout_path = RESULTS / "training_queue_detached.out.log"
    stderr_path = RESULTS / "training_queue_detached.err.log"
    with stdout_path.open("ab") as stdout, stderr_path.open("ab") as stderr:
        job = subprocess.Popen([sys.executable, "-u", "-m", "experiments.training_optimization.run_training", "--interaction-repeats"],
                               cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                               creationflags=flags, close_fds=True)
    print(json.dumps({"pid": job.pid, "stdout": str(stdout_path), "stderr": str(stderr_path)}))
