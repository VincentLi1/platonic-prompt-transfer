import fcntl
from pathlib import Path
import sys
import run_published_qwen_pair as runner

runner.WORKER = Path("outputs/reusable_context_bank.py").resolve()
out = Path("work/reusable_context_bank_checkpoints")
out.mkdir(parents=True, exist_ok=True)
with Path("work/qwen_pair_checkpoints/runner.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    for stage in sys.argv[1:]:
        fault = runner.run_stage(stage, out, 75, bounded_prefix=(stage != "fit"))
        if fault:
            raise SystemExit(fault)
