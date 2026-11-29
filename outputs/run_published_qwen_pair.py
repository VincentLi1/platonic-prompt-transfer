"""Run the Qwen comparison with one worker at a time and a macOS memory guard.

Run from the workspace root with the benchmark Python environment.
Pass a stage name to resume there, for example --from-stage fit.
"""
import argparse
import fcntl
import os
from pathlib import Path
import re
import resource
import signal
import subprocess
import sys
import time

STAGES = ("recipient", "donor", "fit", "select", "controls", "evaluate")
WORKER = Path(__file__).resolve().with_name("reproduce_published_qwen_pair.py")


def memory_pressure():
    level = int(subprocess.check_output(
        ["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True, timeout=3,
    ))
    report = subprocess.check_output(["/usr/bin/memory_pressure", "-Q"], text=True, timeout=3)
    match = re.search(r"free percentage: (\d+)%", report)
    if match is None:
        raise RuntimeError("Cannot read macOS memory headroom")
    return level, int(match[1])


def stop_worker(child):
    if child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
        child.wait(timeout=3)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()
    except ProcessLookupError:
        child.wait()


def run_stage(stage, checkpoint_dir, wait_for_memory, *, bounded_prefix=False):
    cpu_only = stage in ("fit", "controls")
    streamed = stage in ("select", "evaluate") or bounded_prefix
    bounded = cpu_only or streamed
    start_free = 40 if bounded else 35
    min_free = 32 if bounded else 28
    max_level = 2 if bounded else 1
    deadline = time.monotonic() + wait_for_memory
    level, free = memory_pressure()
    if (level > max_level or free < start_free) and wait_for_memory:
        print(f"Waiting for memory before {stage}; pressure level {level}, free {free}%", flush=True)
    while (level > max_level or free < start_free) and time.monotonic() < deadline:
        time.sleep(min(3, max(0, deadline - time.monotonic())))
        level, free = memory_pressure()
    if level > max_level or free < start_free:
        return f"Memory guard declined {stage}: pressure level {level}, free {free}%"
    print(f"Starting {stage}; available system memory {free}%", flush=True)
    env = dict(os.environ, VECLIB_MAXIMUM_THREADS="3", TOKENIZERS_PARALLELISM="false")
    command = [sys.executable, "-u", str(WORKER), "--stage", stage,
               "--checkpoint-dir", str(checkpoint_dir)]
    child = subprocess.Popen(command, env=env, start_new_session=True)
    lowest = free
    low_ticks = 0
    try:
        while True:
            try:
                exit_code = child.wait(timeout=3)
                break
            except subprocess.TimeoutExpired:
                level, free = memory_pressure()
                lowest = min(lowest, free)
                low_ticks = low_ticks + 1 if free < min_free else 0
                if level > max_level or low_ticks >= 2:
                    return f"Memory guard stopped {stage}: pressure level {level}, free {free}%"
                if bounded:
                    rss = subprocess.run(["/bin/ps", "-o", "rss=", "-p", str(child.pid)],
                                         capture_output=True, text=True, timeout=3, check=False)
                    rss_limit = 1280 if cpu_only else 1792
                    if rss.returncode == 0 and rss.stdout.strip() and int(rss.stdout) > rss_limit * 1024:
                        return f"Memory guard stopped {stage}: worker RSS exceeded {rss_limit} MiB"
    finally:
        stop_worker(child)
    max_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024**3
    print(f"Finished {stage}: exit {exit_code}, lowest free {lowest}%, "
          f"peak child RSS so far {max_rss:.2f} GiB", flush=True)
    return f"{stage} failed with exit status {exit_code}" if exit_code else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-stage", choices=STAGES, default=STAGES[0])
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("work/qwen_pair_checkpoints"))
    parser.add_argument("--wait-for-memory", type=int, default=0,
                        help="Maximum seconds to wait for memory before each stage")
    args = parser.parse_args()
    if args.wait_for_memory < 0:
        parser.error("--wait-for-memory must be nonnegative")
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    with (args.checkpoint_dir / "runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A benchmark runner is already using this checkpoint directory")
        for stage in STAGES[STAGES.index(args.from_stage):]:
            error = run_stage(stage, args.checkpoint_dir, args.wait_for_memory)
            if error:
                raise SystemExit(error)


if __name__ == "__main__":
    main()
