"""Tune PPO-S and PPO-L side by side, keep Windows awake and write one log per model.

Run the same command again after an interruption: finished trials are kept.
"""

import argparse
import ctypes
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from threading import Thread

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def keep_awake(enabled):
    if sys.platform == "win32":
        flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if enabled else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(flags))


def follow(name, process, log_path):
    """Copy the output of one search to its log and, with a time and a name, to the console."""
    with log_path.open("a", encoding="utf-8") as log:
        for line in process.stdout:
            stamped = f"{datetime.now():%Y-%m-%d %H:%M} {name} | {line.rstrip()}"
            print(stamped, flush=True)
            print(stamped, file=log, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--steps", type=int, help="Only for a short check, default from the config")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    searches = {}
    keep_awake(True)
    try:
        for name in ("ppo-s", "ppo-l"):
            command = [
                sys.executable, "-u", "-m", "src.tune_ppo", "--config", f"configs/{name}.yaml",
                "--trials", str(args.trials), "--episodes", str(args.episodes),
                "--output", str(args.output_dir / f"{name}-tuning.csv"),
            ]
            if args.steps:
                command += ["--steps", str(args.steps)]
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding="utf-8", errors="replace")
            log_path = args.output_dir / f"{name}-tuning.log"
            thread = Thread(target=follow, args=(name, process, log_path), daemon=True)
            thread.start()
            searches[name] = process, thread
        failed = []
        for name, (process, thread) in searches.items():
            code = process.wait()
            thread.join()
            if code:
                failed.append(name)
    except KeyboardInterrupt:
        sys.exit("Interrupted. Run the same command again to continue.")
    finally:
        keep_awake(False)
    if failed:
        sys.exit(f"Failed: {', '.join(failed)}. See the logs in {args.output_dir}.")
    print("Both searches finished.")


if __name__ == "__main__":
    main()
