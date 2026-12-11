"""Work-stealing worker: trains the cells of a shared queue until none is left.

Submit any number of these as Slurm jobs (``--requeue``); each claims the first open
cell, trains it with train_highlvl_hydra.py, marks it done and moves on. A cell's run
is keyed by ``resume_key=<queue>/<cell>``, so whichever worker holds the cell resumes
it from its newest checkpoint: cells outlive jobs and are budgeted in steps
(``ppo.num_timesteps``), not wall time.

Queue file: one cell per line, ``<cell_id> <hydra override> ...`` (shell quoting; ``#``
comments). Claims live in ``<state>/<cell>/lock`` (``mkdir`` is atomic on the shared
FS), refreshed by a heartbeat. A lock is stolen when its job is no longer RUNNING, its
heartbeat is older than ``--stale-min``, or it is this job's own previous incarnation.

A cell's child process stops after the eval whose successor would overrun the job's
time limit (``stop_deadline=auto``, exit 75); the worker then releases the cell and
requeues its own job, so it comes back with a fresh time limit. A preempted worker is
requeued by Slurm and steals its orphaned cell. A GPU out-of-memory crash is not held
against the cell: the worker releases it and requeues itself (fresh process, maybe
another node), and the cell resumes from its checkpoint; ``--max-ooms`` such crashes
mark it failed. Workers exit when every cell is done or held by a live worker.

Usage (from run/results, so the mimic checkpoint path resolves):
    python highlvl_worker.py --queue Q.txt --state DIR -- --config-name X ppo.num_timesteps=1e9 ...
"""

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

TRAIN = Path(__file__).resolve().with_name("train_highlvl_hydra.py")
EXIT_DEADLINE = 75  # train_highlvl_hydra: stopped for the time limit, resumable
OOM = re.compile(r"out of memory|RESOURCE_EXHAUSTED|CUDA_ERROR_OUT_OF_MEMORY|OutOfMemory", re.I)
# Workers sharing a node race on the per-node jax cache; a lost race is not the cell's fault.
CACHE_RACE = re.compile(r"NOT_FOUND: /tmp/jax_cache")
# XLA's per-fusion autotune cache is the racy part; the compilation cache itself is safe.
CHILD_ENV = {**os.environ, "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none"}


def log(msg: str) -> None:
    print(f"[worker {datetime.now():%m-%d %H:%M:%S}] {msg}", flush=True)


def job_id() -> str | None:
    """This job's id as squeue takes it (array tasks as <array>_<task>)."""
    job, task = os.environ.get("SLURM_ARRAY_JOB_ID"), os.environ.get("SLURM_ARRAY_TASK_ID")
    return f"{job}_{task}" if job and task else os.environ.get("SLURM_JOB_ID")


def me() -> dict:
    return {
        "job": job_id(),
        "restart": int(os.environ.get("SLURM_RESTART_COUNT", 0)),
        "host": os.uname().nodename,
        "pid": os.getpid(),
    }


def job_state(job: str) -> str:
    """squeue state (RUNNING, PENDING, ...) or '' once the job has left the queue."""
    out = subprocess.run(["squeue", "-h", "-j", job, "-o", "%T"], capture_output=True, text=True)
    return out.stdout.strip().splitlines()[0] if out.stdout.strip() else ""


def hours_left() -> float:
    """Hours until this job's time limit (inf off Slurm or if unknown)."""
    job = job_id()  # <array>_<task>: a bare array id would list every task
    if job is None:
        return float("inf")
    out = subprocess.run(["squeue", "-h", "-j", job, "-o", "%e"], capture_output=True, text=True)
    try:
        end = datetime.strptime(out.stdout.strip(), "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        return float("inf")
    return (end - datetime.now()).total_seconds() / 3600


class Cell:
    def __init__(self, state: Path, cid: str, overrides: list[str]):
        self.id, self.overrides = cid, overrides
        self.dir = state / cid
        self.lock = self.dir / "lock"
        self.owner = self.lock / "owner.json"

    def done(self) -> bool:
        return (self.dir / "done").exists()

    def count(self, name: str) -> int:
        f = self.dir / name
        return int(f.read_text()) if f.exists() else 0

    def bump(self, name: str) -> int:
        n = self.count(name) + 1
        (self.dir / name).write_text(str(n))
        return n

    def failed(self, max_failures: int, max_ooms: int) -> bool:
        return self.count("failures") >= max_failures or self.count("ooms") >= max_ooms

    def stale(self, stale_s: float) -> bool:
        """True if the lock's holder is gone (or is this job's previous incarnation)."""
        try:
            info = json.loads(self.owner.read_text())
            beat = self.owner.stat().st_mtime
        except (OSError, json.JSONDecodeError):  # holder mid-claim, or a broken lock
            try:
                return time.time() - self.lock.stat().st_mtime > 300
            except OSError:
                return False
        mine = me()
        if info.get("job") == mine["job"] and info.get("restart") != mine["restart"]:
            return True
        if not info.get("no_heartbeat") and time.time() - beat > stale_s:
            return True
        return info.get("job") is None or job_state(info["job"]) != "RUNNING"

    def claim(self, stale_s: float) -> str | None:
        """Take the cell: 'new', 'stolen' or None. Steals rename the old lock away first."""
        self.dir.mkdir(parents=True, exist_ok=True)
        how = "new"
        try:
            self.lock.mkdir()
        except FileExistsError:
            if not self.stale(stale_s):
                return None
            try:  # only one stealer's rename can succeed
                self.lock.rename(self.dir / f"lock.stale-{uuid.uuid4().hex[:8]}")
                self.lock.mkdir()
            except OSError:
                return None
            how = "stolen"
            for old in self.dir.glob("lock.stale-*"):
                shutil.rmtree(old, ignore_errors=True)
        self.beat()
        return how

    def beat(self) -> None:
        self.owner.write_text(json.dumps({**me(), "t": time.time()}))

    def release(self) -> None:
        shutil.rmtree(self.lock, ignore_errors=True)


def read_queue(path: Path, state: Path) -> list[Cell]:
    cells = []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            cid, *overrides = shlex.split(line)
            cells.append(Cell(state, cid, overrides))
    return cells


def requeue_self() -> None:
    job = job_id()  # never the bare array id: that would requeue every task
    if job:
        log(f"requeueing job {job} for a fresh time limit")
        subprocess.run(["scontrol", "requeue", job])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queue", type=Path, required=True)
    ap.add_argument("--state", type=Path, required=True, help="lock / done / log dir")
    ap.add_argument("--min-hours", type=float, default=2.0, help="don't start a cell with less left")
    ap.add_argument("--stale-min", type=float, default=30.0, help="heartbeat age that frees a lock")
    ap.add_argument("--max-failures", type=int, default=2, help="skip a cell after this many crashes")
    ap.add_argument("--max-ooms", type=int, default=3, help="skip a cell after this many GPU OOMs")
    ap.add_argument("common", nargs=argparse.REMAINDER, help="-- then overrides for every cell")
    args = ap.parse_args()
    common = args.common[1:] if args.common[:1] == ["--"] else args.common
    queue_name = args.queue.stem
    stale_s = args.stale_min * 60
    log(f"start {me()} queue={args.queue} state={args.state}")

    while True:
        cells = read_queue(args.queue, args.state)
        open_cells = [c for c in cells if not c.done() and not c.failed(args.max_failures, args.max_ooms)]
        if not open_cells:
            log("queue finished")
            return 0
        if hours_left() < args.min_hours:
            log(f"{hours_left():.2f} h left < --min-hours; not starting a cell")
            requeue_self()
            return 0
        cell = how = None
        for c in open_cells:
            how = c.claim(stale_s)
            if how:
                cell = c
                break
        if cell is None:
            log(f"{len(open_cells)} open cell(s), all held by live workers; exiting")
            return 0

        log(f"{how} cell {cell.id}")
        stop = threading.Event()

        def heartbeat() -> None:
            while not stop.wait(60):
                try:
                    cell.beat()
                except OSError as e:
                    log(f"heartbeat failed: {e!r}")

        threading.Thread(target=heartbeat, daemon=True).start()
        cmd = [
            sys.executable, str(TRAIN), *common, *cell.overrides,
            f"logging.id={cell.id}",
            f"++resume_key={queue_name}/{cell.id}",
            "++stop_deadline=auto",
            f"hydra.run.dir={cell.dir / 'hydra'}",
        ]
        with open(cell.dir / "train.log", "a") as f:
            f.write(f"\n===== {datetime.now()} {me()}\n{shlex.join(cmd)}\n")
            f.flush()
            start = f.tell()
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=CHILD_ENV).returncode
        stop.set()
        with open(cell.dir / "train.log", errors="replace") as f:  # this attempt only
            f.seek(start)
            attempt = f.read()
        crashed = rc not in (0, EXIT_DEADLINE)
        oom = crashed and bool(OOM.search(attempt))
        race = crashed and not oom and bool(CACHE_RACE.search(attempt))

        if rc == 0:
            (cell.dir / "done").write_text(f"{datetime.now()} {me()}\n")
            log(f"done {cell.id}")
            cell.release()
        elif rc == EXIT_DEADLINE:
            log(f"stopped {cell.id} for the time limit; released for resume")
            cell.release()
            requeue_self()
            return 0
        elif race:
            log(f"{cell.id} lost a jax-cache race (exit {rc}); retrying, not counted")
            cell.release()
        elif oom:
            n = cell.bump("ooms")
            log(f"{cell.id} ran out of GPU memory (OOM {n}/{args.max_ooms}); released for "
                "resume, restarting this worker")
            cell.release()
            requeue_self()
            return 0
        else:
            n = cell.bump("failures")
            log(f"{cell.id} crashed (exit {rc}, failure {n}/{args.max_failures}); see {cell.dir / 'train.log'}")
            cell.release()


if __name__ == "__main__":
    sys.exit(main())
