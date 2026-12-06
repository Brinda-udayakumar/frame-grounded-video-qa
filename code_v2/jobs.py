"""Background-job helpers for the Sol notebook (survive kernel restarts: state lives in logs_v2/)."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path("/scratch/budayaku/vqa")
CODE = ROOT / "code_v2"
LOGS = ROOT / "logs_v2"
LOGS.mkdir(parents=True, exist_ok=True)
_HF = str(ROOT / "hf_cache") if (ROOT / "hf_cache").exists() else os.environ.get("HF_HOME", str(ROOT / "hf_cache"))
ENV = dict(os.environ, HF_HOME=_HF, HF_HUB_DISABLE_XET="1",
           TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
ENV.pop("HF_HUB_OFFLINE", None)


def paths():
    f = LOGS / "paths.json"
    return json.loads(f.read_text()) if f.exists() else {}


def _start(name, cmd):
    if running(name):
        print(f"{name} is already running (pid {(LOGS / f'{name}.pid').read_text()}) - not starting again")
        return
    log = open(LOGS / f"{name}.log", "a")
    p = subprocess.Popen(cmd, cwd=CODE, stdout=log, stderr=subprocess.STDOUT, env=ENV, start_new_session=True)
    (LOGS / f"{name}.pid").write_text(str(p.pid))
    print(f"started {name}  pid {p.pid}  log {LOGS / (name + '.log')}")


def launch(name, args):
    """Run a python script with args in the background."""
    _start(name, [sys.executable] + [str(a) for a in args])


def launch_sh(name, command):
    """Run a shell command line in the background."""
    _start(name, ["bash", "-lc", command])


def running(name):
    f = LOGS / f"{name}.pid"
    if not f.exists():
        return False
    try:
        st = Path(f"/proc/{int(f.read_text())}/stat").read_text()
        return st.split(")")[-1].split()[0] not in ("Z", "X")
    except (OSError, ValueError):
        return False


def tail(name, n=5):
    f = LOGS / f"{name}.log"
    return f.read_text(errors="ignore").splitlines()[-n:] if f.exists() else []


def status(n=3):
    for f in sorted(LOGS.glob("*.log")):
        name = f.stem
        print(f"== {name}: {'RUNNING' if running(name) else 'stopped'}")
        for l in tail(name, n):
            print("   ", l[:170])
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    print("GPU (used, total, util):", out)


def gpu_free_gb():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.split("\n")[0]
    used, total = [float(x) for x in out.split(",")]
    return round((total - used) / 1024, 1)


def build_minutes_per_video(ds):
    """Wall-clock minutes per video from a build_dataset.py log (preprocessing + question generation)."""
    f = Path(ds) / "build.log"
    if not f.exists():
        return None
    ts, vids = [], set()
    for l in f.read_text(errors="ignore").splitlines():
        m = re.match(r"\[(\d\d):(\d\d):(\d\d)\]", l)
        if m:
            ts.append(int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)))
        g = re.search(r"Generated (\S+):", l)
        if g:
            vids.add(g.group(1))
    if len(ts) < 2 or not vids:
        return None
    total = sum((b - a) % 86400 for a, b in zip(ts, ts[1:]))
    return round(total / 60 / len(vids), 1)
