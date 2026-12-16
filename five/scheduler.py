"""Dependency queue with a shared synthesis stage, isolated processes and live ETA."""

import datetime as dt
import fcntl
import shutil
import subprocess
import sys
import time
from collections import Counter
from five.common import (
    CFG,
    DATA,
    JOBS,
    JOINT,
    N,
    OUT,
    PILOT,
    Path,
    ROOT,
    STUDENTS,
    WARM,
    YDIR,
    atomic_json,
    budget,
    check,
    folder,
    os,
    read,
    sha256,
    verify_inputs,
)

SLOTS = {"0-A": "0", "0-B": "0", "1-C": "1"}
REQUIRES = {
    "Bridge": ["G0"],
    "generate": ["Bridge", "E1"],
    "lock_Y": ["generate"],
    "E2": ["lock_Y"],
    **{j: ["lock_Y", "warm_" + j] for j in JOINT},
    "evaluate": STUDENTS,
    "export": ["evaluate"],
}
STATE = ROOT / "status.json"


def gpus():
    query = "index,temperature.gpu,utilization.gpu,memory.free,clocks_throttle_reasons.sw_thermal_slowdown"
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    )
    cards = {}
    for line in output.splitlines():
        i, t, u, free, thermal = [v.strip() for v in line.split(",")]
        cards[i] = dict(
            temp=int(t), util=int(u), free=int(free), throttle=thermal == "Active"
        )
    return cards


def gpu1_ready(cards):
    c = cards.get("1")
    return bool(
        c
        and c["temp"] < 78
        and not c["throttle"]
        and c["free"] >= 16000
        and c["util"] < 70
    )


def next_job(done, active, blocked, slot):
    for job in JOBS:
        if job in done or job in blocked or not set(REQUIRES.get(job, [])) <= done:
            continue
        if job != "generate" and job in active:
            continue
        if (
            job in ("G0", "Bridge", "E1", "evaluate", "export", "lock_Y")
            and slot == "1-C"
        ):
            continue
        return job


def count_y():
    size = 1 if PILOT else 32
    return sum(
        min(size, N - int(p.stem.split("_")[1])) for p in YDIR.glob("shard_*.jsonl")
    )


def estimates(records, slots):
    # Work per unit from previous runs until the current stage has a measured rate.
    prior = {j: (0.19 if j in WARM else 1.05) for j in JOBS}
    prior.update(
        G0=0.57,
        E1=0.42,
        Bridge=0.47,
        generate=1.9,
        lock_Y=0.003,
        E2=0.42,
        evaluate=1.0,
        export=6.0,
    )
    remaining = {}
    for j, r in records.items():
        rate = r.get("rate", 0)
        sec = 1 / rate if rate > 0 and r["done"] >= 50 else prior[j]
        if j == "generate" and rate > 0:
            sec = slots / rate
        remaining[j] = (budget(j) - r["done"]) * sec
        if j in JOINT and rate > 0 and r["done"] >= 100:
            for k in JOINT:
                prior[k] = sec
    # G0 -> Bridge is serial. Joint training follows the shared Y and its own warmup.
    first = max(
        remaining["G0"] + remaining["Bridge"],
        remaining["E1"],
        sum(remaining[j] for j in ["E1", "G0", "Bridge"] + WARM) / slots,
    )
    loads = [0.0] * slots
    for j in sorted(["E2"] + JOINT, key=remaining.get, reverse=True):
        loads[loads.index(min(loads))] += remaining[j]
    sec = (
        first
        + remaining["generate"] / slots
        + max(loads)
        + sum(remaining[j] for j in ("lock_Y", "evaluate", "export"))
    )
    fraction = sum(r["done"] * prior[j] for j, r in records.items()) / sum(
        budget(j) * prior[j] for j in JOBS
    )
    return sec, fraction


def snapshot():
    source = ROOT / "source"
    modules = [
        p
        for d in ("data", "model", "training", "pseudo_labels", "five")
        for p in Path(d).rglob("*.py")
    ]
    modules += [
        Path("configuration.py"),
        Path("config/five.json"),
        *Path("scripts").glob("*five_experiments.sh"),
        *Path("docs").glob("*五组*"),
    ]
    hashes = {str(p): sha256(p) for p in modules}
    for f, h in hashes.items():
        dest = source / f
        if not dest.exists():
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(f, dest)
        check(sha256(dest) == h, "代码与首次运行不符 " + f)
    atomic_json(
        ROOT / "launch.json",
        dict(
            command="bash scripts/start_five_experiments.sh",
            python=sys.executable,
            slots=SLOTS,
            config=CFG,
            source=hashes,
            git=subprocess.getoutput("git rev-parse HEAD"),
            version=verify_inputs(),
        ),
    )


def run():
    ROOT.mkdir(exist_ok=True, parents=True)
    lock = (ROOT / "scheduler.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not (DATA / "ready.json").exists():
        from five.prepare import prepare

        prepare()
    snapshot()
    (ROOT / "logs").mkdir(exist_ok=True)
    (OUT).mkdir(exist_ok=True)
    running = {}
    retries = Counter()
    blocked = set()
    cool = 0
    gen_start = None
    while True:
        for s, (job, p) in list(running.items()):
            if p.poll() is None:
                continue
            del running[s]
            print(time.ctime(), s, job, "exit", p.returncode, flush=True)
            if p.returncode or (
                job != "generate" and not (folder(job) / "complete.json").exists()
            ):
                retries[job] += 1
                if retries[job] >= 3:
                    blocked.add(job)
        done = {j for j in JOBS if (folder(j) / "complete.json").exists()}
        active = [j for j, p in running.values()]
        done.difference_update(active)
        y_count = count_y() if "generate" not in done else N
        if y_count == N and "generate" not in active and "generate" not in done:
            atomic_json(folder("generate") / "complete.json", dict(n=N))
            done.add("generate")
        try:
            cards = gpus()
        except (subprocess.SubprocessError, ValueError, OSError) as exc:
            print("GPU 监控异常", exc, flush=True)
            cards = {}
        cool = cool + 1 if gpu1_ready(cards) else 0
        for slot, gpu in SLOTS.items():
            if slot in running or gpu not in cards or (gpu == "1" and cool < 6):
                continue
            if (
                cards[gpu]["free"]
                < (
                    13000
                    if gpu == "0" and not any(k.startswith("0") for k in running)
                    else 6500
                )
                or cards[gpu]["temp"] >= 84
                or cards[gpu]["throttle"]
            ):
                continue
            j = next_job(done, active, blocked, slot)
            if not j:
                continue
            if j == "generate" and N - y_count <= active.count(j) * (
                1 if PILOT else 32
            ):
                continue
            if j == "generate" and gen_start is None:
                gen_start = (y_count, time.monotonic())
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED="1")
            with (ROOT / "logs" / f"{j}-{slot}.log").open("a") as f:
                proc = subprocess.Popen(
                    [sys.executable, "-B", "-m", "five.worker", j],
                    env=env,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    pass_fds=(lock.fileno(),),
                )
            running[slot] = (j, proc)
            active.append(j)
            print(time.ctime(), slot, j, "pid", proc.pid, flush=True)
        rec = {}
        for j in JOBS:
            path = folder(j) / "progress.json"
            rec[j] = read(path) if path.exists() else dict(done=0)
            if j in done:
                rec[j]["done"] = budget(j)
        if gen_start:
            rec["generate"] = dict(
                done=y_count,
                rate=(y_count - gen_start[0])
                / max(0.01, time.monotonic() - gen_start[1]),
            )
        slots = 2 + int(cool >= 6 or "1-C" in running)
        sec, fraction = estimates(rec, slots)
        state = "complete" if "export" in done else "running"
        if not running and blocked and not next_job(done, [], blocked, "0-A"):
            state = "failed"
        atomic_json(
            STATE,
            dict(
                state=state,
                time=time.time(),
                records=rec,
                slots=slots,
                done=sorted(done),
                active={s: dict(job=j, pid=p.pid) for s, (j, p) in running.items()},
                cards=cards,
                eta=sec,
                fraction=fraction,
                blocked=sorted(blocked),
                retries=dict(retries),
            ),
        )
        if state != "running":
            return int(state == "failed")
        time.sleep(5)


def duration(sec):
    m = int(sec / 60 + 0.5)
    return f"{m//60}小时{m%60:02d}分" if m else "不足1分钟"


def status():
    if not STATE.exists():
        print("尚无调度状态，请查看 runs/five_experiments/scheduler.log")
        if (DATA / "progress.json").exists():
            print("数据核验", read(DATA / "progress.json"))
        return
    a = read(STATE)
    stale = time.time() - a["time"] > 45 and a["state"] == "running"
    z = dt.timezone(dt.timedelta(hours=8))
    stamp = lambda t: dt.datetime.fromtimestamp(t, z).strftime("%m-%d %H:%M:%S")
    print("GeoBridge-TS  五组实验   北京时间", stamp(a["time"]))
    print(
        "状态",
        "心跳中断，请检查日志" if stale else a["state"],
        f"  估计总进度 {a['fraction']:.2%}   最终学生 {len(set(a['done'])&set(STUDENTS))}/9",
    )
    for g, c in a["cards"].items():
        print(
            f"GPU {g}  {c['temp']}℃  利用率 {c['util']}%  空余 {c['free']} MiB",
            "温度限频" if c["throttle"] else "",
            "暂缓分配" if g == "1" and a["slots"] == 2 else "",
        )
    for slot, item in a["active"].items():
        j = item["job"]
        r = a["records"][j]
        rate = r.get("rate", 0)
        eta = duration((budget(j) - r["done"]) / rate) if rate > 0 else "测速中"
        print(
            f"  {slot}  {j:16} {r['done']:5}/{budget(j)}  {r['done']/budget(j):6.1%}  {rate:.2f}/秒  阶段剩余 {eta}"
        )
    if a["blocked"]:
        print("连续失败，检查 logs 后重新启动", a["blocked"])
    if not a["active"] and a["state"] == "running":
        print("等待显卡资源，等待时长未知。下方估算只包含工作时间。")
    if a["state"] == "running" and not stale and not a["blocked"]:
        print(
            "预计还需",
            duration(a["eta"]),
            "  预计完成 " + stamp(a["time"] + a["eta"]) + " 北京时间"
            if a["active"]
            else "",
        )
        print(
            "按当前可用进程数和实测速度估计，未运行阶段使用历史速度。合成按全体进程合计。"
        )
    print("已完成", ", ".join(a["done"]) or "暂无")
    print("结果目录", OUT)


if __name__ == "__main__":
    if "--status" in sys.argv:
        status()
    else:
        sys.exit(run())
