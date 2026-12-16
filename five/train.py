"""One process owns one model and optimizer history. A completed step is a finite update."""

import time
import numpy as np
import torch
from five.common import (
    CFG,
    DATA,
    JOINT,
    N,
    WARM,
    YDIR,
    atomic_json,
    budget,
    check,
    fingerprint,
    folder,
    json,
    progress,
    read,
    rows,
    sha256,
    verify_inputs,
)
from data.paired_pseudo import appearance, build_geometry
from model.segmentation_core import (
    SegmentationCore,
    InitialGenerator,
    make_discriminator,
    freeze,
)
from model.ema_teacher import make_teacher, update_ema, uncertainty_target
from model.ot_bridge.bridge import EndpointUNet, bridge_state
from model.ot_bridge.transport import solve_conditional_ot, sample_pair
from training.checkpoints import (
    seed_everything,
    rng_state,
    restore_rng,
    model_fingerprint,
)
from training.evaluation import validate_student
from training.losses import segmentation_loss, masked_bce

T = CFG["training"]
DEVICE = "cuda:0"


def bridge_model():
    return EndpointUNet(CFG["model"]["bridge_channels"], CFG["model"]["bridge_mults"])


def tensor(row, flip=False):
    path = DATA / "inputs" / (row["sample_id"] + ".npy")
    check(sha256(path) == row["canvas_sha256"], str(path))
    arr = np.load(path)
    if "y_canvas" in row:
        check(sha256(row["y_canvas"]) == row["y_hash"], row["sample_id"])
        arr[0] = np.load(row["y_canvas"])
    if flip:
        arr = arr[:, :, ::-1].copy()
    x, p, v = torch.from_numpy(arr).to(DEVICE, dtype=torch.float32)[:, None, None]
    return x / 127.5 - 1, p / 255, v / 255


def load_net(job, key, net, best=False):
    meta = read(folder(job) / "complete.json")
    path = folder(job) / ("best.pt" if best else "last.pt")
    check(sha256(path) == meta["best_sha" if best else "last_sha"], str(path))
    state = torch.load(path, map_location="cpu", weights_only=False)
    check(state["job"] == job and state["version"] == meta["version"], job)
    net.load_state_dict(state["models"][key])
    return net.to(DEVICE)


def save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def g0_step(models, x, p, v):
    d, g = models["d"], models["g0"]
    y, denoise = g(p, appearance(x), return_denoising=True)
    loss_d = 0.5 * ((d(x) - 1).square().mean() + d(y.detach()).square().mean())
    loss_d.backward()
    d.requires_grad_(False).eval()
    rec = ((y - x).abs() * v).sum() / v.sum()
    adv = (d(y) - 1).square().mean()
    loss = (
        T["g0_reconstruction_weight"] * rec
        + T["g0_adversarial_weight"] * adv
        + T["g0_denoising_weight"] * denoise
    )
    loss.backward()
    d.requires_grad_(True).train()
    return dict(
        g0=float(loss.detach()), d=float(loss_d.detach()), rec=float(rec.detach())
    )


def bridge_step(net, g0, x, p, sid):
    bc = CFG["bridge"]
    var = bc["reference_variance"]
    with torch.no_grad():
        src = torch.cat(
            [g0(p, x, torch.randn_like(x)) for _ in range(bc["source_candidates"])]
        )
        tgt = torch.cat([appearance(x) for _ in range(bc["target_candidates"])])
        ot = solve_conditional_ot(
            src,
            tgt,
            [sid] * len(src),
            [sid] * len(tgt),
            var,
            bc["cost_reduction"],
            bc["sinkhorn_tolerance"],
            bc["sinkhorn_max_iterations"],
        )
        i, j = sample_pair(ot)
        x0, x1 = src[i : i + 1], tgt[j : j + 1]
    t = torch.rand(1, device=DEVICE) * (1 - 2 * bc["delta"]) + bc["delta"]
    xt = bridge_state(x0, x1, t, var)
    loss = (net.predict_endpoint(xt, t, x0, build_geometry(p)) - x1).square().mean()
    loss.backward()
    return dict(bridge=float(loss.detach()), source=i, target=j, ot=ot.diagnostics)


def supervised(net, batch, w=1.0):
    x, p, v = batch
    loss = segmentation_loss(net(x), p, v)
    (w * loss).backward()
    return float(loss.detach())


def student_step(models, a, c, step):
    net = models["student"]
    result = {}
    if a is not None:
        result["A"] = supervised(net, a, T["lambda_a"])
    if c is not None:
        result["C"] = supervised(net, c, T["lambda_c"] if a is not None else 1.0)
    if "teacher" in models:
        x, _, v = c
        q, reliable, stats = uncertainty_target(
            models["teacher"],
            x,
            v,
            T["weak_predictions"],
            T["confidence_threshold"],
            T["uncertainty_threshold"],
        )
        u = masked_bce(net(appearance(x, 0.12)), q, reliable)
        weight = T["lambda_u"] * min((step - 1) / T["u_ramp_steps"], 1.0)
        (weight * u).backward()
        result.update(U=float(u.detach()), lambda_u=weight, **stats)
    return result


def schedule(n, count, seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(n) for _ in range((count + n - 1) // n)])[
        :count
    ]


def train(job, stop_at=None):
    version = verify_inputs()
    seed_everything(CFG["seed"])
    path = folder(job)
    path.mkdir(exist_ok=True, parents=True)
    total = budget(job)
    joint = job in JOINT
    warm = job in WARM
    deps = {}
    pool = rows(DATA / "pairs.jsonl") if not warm else []
    if joint or job == "E2":
        lock = read(folder("lock_Y") / "complete.json")
        deps["Y"] = sha256(YDIR / "manifest.jsonl")
        check(lock["manifest"] == deps["Y"], "Y 清单变更")
        y = rows(YDIR / "manifest.jsonl")
        check(
            [r["sample_id"] for r in y] == [r["sample_id"] for r in pool],
            "源 ID 顺序不一致",
        )
        pool = y
    if warm or joint:
        labels = read(DATA / "labels.json")
        split = read(DATA / "splits.json")[job.removeprefix("warm_")]
        manual = [labels[k] for k in split["train"]]
        val = [labels[k] for k in split["val"]]
        order_a = schedule(len(manual), total, 2027)
    if job == "G0":
        models = {
            "g0": InitialGenerator(CFG).to(DEVICE),
            "d": make_discriminator(CFG).to(DEVICE),
        }
    elif job == "Bridge":
        g0 = freeze(load_net("G0", "g0", InitialGenerator(CFG)))
        deps["G0"] = read(folder("G0") / "complete.json")["last_sha"]
        models = {"bridge": bridge_model().to(DEVICE)}
    else:
        student = SegmentationCore(CFG).to(DEVICE)
        models = {"student": student}
        if joint:
            load_net("warm_" + job, "student", student, True)
            deps["warmup"] = read(folder("warm_" + job) / "complete.json")["best_sha"]
            models["teacher"] = make_teacher(student)
    lr = {
        "student": T["warmup_lr" if warm else "student_lr"],
        "d": T["discriminator_lr"],
        "g0": T["g0_lr"],
        "bridge": T["bridge_lr"],
    }
    opts = {
        k: torch.optim.Adam(m.parameters(), lr=lr[k])
        for k, m in models.items()
        if k != "teacher"
    }
    initial = {k: model_fingerprint(m) for k, m in models.items()}
    if job == "E2":
        check(
            initial == read(folder("E1") / "complete.json")["initial"],
            "E1、E2 初始化不同",
        )
    offset, best, best_step = 0, -1.0, 0
    last = path / "last.pt"
    logpath = path / "training.jsonl"
    if last.exists():
        old = torch.load(last, map_location="cpu", weights_only=False)
        check(
            (old["job"], old["version"], old["deps"], old["initial"])
            == (job, version, deps, initial),
            "恢复来源不一致",
        )
        for k, m in models.items():
            m.load_state_dict(old["models"][k])
        for k, opt in opts.items():
            opt.load_state_dict(old["optimizers"][k])
        restore_rng(old["rng"])
        offset, best, best_step = old["step"], old["best"], old["best_step"]
        del old
    if logpath.exists():
        with logpath.open("rb+") as f:
            for i in range(offset):
                check(json.loads(f.readline())["step"] == i + 1, "日志缺步")
            f.truncate(f.tell())
    if pool:
        order = schedule(N, total, 2026)
    flips = np.random.default_rng(2028).integers(0, 2, total)
    flips_a = np.random.default_rng(2029).integers(0, 2, total)
    start = time.monotonic()
    progress(job, offset, start, offset)
    with logpath.open("a", buffering=1) as log:
        for idx in range(offset, total):
            step = idx + 1
            entry = dict(step=step)
            a = c = None
            if warm or joint:
                r = manual[order_a[idx]]
                entry.update(a=r["sample_id"], flip_a=bool(flips_a[idx]))
                a = tensor(r, entry["flip_a"])
            if pool:
                row = pool[order[idx]]
                entry.update(sid=row["sample_id"], flip=bool(flips[idx]))
                c = tensor(row, entry["flip"])
            for k, opt in opts.items():
                models[k].train()
                opt.zero_grad(set_to_none=True)
            if job == "G0":
                losses = g0_step(models, *c)
            elif job == "Bridge":
                losses = bridge_step(models["bridge"], g0, c[0], c[1], entry["sid"])
            else:
                losses = student_step(models, a, c, step)
            entry.update(losses)
            entry["grad"] = {
                k: float(
                    torch.nn.utils.clip_grad_norm_(
                        models[k].parameters(),
                        T["gradient_clip"],
                        error_if_nonfinite=True,
                    )
                )
                for k in opts
            }
            for opt in opts.values():
                opt.step()
            if joint:
                update_ema(student, models["teacher"], T["ema_decay"])
            if (joint or warm) and (step % T["validate_every"] == 0 or step == total):
                score = validate_student(student, val, 256, DEVICE, 0.5)
                entry["val_dice"] = score
                if warm and score > best:
                    best, best_step = score, step
                    save(
                        path / "best.pt",
                        dict(
                            job=job,
                            version=version,
                            step=step,
                            models={"student": student.state_dict()},
                        ),
                    )
            log.write(json.dumps(entry, allow_nan=False) + "\n")
            if step % T["checkpoint_every"] == 0 or step == total or stop_at == step:
                save(
                    last,
                    dict(
                        job=job,
                        version=version,
                        step=step,
                        initial=initial,
                        deps=deps,
                        models={k: m.state_dict() for k, m in models.items()},
                        rng=rng_state(),
                        optimizers={k: o.state_dict() for k, o in opts.items()},
                        best=best,
                        best_step=best_step,
                    ),
                )
            if step % 10 == 0 or step == total or step == offset + 1:
                progress(job, step, start, offset, loss=losses)
            if stop_at == step and step < total:
                return
    entries = rows(logpath)
    check(len(entries) == total, job + " 步数")
    info = dict(
        job=job,
        step=total,
        version=version,
        deps=deps,
        initial=initial,
        last_sha=sha256(last),
    )
    if pool:
        info["unique"] = len({r["sid"] for r in entries})
        check(info["unique"] == min(N, total), job + " 未覆盖全部 ID")
        info["sampling"] = fingerprint([(r["sid"], r["flip"]) for r in entries])
        if job == "E2":
            check(
                info["sampling"] == read(folder("E1") / "complete.json")["sampling"],
                "采样变化",
            )
    if warm:
        info.update(best=best, best_step=best_step, best_sha=sha256(path / "best.pt"))
    atomic_json(path / "complete.json", info)
