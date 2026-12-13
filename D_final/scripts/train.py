"""Train a Pix2Pix variant (A / B / C / final D and ablations) defined by a JSON config.

Features: mixed precision (CUDA), gradient accumulation, EMA generator, Pix2Pix linear LR decay,
topology-loss warm-up, validation every k epochs on the frozen validation split with a selection score
that is NOT IoU alone (0.4 IoU + 0.3 connection recall + 0.3 connection precision), early stopping,
best/last checkpoints, time-based checkpoints, automatic resume from <out>/last.pt, wall-clock budget
(--max-hours) to stop cleanly before a Kaggle/Colab session ends, CSV history and GPU-time accounting.

Usage:
  python scripts/train.py --config configs/D_final.json --data-root data/maps --splits splits/splits.json \
      --hsv configs/hsv_params.json --out runs/D_final --max-hours 8.5
  python scripts/train.py ... --smoke          # 2 short epochs on a few images (sanity check)
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from urbanmap.data import MapsDataset, load_pair, read_splits, resize  # noqa: E402
from urbanmap.hsv import HSVParams, road_mask_np, road_prob_torch  # noqa: E402
from urbanmap.infer import run_pipeline  # noqa: E402
from urbanmap.losses import (GANLoss, edge_loss, focal_loss, soft_cldice_loss, soft_dice_loss,  # noqa: E402
                             tversky_loss)
from urbanmap.metrics import all_scores  # noqa: E402
from urbanmap.models import build_discriminator, build_generator, count_params  # noqa: E402

DEFAULTS = dict(
    name="run", generator="unet_256", norm_g="batch", ngf=64, ndf=64, norm_d="batch", spectral_d=False,
    n_layers_d=3, gan_mode="vanilla", data_mode="resize", load_size=286, crop=256, scale_range=[256 / 600, 1.0],
    photo_strength=0.0, rot90=False, epochs=100, n_epochs_decay=0, lr_g=2e-4, lr_d=2e-4, beta1=0.5,
    batch_size=4, accum=1, amp=True, ema=0.0, grad_clip=10.0,
    lambdas=dict(gan=1.0, l1=100.0, edge=0.0, cldice=0.0, dice=0.0, tversky=0.0, focal=0.0),
    tversky_alpha=0.5, tversky_beta=0.5, cldice_iters=10, topo_warmup_epochs=0,
    eval_every=5, eval_n=0, patience=6, infer_scale=256 / 600, eval_size=256, tol=3.0, seed=42,
    ckpt_minutes=30,
)


def merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


@torch.no_grad()
def ema_update(ema, model, decay):
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)
    for be, bm in zip(ema.buffers(), model.buffers()):
        be.copy_(bm)


@torch.no_grad()
def validate(G, files, hsv, cfg, device, n_pairs=100):
    G.eval()
    rows = []
    for f in files:
        a, m = load_pair(f)
        gt = road_mask_np(resize(m, cfg["eval_size"]), hsv)
        out = run_pipeline(G, cfg, a, hsv, scale=cfg["infer_scale"], device=device,
                           out_size=(cfg["eval_size"], cfg["eval_size"]))
        rows.append(all_scores(out["mask"], gt, tol=cfg["tol"], n_pairs=n_pairs))
    G.train()
    keys = ["iou", "f1", "precision", "recall", "conn_recall", "conn_precision", "ruptures_per_100px", "false_road_len_px"]
    res = {k: float(np.nanmean([r[k] for r in rows])) for k in keys}
    cr = 0.0 if math.isnan(res["conn_recall"]) else res["conn_recall"]
    cp = 0.0 if math.isnan(res["conn_precision"]) else res["conn_precision"]
    res["select"] = 0.4 * res["iou"] + 0.3 * cr + 0.3 * cp
    return res


def save(path, state):
    tmp = str(path) + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--hsv", default="configs/hsv_params.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-hours", type=float, default=0)
    ap.add_argument("--init-from", default="", help="fine-tune: initialise G (and D if present) from a checkpoint")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = merge(DEFAULTS, json.loads(Path(args.config).read_text(encoding="utf-8")))
    if args.smoke:
        cfg.update(epochs=2, n_epochs_decay=0, eval_every=1, eval_n=4, batch_size=2, topo_warmup_epochs=0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seed_all(cfg["seed"])
    device = torch.device(args.device)
    use_amp = cfg["amp"] and device.type == "cuda"
    hsv = HSVParams.load(args.hsv)
    cfg["hsv"] = hsv.__dict__.copy()
    splits = read_splits(args.splits, args.data_root)
    tr_files, va_files = splits["train"], splits["val"]
    if args.smoke:
        tr_files, va_files = tr_files[:8], va_files[:4]
    if cfg["eval_n"]:
        va_files = va_files[: cfg["eval_n"]]
    ds = MapsDataset(tr_files, hsv, mode=cfg["data_mode"], train=True, crop=cfg["crop"], load_size=cfg["load_size"],
                     scale_range=tuple(cfg["scale_range"]), photo_strength=cfg["photo_strength"], rot90=cfg["rot90"],
                     seed=cfg["seed"])
    dl = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=args.workers, drop_last=True,
                    pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)

    G, D = build_generator(cfg).to(device), build_discriminator(cfg).to(device)
    G_ema = copy.deepcopy(G).eval() if cfg["ema"] > 0 else None
    optG = torch.optim.Adam(G.parameters(), lr=cfg["lr_g"], betas=(cfg["beta1"], 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=cfg["lr_d"], betas=(cfg["beta1"], 0.999))
    n_const, n_decay = cfg["epochs"], cfg["n_epochs_decay"]

    def lr_lambda(ep):
        return 1.0 if ep < n_const else max(0.0, 1.0 - (ep - n_const + 1) / float(n_decay + 1))

    schG = torch.optim.lr_scheduler.LambdaLR(optG, lr_lambda)
    schD = torch.optim.lr_scheduler.LambdaLR(optD, lr_lambda)
    scG = torch.amp.GradScaler("cuda", enabled=use_amp)
    scD = torch.amp.GradScaler("cuda", enabled=use_amp)
    gan = GANLoss(cfg["gan_mode"]).to(device)
    L = cfg["lambdas"]
    state = dict(epoch=0, best=-1.0, best_epoch=-1, bad=0, gpu_seconds=0.0)

    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        G.load_state_dict(ck["G"]); D.load_state_dict(ck["D"])
        optG.load_state_dict(ck["optG"]); optD.load_state_dict(ck["optD"])
        schG.load_state_dict(ck["schG"]); schD.load_state_dict(ck["schD"])
        scG.load_state_dict(ck["scG"]); scD.load_state_dict(ck["scD"])
        if G_ema is not None and ck.get("G_ema"):
            G_ema.load_state_dict(ck["G_ema"])
        state = ck["state"]
        random.setstate(ck["rng"]["py"]); np.random.set_state(ck["rng"]["np"]); torch.set_rng_state(ck["rng"]["torch"])
        print(f"RESUMED from {last} at epoch {state['epoch']} (best {state['best']:.4f} @ {state['best_epoch']})")
    elif args.init_from:
        ck = torch.load(args.init_from, map_location=device, weights_only=False)
        g_sd = ck.get("G_ema") or ck.get("G") or ck
        r = G.load_state_dict(g_sd, strict=False)
        print(f"init G from {args.init_from}: missing={len(r.missing_keys)} unexpected={len(r.unexpected_keys)}")
        if isinstance(ck, dict) and "D" in ck:
            D.load_state_dict(ck["D"], strict=False)
        if G_ema is not None:
            G_ema.load_state_dict(G.state_dict())
        cfg["init_from"] = str(args.init_from)

    (out / "config_resolved.json").write_text(json.dumps(cfg, indent=1, default=str), encoding="utf-8")
    print(f"G={cfg['generator']} params={count_params(G)/1e6:.2f}M  D params={count_params(D)/1e6:.2f}M  "
          f"train={len(ds)} val={len(va_files)} device={device} amp={use_amp}")
    hist_path = out / "history.csv"
    t_start = time.time()
    last_ckpt = time.time()
    total_epochs = n_const + n_decay

    def make_state():
        return dict(cfg=cfg, G=G.state_dict(), D=D.state_dict(), G_ema=G_ema.state_dict() if G_ema else None,
                    optG=optG.state_dict(), optD=optD.state_dict(), schG=schG.state_dict(), schD=schD.state_dict(),
                    scG=scG.state_dict(), scD=scD.state_dict(), state=state,
                    rng=dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state()))

    stop_reason = "completed"
    while state["epoch"] < total_epochs:
        if state["bad"] >= cfg["patience"]:
            stop_reason = "already early-stopped (resumed run)"
            break
        ep = state["epoch"]
        ep_t0 = time.time()
        sums, n = {}, 0
        topo_on = ep >= cfg["topo_warmup_epochs"]
        optG.zero_grad(set_to_none=True); optD.zero_grad(set_to_none=True)
        for it, batch in enumerate(dl):
            A, B, M = batch["A"].to(device, non_blocking=True), batch["B"].to(device, non_blocking=True), batch["M"].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                fake = G(A)
                # ---- D
                d_fake = D(torch.cat([A, fake.detach()], 1))
                d_real = D(torch.cat([A, B], 1))
                lossD = 0.5 * (gan(d_fake, False) + gan(d_real, True))
            scD.scale(lossD / cfg["accum"]).backward()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                d_fake_g = D(torch.cat([A, fake], 1))
                parts = dict(gan=gan(d_fake_g, True), l1=torch.nn.functional.l1_loss(fake.float(), B.float()))
            if L.get("edge", 0) > 0:
                parts["edge"] = edge_loss(fake.float(), B.float())
            if topo_on and any(L.get(k, 0) > 0 for k in ("cldice", "dice", "tversky", "focal")):
                p = road_prob_torch(fake.float(), hsv)
                if L.get("cldice", 0) > 0:
                    parts["cldice"] = soft_cldice_loss(p, M, cfg["cldice_iters"])
                if L.get("dice", 0) > 0:
                    parts["dice"] = soft_dice_loss(p, M)
                if L.get("tversky", 0) > 0:
                    parts["tversky"] = tversky_loss(p, M, cfg["tversky_alpha"], cfg["tversky_beta"])
                if L.get("focal", 0) > 0:
                    parts["focal"] = focal_loss(p, M)
            lossG = sum(L.get(k, 1.0) * v for k, v in parts.items())
            # D must not receive gradients from the G step
            for prm in D.parameters():
                prm.requires_grad_(False)
            scG.scale(lossG / cfg["accum"]).backward()
            for prm in D.parameters():
                prm.requires_grad_(True)
            if (it + 1) % cfg["accum"] == 0:
                scD.step(optD); scD.update(); optD.zero_grad(set_to_none=True)
                if cfg["grad_clip"]:
                    scG.unscale_(optG)
                    torch.nn.utils.clip_grad_norm_(G.parameters(), cfg["grad_clip"])
                scG.step(optG); scG.update(); optG.zero_grad(set_to_none=True)
                state["step"] = state.get("step", 0) + 1
                if G_ema is not None:
                    # EMA warm-up: early on the average must not be dominated by the random initialisation
                    ema_update(G_ema, G, min(cfg["ema"], (1 + state["step"]) / (10 + state["step"])))
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + float(v.detach())
            sums["D"] = sums.get("D", 0.0) + float(lossD.detach())
            n += 1
            if not math.isfinite(float(lossG.detach())):
                raise RuntimeError(f"non-finite generator loss at epoch {ep} iter {it}: {parts}")
            if time.time() - last_ckpt > cfg["ckpt_minutes"] * 60:
                save(last, make_state()); last_ckpt = time.time()
        schG.step(); schD.step()
        ep_time = time.time() - ep_t0
        if device.type == "cuda":
            state["gpu_seconds"] += ep_time
        state["epoch"] = ep + 1
        row = dict(epoch=ep + 1, seconds=round(ep_time, 1), lr=optG.param_groups[0]["lr"],
                   **{f"loss_{k}": round(v / max(n, 1), 5) for k, v in sums.items()})
        if (ep + 1) % cfg["eval_every"] == 0 or ep + 1 == total_epochs:
            Gv = G_ema if G_ema is not None else G
            res = validate(Gv, va_files, hsv, cfg, device)
            row.update({f"val_{k}": round(v, 5) for k, v in res.items()})
            if res["select"] > state["best"]:
                state.update(best=res["select"], best_epoch=ep + 1, bad=0)
                save(out / "best.pt", dict(cfg=cfg, G=G.state_dict(), G_ema=G_ema.state_dict() if G_ema else None,
                                           D=D.state_dict(), epoch=ep + 1, val=res))
            else:
                state["bad"] += 1
            print(f"epoch {ep+1}/{total_epochs} {ep_time:.0f}s  val IoU={res['iou']:.4f} F1={res['f1']:.4f} "
                  f"connR={res['conn_recall']:.3f} connP={res['conn_precision']:.3f} select={res['select']:.4f} "
                  f"(best {state['best']:.4f} @ {state['best_epoch']})", flush=True)
        else:
            print(f"epoch {ep+1}/{total_epochs} {ep_time:.0f}s  " + " ".join(f"{k}={v}" for k, v in row.items() if k.startswith("loss_")), flush=True)
        # full history kept in the resumable state and rewritten each epoch (columns vary between epochs)
        state.setdefault("history", []).append(row)
        cols = []
        for r in state["history"]:
            cols += [k for k in r if k not in cols]
        with open(hist_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(state["history"])
        save(last, make_state()); last_ckpt = time.time()
        if state["bad"] >= cfg["patience"]:
            stop_reason = f"early stopping (no improvement for {cfg['patience']} evaluations)"
            break
        if args.max_hours and (time.time() - t_start) / 3600 > args.max_hours:
            stop_reason = "time budget reached - rerun the same command to resume"
            break
    summary = dict(stop_reason=stop_reason, epochs_done=state["epoch"], best_select=state["best"],
                   best_epoch=state["best_epoch"], gpu_hours=round(state["gpu_seconds"] / 3600, 3))
    (out / "train_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
