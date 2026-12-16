"""Teach the COCO Faster R-CNN (MobileNetV3-Large-320-FPN) the class 'vegetable' (index 91).

Two stages (LP-FT):
  stage 1 (LP): only the box predictor trains (cls_score + bbox_pred).
  stage 2 (FT): RPN + RoI heads + FPN + the last --ft_body_layers backbone blocks train,
                unless --surgical, in which case only the RoI box head + predictor train.
Arms are presets of three switches (each arm changes one thing relative to A):
  A  naive LP-FT                    : no switches. Unlabelled COCO objects in vegetable photos
                                      are treated as background -> the forgetting trap.
  B  protected old slots            : --protect  (old classes' predictor rows get zero gradient
                                      and no weight decay; background row still trains)
  C  pseudo-label replay            : --replay   (base model's own detections >= --pl_thresh are
                                      added as targets, plus the dropped carrot/broccoli photos
                                      with their real carrot/broccoli labels)
  D  surgical stage 2               : --protect --surgical
  E  replay + COCO negatives        : --replay plus food-free COCO train2017 photos (prepare_negatives.py)
                                      whose only targets are the base model's own pseudo-labels, so
                                      the new class sees non-food objects that are not 'vegetable'.
LR sweep: --lr_sweep 0.001,0.003,0.01 trains each LR for --sweep_frac of the schedule, picks the
LR by --select: 'val_ap' (best val AP@0.5) or 'constrained' (best val AP@0.5 among LRs whose
dev-photo survival >= --min_survival; if none qualifies, the LR with the highest survival, flagged).
Budget guard: the run is timed on this machine first; it refuses to start if the projection
exceeds --budget_minutes unless --yes is given.
  python train.py --arm A --smoke
  python train.py --arm C --lr_sweep 0.001,0.003,0.01 --budget_minutes 90
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from adapter.adapter import add_class, detect, load_base, protect_old_slots
from common import load_image, pick_device, save_ckpt, write_json
from data.dataset import VEGETABLE_ID, VegDataset, collate, item_path, load_split
from eval_m1 import m1_ap
from eval_m2 import photos, survival
from timing import measure, project_minutes

ARMS = {"A": {"protect": False, "replay": False, "surgical": False, "negatives": False},
        "B": {"protect": True, "replay": False, "surgical": False, "negatives": False},
        "C": {"protect": False, "replay": True, "surgical": False, "negatives": False},
        "D": {"protect": True, "replay": False, "surgical": True, "negatives": False},
        "E": {"protect": False, "replay": True, "surgical": False, "negatives": True}}


def set_trainable(model, stage: str, surgical: bool, ft_body_layers: int):
    for p in model.parameters():
        p.requires_grad = False
    mods = [model.roi_heads.box_predictor]
    if stage == "ft":
        mods.append(model.roi_heads.box_head)
        if not surgical:
            mods += [model.rpn, model.backbone.fpn]
            body = list(model.backbone.body.children())
            mods += body[len(body) - ft_body_layers:] if ft_body_layers else []
    for m in mods:
        for p in m.parameters():
            p.requires_grad = True


def make_pseudo_labels(base, items, root, device, thresh) -> dict:
    """file -> (boxes, labels) of base-model detections >= thresh not overlapping GT vegetables."""
    from torchvision.ops import box_iou
    out = {}
    dets = detect(base, [load_image(item_path(it, root)) for it in items], device=device)
    for it, d in zip(items, dets):
        keep = d["scores"] >= thresh
        b, lab = d["boxes"][keep], d["labels"][keep]
        if it["boxes"] and len(b):
            ov = box_iou(b, torch.tensor(it["boxes"], dtype=torch.float32)).max(1).values
            b, lab = b[ov <= 0.5], lab[ov <= 0.5]
        out[it["file"]] = (b.tolist(), lab.tolist())
    return out


def run_stage(model, loader, params_groups, epochs, lr, device, max_iters=None, log=None):
    opt = torch.optim.SGD(params_groups, lr=lr, momentum=0.9)
    total = max(1, max_iters or int(epochs * len(loader)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / max(1, min(100, total // 10))) * 0.5 * (1 + math.cos(math.pi * i / total)))
    model.train()
    it = 0
    while it < total:
        for imgs, tgts in loader:
            imgs = [x.to(device) for x in imgs]
            tgts = [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in t.items()} for t in tgts]
            losses = model(imgs, tgts)
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at iter {it}: {losses}")
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if log is not None and (it % 20 == 0 or it == total - 1):
                log.append({"iter": it, "loss": float(loss), **{k: float(v) for k, v in losses.items()}})
                print(f"  iter {it}/{total} loss {float(loss):.4f}", flush=True)
            it += 1
            if it >= total:
                break


def param_groups(model, protect: bool, wd: float):
    pred = {id(p) for p in model.roi_heads.box_predictor.parameters()}
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not protect:
        return [{"params": trainable, "weight_decay": wd}]
    return [{"params": [p for p in trainable if id(p) not in pred], "weight_decay": wd},
            {"params": [p for p in trainable if id(p) in pred], "weight_decay": 0.0}]


def train_one(cfg, base, train_items, extra, a, device, lr, frac=1.0, out=None):
    model = add_class(copy.deepcopy(base), init=a.init)
    hooks = protect_old_slots(model) if cfg["protect"] else []
    ds = VegDataset(train_items, a.root, train=True, seed=a.seed, extra=extra)
    g = torch.Generator().manual_seed(a.seed)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=True, collate_fn=collate,
                        num_workers=a.workers, generator=g)
    log = []
    for stage, ep in (("lp", a.lp_epochs), ("ft", a.ft_epochs)):
        set_trainable(model, stage, cfg["surgical"], a.ft_body_layers)
        print(f"[{stage}] lr={lr} epochs={ep * frac:g} trainable params="
              f"{sum(p.numel() for p in model.parameters() if p.requires_grad)}")
        run_stage(model, loader, param_groups(model, cfg["protect"], a.wd), ep * frac,
                  lr if stage == "lp" else lr * a.ft_lr_mult, device, a.max_iters, log)
    for h in hooks:
        h.remove()
    model.eval()
    return model, log


def evaluate(model, val_items, a, device, base_dev_dets, dev_imgs):
    ap = m1_ap(model, val_items, a.root, device)
    s = survival(base_dev_dets, detect(model, dev_imgs, device=device))
    return {"val_AP50": ap, "dev_survival": s["survival_rate"], "dev_vegetable_fp": s["new_class_dets_on_food_free_photos"]}


def select_lr(sweep: list[dict], rule: str, min_survival: float):
    ok = [r for r in sweep if not math.isnan(r["val_AP50"])]
    if not ok:
        return sweep[0]["lr"], {"rule": rule, "note": "no finite val AP; first LR used"}
    if rule == "val_ap":
        return max(ok, key=lambda r: r["val_AP50"])["lr"], {"rule": rule}
    eligible = [r for r in ok if r["dev_survival"] >= min_survival]
    if eligible:
        return max(eligible, key=lambda r: r["val_AP50"])["lr"], {
            "rule": rule, "min_survival": min_survival, "eligible_lrs": [r["lr"] for r in eligible], "fallback": False}
    return max(ok, key=lambda r: r["dev_survival"])["lr"], {
        "rule": rule, "min_survival": min_survival, "eligible_lrs": [], "fallback": True,
        "note": "no LR met the survival floor; picked the LR with the highest dev survival"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--splits", type=Path, default=Path("outputs/dataset/splits.json"))
    ap.add_argument("--root", type=Path, default=Path("data/raw/v5"))
    ap.add_argument("--m2_manifest", type=Path, default=Path("data/m2/manifest.json"))
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument("--init", default=None, help="default: chosen init from outputs/identity/identity.json")
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--lr_sweep", type=str, default="")
    ap.add_argument("--sweep_frac", type=float, default=0.25)
    ap.add_argument("--ft_lr_mult", type=float, default=0.1)
    ap.add_argument("--lp_epochs", type=float, default=3)
    ap.add_argument("--ft_epochs", type=float, default=9)
    ap.add_argument("--ft_body_layers", type=int, default=3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--pl_thresh", type=float, default=0.5)
    ap.add_argument("--neg_manifest", type=Path, default=Path("data/neg/manifest.json"))
    ap.add_argument("--select", choices=["val_ap", "constrained"], default="val_ap")
    ap.add_argument("--min_survival", type=float, default=0.6)
    ap.add_argument("--max_iters", type=int, default=None, help="cap iterations per stage (debug)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--budget_minutes", type=float, default=10)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.splits, a.root = Path("outputs/smoke/dataset/splits.json"), Path("outputs/smoke/raw")
        a.m2_manifest, a.out = Path("outputs/smoke/m2/manifest.json"), Path("outputs/smoke/runs")
        a.neg_manifest = Path("outputs/smoke/neg/manifest.json")
        a.max_iters, a.batch_size, a.workers = 2, 2, 0
        a.lr_sweep = a.lr_sweep or "0.003,0.01"
    if a.init is None:
        idp = Path("outputs/identity/identity.json")
        a.init = json.loads(idp.read_text())["chosen"] if idp.exists() else "small_normal"
    cfg = ARMS[a.arm]
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = pick_device(a.device)

    train_items = load_split(a.splits, "train")
    val_items = load_split(a.splits, "val")
    if cfg["replay"]:
        train_items = train_items + load_split(a.splits, "armC_extra")
    n_neg = 0
    if cfg["negatives"]:
        man = json.loads(a.neg_manifest.read_text())
        neg_dir = a.neg_manifest.parent / "images"
        negs = [{"file": f"coco_neg/{x['file']}", "abs_path": str(neg_dir / x["file"]), "boxes": [], "labels": []}
                for x in man["images"]]
        n_neg = len(negs)
        train_items = train_items + negs
    lrs = [float(x) for x in a.lr_sweep.split(",") if x] or [a.lr]

    # ---- budget guard -------------------------------------------------------------------
    t = measure(device, a.batch_size, steps=1 if a.smoke else 3)
    epochs_total = (a.lp_epochs + a.ft_epochs) * ((a.sweep_frac * len(lrs) if len(lrs) > 1 else 0) + 1)
    n_eval = (len(val_items) + 20) * (len(lrs) + 1) + (len(train_items) if cfg["replay"] else 0)
    if a.max_iters:
        minutes = (2 * a.max_iters * (len(lrs) + 1) * t["sec_per_train_step"] + n_eval * t["sec_per_infer_image"]) / 60
    else:
        minutes = project_minutes(t, len(train_items), epochs_total, n_eval)
    print(f"timing on {t['device']}: {t['sec_per_train_step']:.3f} s/step (bs {a.batch_size}); "
          f"projected {minutes:.1f} min for arm {a.arm}, LRs {lrs}")
    if minutes > a.budget_minutes and not a.yes:
        sys.exit(f"REFUSING: projected {minutes:.1f} min > --budget_minutes {a.budget_minutes}. "
                 "Pass --yes or raise --budget_minutes.")

    base = load_base(device)
    dev_imgs = [load_image(p) for p in photos(a.m2_manifest, "dev")]
    base_dev = detect(base, dev_imgs, device=device)
    extra = make_pseudo_labels(base, train_items, a.root, device, a.pl_thresh) if cfg["replay"] else {}
    run_dir = a.out / a.arm
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sweep = []
    if len(lrs) > 1:
        for lr in lrs:
            m, _ = train_one(cfg, base, train_items, extra, a, device, lr, frac=a.sweep_frac)
            r = {"lr": lr, **evaluate(m, val_items, a, device, base_dev, dev_imgs)}
            print(f"sweep {r}")
            sweep.append(r)
        best, selection = select_lr(sweep, a.select, a.min_survival)
        print(f"selection: {selection}")
    else:
        best, selection = lrs[0], {"rule": "single_lr"}
    model, log = train_one(cfg, base, train_items, extra, a, device, best)
    final = evaluate(model, val_items, a, device, base_dev, dev_imgs)
    meta = {"arm": a.arm, **cfg, "init": a.init, "lr": best, "label_index": VEGETABLE_ID, "n_negatives": n_neg,
            "selection": selection,
            "args": {k: str(v) for k, v in vars(a).items()}, "minutes": (time.time() - t0) / 60}
    save_ckpt(model, run_dir / "final.pt", meta)
    write_json(run_dir / "train_summary.json", {"meta": meta, "sweep": sweep, "final_val": final, "log": log,
                                                "n_pseudo_boxes": sum(len(v[0]) for v in extra.values())})
    print(f"final (val / dev photos): {final}\nsaved {run_dir / 'final.pt'}")


if __name__ == "__main__":
    main()
