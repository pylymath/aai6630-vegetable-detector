"""Measure seconds per training step and per inference image on this machine, and project
the wall time of a planned run. Used by train.py's budget guard.
  python timing.py --smoke
  python timing.py --batch_size 4 --n_train 2000 --epochs 12
"""
from __future__ import annotations

import argparse
import time

import torch

from adapter.adapter import add_class, load_base
from common import pick_device


def measure(device, batch_size=4, steps=3, size=(3, 480, 640)):
    m = add_class(load_base(device))
    m.train()
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=1e-4)
    imgs = [torch.rand(size, device=device) for _ in range(batch_size)]
    tg = [{"boxes": torch.tensor([[50.0, 50, 200, 200]], device=device),
           "labels": torch.tensor([91], device=device)} for _ in range(batch_size)]

    def step():
        loss = sum(m(imgs, tg).values())
        opt.zero_grad()
        loss.backward()
        opt.step()

    step()  # warm-up
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(steps):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_s = (time.perf_counter() - t) / steps
    m.eval()
    with torch.no_grad():
        m(imgs)
        t = time.perf_counter()
        for _ in range(steps):
            m(imgs)
        if device.type == "cuda":
            torch.cuda.synchronize()
    infer_s = (time.perf_counter() - t) / steps / batch_size
    return {"device": str(device), "batch_size": batch_size, "sec_per_train_step": train_s,
            "sec_per_infer_image": infer_s}


def project_minutes(t: dict, n_train: int, epochs: float, n_eval_images: int = 0) -> float:
    steps = epochs * -(-n_train // t["batch_size"])
    return (steps * t["sec_per_train_step"] + n_eval_images * t["sec_per_infer_image"]) / 60


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--n_train", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    t = measure(pick_device(a.device), a.batch_size, steps=1 if a.smoke else 5)
    print(t)
    if a.n_train:
        print(f"projected: {project_minutes(t, a.n_train, a.epochs):.1f} min for {a.epochs} epochs "
              f"of {a.n_train} images")


if __name__ == "__main__":
    main()
