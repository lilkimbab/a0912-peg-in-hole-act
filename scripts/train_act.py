"""Train ACT on precomputed image tokens (any device: --device auto picks cuda, xpu or cpu).

    uv run python scripts/train_act.py --feat-dir outputs/features/all_c4 --steps 15000 --batch 64 --name act_main
    # same command + --resume continues from <out>/last.pt after a crash (saved every --ckpt-every steps)
    uv run python scripts/train_act.py --feat-dir outputs/features/ep0-1_c1 --steps 1500 \
        --dropout 0 --no-aug --name overfit2                                   # overfit test
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from a0912sim.act import ACT, ACTConfig  # noqa: E402
from a0912sim.dataset import ChunkDataset  # noqa: E402
from a0912sim.device import pick_device  # noqa: E402


def img_batch(u8: torch.Tensor, gen: torch.Generator | None) -> torch.Tensor:
    """(B, cams, H, W, 3) uint8 -> (B, cams, 3, H, W) float [0, 1]; with gen: random shift of up to 4 px
    (replicate padding) and brightness / contrast +-20 %, independently per image."""
    B, Ncam, H, W, _ = u8.shape
    x = u8.permute(0, 1, 4, 2, 3).reshape(B * Ncam, 3, H, W).float() / 255.0
    if gen is not None:
        p = 4
        xp = F.pad(x, (p, p, p, p), mode="replicate")
        dx = torch.randint(0, 2 * p + 1, (B * Ncam,), generator=gen)
        dy = torch.randint(0, 2 * p + 1, (B * Ncam,), generator=gen)
        ar = torch.arange(H, device=x.device)
        rows = (dy.to(x.device)[:, None] + ar[None]).long()                     # (BN, H)
        cols = (dx.to(x.device)[:, None] + ar[None]).long()
        x = xp[torch.arange(B * Ncam, device=x.device)[:, None, None, None], torch.arange(3, device=x.device)[None, :, None, None],
               rows[:, None, :, None], cols[:, None, None, :]]
        b = (1 + (torch.rand(B * Ncam, 1, 1, 1, generator=gen) * 2 - 1) * 0.2).to(x.device)
        c = (1 + (torch.rand(B * Ncam, 1, 1, 1, generator=gen) * 2 - 1) * 0.2).to(x.device)
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - m) * c + m * b).clamp(0, 1)
    return x.reshape(B, Ncam, 3, H, W)


def mem_info(dev) -> str:
    """Device memory as the driver reports it (diagnostics for out-of-memory crashes on shared-memory GPUs)."""
    try:
        if dev.type == "xpu":
            free, total = torch.xpu.mem_get_info()
            return f"  | xpu free {free / 2**30:.2f}/{total / 2**30:.2f} GB, reserved {torch.xpu.memory_reserved() / 2**30:.2f} GB"
        if dev.type == "cuda":
            free, total = torch.cuda.mem_get_info()
            return f"  | cuda free {free / 2**30:.2f}/{total / 2**30:.2f} GB, reserved {torch.cuda.memory_reserved() / 2**30:.2f} GB"
    except Exception:  # noqa: BLE001 - diagnostics must never stop training
        pass
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", default=str(ROOT / "outputs" / "data" / "demos.hdf5"))
    ap.add_argument("--feat-dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--chunk", type=int, default=40)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--enc-layers", type=int, default=4)
    ap.add_argument("--dec-layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--kl-weight", type=float, default=10.0)
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | xpu")
    ap.add_argument("--sched", default="cosine", choices=["cosine", "const"])
    ap.add_argument("--ckpt-every", type=int, default=1000, help="overwrite <out>/last.pt for --resume")
    ap.add_argument("--ckpt-seconds", type=float, default=60.0,
                    help="also overwrite last.pt when this much time passed since the last save (0 = off); keeps a run "
                         "moving when crashes come faster than --ckpt-every steps")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt if it exists")
    ap.add_argument("--kp", type=int, default=0, help="keypoints per camera from a trainable CNN (0 = off)")
    ap.add_argument("--img-dir", default=None, help="raw image cache from cache_images.py (needed with --kp)")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out = ROOT / "outputs" / "checkpoints" / args.name
    out.mkdir(parents=True, exist_ok=True)

    assert (args.kp > 0) == (args.img_dir is not None), "--kp and --img-dir go together"
    ds = ChunkDataset(args.demos, args.feat_dir, args.chunk, use_aug=not args.no_aug, seed=args.seed,
                      img_dir=args.img_dir)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True,
                                     num_workers=0, generator=torch.Generator().manual_seed(args.seed))
    cfg = ACTConfig(chunk=args.chunk, d_model=args.d_model, enc_layers=args.enc_layers,
                    dec_layers=args.dec_layers, dropout=args.dropout, kl_weight=args.kl_weight,
                    ffn=4 * args.d_model, kp_per_cam=args.kp)
    dev = pick_device(args.device)
    with h5py.File(args.demos, "r") as f:       # the camera the demos were rendered with
        wrist_mount = json.loads(f.attrs["config"]).get("wrist_mount", "back")
    model = ACT(cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    def lr_factor(s):
        warm = min(1.0, (s + 1) / args.warmup)
        return warm if args.sched == "const" else warm * 0.5 * (1 + np.cos(np.pi * min(s, args.steps) / args.steps))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    print(f"device {dev}  samples {len(ds)}  episodes {len(ds.meta['episodes'])}  params {n_params / 1e6:.2f} M", flush=True)

    def save(tag):
        torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "cfg": cfg.to_dict(),
                    "stats": {k: v.tolist() for k, v in ds.stats.items()},
                    "args": vars(args), "feat_meta": {k: ds.meta[k] for k in ["encoder", "tokens", "feat_dim", "cams"]},
                    "step": step, "wrist_mount": wrist_mount}, out / f"{tag}.pt")

    def save_last():                     # full training state; written to a temp file first, then swapped in
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                    "torch_rng": torch.get_rng_state(), "ds_rng": ds.rng.bit_generator.state,
                    "dl_rng": dl.generator.get_state(), "resumes": resumes}, out / "last.tmp")
        os.replace(out / "last.tmp", out / "last.pt")

    aug_gen = torch.Generator().manual_seed(args.seed + 1)
    step, resumes = 0, 0
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["torch_rng"]); ds.rng.bit_generator.state = ck["ds_rng"]
        dl.generator.set_state(ck["dl_rng"])
        step, resumes = ck["step"], ck["resumes"] + 1
        del ck
        print(f"resumed from step {step} (resume #{resumes})", flush=True)
        if (out / "train_log.csv").exists():      # drop log rows of the discarded steps after the checkpoint
            with open(out / "train_log.csv", newline="") as f:
                rows = list(csv.reader(f))
            with open(out / "train_log.csv", "w", newline="") as f:
                csv.writer(f).writerows([rows[0]] + [r for r in rows[1:] if int(r[0]) <= step])
    new_log = step == 0 or not (out / "train_log.csv").exists()
    log = open(out / "train_log.csv", "w" if new_log else "a", newline="")
    w = csv.writer(log)
    if new_log:
        w.writerow(["step", "loss", "l1", "kl", "lr", "sec_per_step"])
    t0, t_last = time.time(), time.time()
    t_ckpt = time.time()
    run = {"loss": 0.0, "l1": 0.0, "kl": 0.0, "n": 0}
    model.train()
    while step < args.steps:
        for batch in dl:
            feats, state, act, pad = (x.to(dev) for x in batch[:4])
            imgs = None
            if args.kp > 0:
                imgs = img_batch(batch[4].to(dev), None if args.no_aug else aug_gen)
            loss, parts = model.loss(feats, state, act, pad, imgs)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            sched.step()
            step += 1
            run["loss"] += loss.item(); run["l1"] += parts["l1"]; run["kl"] += parts["kl"]; run["n"] += 1
            if step % args.log_every == 0 or step == args.steps:
                n = run["n"]
                sps = (time.time() - t_last) / n
                w.writerow([step, run["loss"] / n, run["l1"] / n, run["kl"] / n, sched.get_last_lr()[0], sps])
                log.flush()
                print(f"step {step:6d}  loss {run['loss'] / n:.4f}  l1 {run['l1'] / n:.4f}  kl {run['kl'] / n:.4f}"
                      f"  {sps:.3f} s/step  eta {(args.steps - step) * sps / 60:.0f} min{mem_info(dev)}", flush=True)
                run = {"loss": 0.0, "l1": 0.0, "kl": 0.0, "n": 0}
                t_last = time.time()
            if step % args.save_every == 0:
                save(f"step{step}")
            if step % args.ckpt_every == 0 or (args.ckpt_seconds > 0 and time.time() - t_ckpt > args.ckpt_seconds):
                save_last()
                t_ckpt = time.time()
            if step >= args.steps:
                break
    save("final")
    log.close()
    summary = {"name": args.name, "device": str(dev), "steps": step,
               "minutes_last_run": round((time.time() - t0) / 60, 1), "resumes": resumes,
               "params_M": round(n_params / 1e6, 2), "samples": len(ds)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
