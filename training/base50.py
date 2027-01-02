"""Nivalis Base 50M: pilot on random data or launch real pretraining."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

PROFILE = dict(vocab_size=8192, context=8192, dim=512, layers=12,
               heads=8, kv_heads=2, hidden=2048)
LENGTH = 512
BATCH = 1
ACCUM = 4
ROOT = Path(__file__).resolve().parent.parent


def pilot(args):
    import resource
    import torch
    from core.nexa import Nexa, NexaConfig

    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    model = Nexa(NexaConfig(**PROFILE)).train()
    if args.blocked:
        from core.nexa import enable_blocked_training
        enable_blocked_training(model)
    elif args.fast:
        from core.nexa import enable_fast_training
        enable_fast_training(model, LENGTH, BATCH)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    parameters = sum(p.numel() for p in model.parameters())
    print(f"Nivalis Base 50M | parameters: {parameters:,} | threads: {args.threads}", flush=True)

    def step():
        optimizer.zero_grad(set_to_none=True)
        for _ in range(ACCUM):
            ids = torch.randint(PROFILE["vocab_size"], (BATCH, LENGTH+1))
            _, loss, _ = model(ids[:, :-1], ids[:, 1:])
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            (loss / ACCUM).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()

    print("Warmup (one optimizer step)...", flush=True)
    step()
    times = []
    tokens = BATCH * LENGTH * ACCUM
    for i in range(args.steps):
        start = time.perf_counter()
        step()
        elapsed = time.perf_counter() - start
        times.append(elapsed)
        print(f"Step {i+1}/{args.steps}: {tokens/elapsed:.1f} tok/s | {elapsed:.2f}s", flush=True)
    rate = tokens / statistics.median(times)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
    report = dict(fast=args.fast, blocked=args.blocked, format="nexa-base50-pilot-v1", config=PROFILE, parameters=parameters,
                  threads=args.threads, batch=BATCH, length=LENGTH, accum=ACCUM,
                  step_seconds=times, train_tok_s=rate, peak_rss_mib=rss,
                  fp32_weights_mib=parameters*4/1024**2,
                  projected_hours={str(n):n/rate/3600 for n in (1000000,10000000,100000000,1000000000)},
                  notes="Synthetic CPU FP32; estimates exclude data loading, evaluation, checkpointing and sustained thermal effects.")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(f"Median: {rate:.1f} tok/s | peak RSS: {rss:.1f} MiB", flush=True)
    print(f"Saved: {args.report}")


def train(args):
    from tokenizer.byte_bpe import ByteBPE
    tok = ByteBPE.load(args.tokenizer)
    if tok.vocab_size != PROFILE["vocab_size"]:
        raise SystemExit(f"Expected {PROFILE['vocab_size']} tokenizer entries, got {tok.vocab_size}")
    if not args.train.is_file() or not args.val.is_file():
        raise SystemExit("Training and validation corpus files are required")
    cmd = [sys.executable, "-m", "training.train_nexa",
           "--train", str(args.train.resolve()), "--val", str(args.val.resolve()),
           "--tokenizer", str(args.tokenizer.resolve()), "--out", str(args.out.resolve()),
           "--steps", str(args.steps), "--threads", str(args.threads),
           "--length", str(LENGTH), "--batch", str(BATCH), "--accum", str(ACCUM),
           "--warmup", str(min(100,max(1,args.steps//10))),
           "--eval-every", str(min(100,args.steps)), "--lr", "0.0003",
           "--max-minutes", str(args.max_minutes), "--save-every", str(args.save_every)]
    for key in ("context","dim","layers","heads","kv_heads","hidden"):
        cmd += ["--"+key.replace("_","-"), str(PROFILE[key])]
    if args.fast:
        cmd.append("--fast")
    if args.blocked:
        cmd.append("--blocked")
    if args.resume:
        cmd.append("--resume")
    # Replace launcher so Ctrl+C reaches the trainer directly.
    import os
    os.chdir(ROOT)
    os.execv(sys.executable, cmd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode",required=True)
    p = sub.add_parser("pilot",help="Measure training without real datasets or checkpoint writes")
    p.add_argument("--steps",type=int,default=3)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--report",type=Path,default=Path("logs/base50_pilot.json"))
    t = sub.add_parser("train",help="Explicitly start real pretraining")
    t.add_argument("--steps",type=int,required=True)
    t.add_argument("--threads",type=int,default=2)
    t.add_argument("--train",type=Path,default=Path("data/train.txt"))
    t.add_argument("--val",type=Path,default=Path("data/val.txt"))
    t.add_argument("--tokenizer",type=Path,default=Path("checkpoints/base50/tokenizer.json"))
    t.add_argument("--out",type=Path,default=Path("checkpoints/base50"))
    t.add_argument("--resume",action="store_true")
    t.add_argument("--max-minutes",type=float,default=0)
    t.add_argument("--save-every",type=int,default=25)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--fast", action="store_true", help="Checked SDPA and cached RoPE")
    modes.add_argument("--compare", action="store_true", help="Benchmark both modes in separate processes")
    train_modes = t.add_mutually_exclusive_group()
    for group in (modes, train_modes):
        group.add_argument("--blocked", action="store_true", help="Blockwise attention without SDPA")
    train_modes.add_argument("--fast", action="store_true", help="Checked SDPA and cached RoPE")
    args = parser.parse_args()
    if min(args.steps,args.threads)<1:
        parser.error("Steps and threads must be positive")
    if args.mode=="pilot":
        if args.compare:
            rates = []
            for name in ("reference", "fast"):
                path = args.report.with_name(f"{args.report.stem}_{name}.json")
                cmd = [sys.executable, "-m", "training.base50", "pilot",
                       "--threads", str(args.threads), "--steps", str(args.steps),
                       "--report", str(path)]
                if name == "fast":
                    cmd.append("--fast")
                print(f"Benchmark: {name}", flush=True)
                subprocess.run(cmd, check=True)
                rates.append(json.loads(path.read_text(encoding="utf-8"))["train_tok_s"])
            print(f"Reference: {rates[0]:.1f} tok/s | Fast: {rates[1]:.1f} tok/s "
                  f"| Ratio: {rates[1]/rates[0]:.2f}x")
        else:
            pilot(args)
    else:
        sys.exit(train(args))


if __name__=="__main__":
    main()
