"""Nivalis 1.0 base pretraining. Run from repository root with -m."""
import argparse
from array import array
from dataclasses import asdict
import hashlib
import math
from pathlib import Path
import time
import signal

import torch
from core.nexa import Nexa, NexaConfig
from tokenizer.byte_bpe import ByteBPE, PIECES


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_tokens(path, tokenizer, chunk_chars=262144):
    """Stream text without changing BPE piece boundaries across reads."""
    tail = ""
    with path.open(encoding="utf-8") as source:
        while True:
            chunk = source.read(chunk_chars)
            if not chunk:
                yield from tokenizer.encode_iter(tail)
                break
            text = tail + chunk
            prev = None
            for match in PIECES.finditer(text):
                if prev is not None:
                    yield from tokenizer.encode_iter(prev.group())
                prev = match
            tail = text[prev.start():] if prev is not None else text


def token_data(path, tokenizer, tokenizer_hash, cache_dir):
    key = hashlib.sha256((digest(path)+tokenizer_hash+"nexa-int32-v1").encode()).hexdigest()
    dest = cache_dir / (key+".bin")
    if not dest.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        with tmp.open("wb") as f:
            buf = array("i")
            if buf.itemsize != 4:
                raise RuntimeError("Expected 32-bit native integers")
            for token in file_tokens(path, tokenizer):
                buf.append(token)
                if len(buf) >= 65536:
                    buf.tofile(f)
                    buf = array("i")
            buf.tofile(f)
        tmp.replace(dest)
    size = dest.stat().st_size
    if size == 0 or size % 4:
        raise ValueError(f"Invalid token cache: {dest}")
    return torch.from_file(str(dest), shared=False, size=size//4, dtype=torch.int32), key


def batch(data, size, length, generator, device):
    start = torch.randint(len(data)-length, (size,), generator=generator)
    indices = start[:, None]+torch.arange(length)[None,:]
    return data[indices].long().to(device),data[indices+1].long().to(device)


def save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state,tmp)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",type=Path,default=Path("data/train.txt"))
    p.add_argument("--val",type=Path,default=Path("data/val.txt"))
    p.add_argument("--tokenizer",type=Path,default=Path("checkpoints/nexa1/tokenizer.json"))
    p.add_argument("--out",type=Path,default=Path("checkpoints/nexa1"))
    p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--batch",type=int,default=2)
    p.add_argument("--length",type=int,default=256)
    p.add_argument("--context",type=int,default=2048)
    p.add_argument("--dim",type=int,default=256)
    p.add_argument("--layers",type=int,default=4)
    p.add_argument("--heads",type=int,default=8)
    p.add_argument("--kv-heads",type=int,default=2)
    p.add_argument("--hidden",type=int,default=704)
    p.add_argument("--accum",type=int,default=4)
    p.add_argument("--lr",type=float,default=0.0003)
    p.add_argument("--warmup",type=int,default=50)
    p.add_argument("--eval-every",type=int,default=100)
    p.add_argument("--eval-batches",type=int,default=4)
    p.add_argument("--threads",type=int,default=6)
    p.add_argument("--device",default="cpu")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--max-minutes",type=float,default=0,help="Pause after this many training minutes; 0 disables")
    p.add_argument("--save-every",type=int,default=25,help="Save resumable checkpoint every N optimizer steps")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--blocked", action="store_true", help="Blockwise attention without SDPA")
    modes.add_argument("--fast", action="store_true", help="Checked causal SDPA and cached RoPE")
    a = p.parse_args()
    if min(a.steps,a.batch,a.length,a.accum,a.eval_every,a.eval_batches,a.threads) < 1 or a.warmup < 0 or a.lr <= 0 or a.length > a.context:
        p.error("Invalid training configuration")
    if not math.isfinite(a.max_minutes) or a.max_minutes < 0 or a.save_every < 1:
        p.error("Invalid session settings")
    a.out.mkdir(parents=True,exist_ok=True)
    latest = a.out/"latest.pt"
    if latest.exists() and not a.resume:
        p.error("Checkpoint exists; use --resume or a new --out")
    if a.resume and not latest.exists():
        p.error("--resume requires latest.pt")
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    tok = ByteBPE.load(a.tokenizer)
    tok_hash = digest(a.tokenizer)
    print("Preparing cached token data...",flush=True)
    train,train_key = token_data(a.train,tok,tok_hash,a.out/"token_cache")
    val,val_key = token_data(a.val,tok,tok_hash,a.out/"token_cache")
    if min(len(train),len(val)) <= a.length:
        p.error("Each dataset must contain more tokens than --length")
    config = NexaConfig(vocab_size=tok.vocab_size,context=a.context,dim=a.dim,layers=a.layers,heads=a.heads,kv_heads=a.kv_heads,hidden=a.hidden)
    model = Nexa(config).to(device)
    from core.nexa import enable_blocked_training
    if a.blocked:
        enable_blocked_training(model)
    elif a.fast:
        from core.nexa import SDPACheckError, enable_fast_training
        try:
            enable_fast_training(model, a.length, a.batch)
        except SDPACheckError as exc:
            # No block switches to SDPA until every check has passed.
            print(f"SDPA disabled: {exc}", flush=True)
            enable_blocked_training(model)
    optimizer = torch.optim.AdamW(model.parameters(),lr=a.lr)
    rng = torch.Generator().manual_seed(a.seed)
    metadata = dict(config=asdict(config),tokenizer_hash=tok_hash,train_key=train_key,val_key=val_key,
                    batch=a.batch,length=a.length,accum=a.accum,lr=a.lr,warmup=a.warmup,seed=a.seed,
                    eval_batches=a.eval_batches,steps=a.steps)
    start,best = 1,float("inf")
    if a.resume:
        state = torch.load(latest,map_location="cpu",weights_only=True)
        if state["metadata"] != metadata:
            p.error("Resume metadata mismatch; use the original settings or a new output directory")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.set_state(state["rng"])
        torch.set_rng_state(state["torch_rng"])
        start,best = state["step"]+1,state["best"]
        del state  # Release the extra copy of model weights after resume.
    print(f"Nivalis 1.0 Base | Parameters: {sum(p.numel() for p in model.parameters()):,}; train tokens: {len(train):,}; val tokens: {len(val):,}",flush=True)

    @torch.no_grad()
    def evaluate():
        model.eval()
        gen = torch.Generator().manual_seed(a.seed+1)
        total = 0.0
        for _ in range(a.eval_batches):
            x,y = batch(val,a.batch,a.length,gen,device)
            _,loss,_ = model(x,y)
            total += loss.item()
        model.train()
        return total/a.eval_batches

    # Finish the current optimizer step before saving on Ctrl+C.
    stopped = False
    def request_stop(signum, frame):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    deadline = time.monotonic() + 60*a.max_minutes if a.max_minutes else float("inf")
    model.train()
    window_start = time.perf_counter()
    window_steps = 0
    for step in range(start,a.steps+1):
        t = time.perf_counter()
        if a.warmup and step <= a.warmup:
            lr = a.lr*step/a.warmup
        else:
            progress = (step-a.warmup)/max(1,a.steps-a.warmup)
            lr = a.lr*(0.1+0.9*0.5*(1+math.cos(math.pi*progress)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        fast_active = model.blocks[0].attn.fast or model.blocks[0].attn.blocked
        if fast_active:
            batch_state = rng.get_state()
            cpu_state = torch.get_rng_state()
        while True:
            optimizer.zero_grad(set_to_none=True)
            running = 0.0
            problem = None
            for _ in range(a.accum):
                x,y = batch(train,a.batch,a.length,rng,device)
                _,loss,_ = model(x,y)
                if not torch.isfinite(loss):
                    problem = "non-finite training loss"
                    break
                (loss/a.accum).backward()
                running += loss.item()/a.accum
            if problem is None:
                try:
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
                except RuntimeError as exc:
                    if "non-finite" not in str(exc):
                        raise
                    problem = "non-finite gradient norm"
            if problem is None:
                break
            if not fast_active:
                raise RuntimeError(f"Step {step}: {problem} in reference mode. "
                                   "No optimizer update or checkpoint write for this step.")
            # Replay every microbatch before touching AdamW. Nivalis has no dropout.
            if model.blocks[0].attn.fast:
                enable_blocked_training(model)
                backend = "blocked"
            else:
                for block in model.blocks:
                    block.attn.blocked = False
                fast_active = False
                backend = "reference"
            rng.set_state(batch_state)
            torch.set_rng_state(cpu_state)
            print(f"Step {step}: {problem}. Retrying the same batches with {backend} attention.", flush=True)
        optimizer.step()
        window_steps += 1
        if step == 1 or step%10 == 0 or step==a.steps or stopped or time.monotonic() >= deadline:
            now = time.perf_counter()
            avg = window_steps*a.batch*a.length*a.accum/max(now-window_start,1e-9)
            backend = "sdpa" if model.blocks[0].attn.fast else "blocked" if model.blocks[0].attn.blocked else "reference"
            speed = a.batch*a.length*a.accum/max(time.perf_counter()-t,1e-9)
            print(f"Step {step}/{a.steps} | loss {running:.4f} | {speed:.1f} tok/s | lr {lr:.2e} | {backend} | avg {avg:.1f} tok/s ({window_steps} steps)",flush=True)
            window_start, window_steps = now, 0
        pause = stopped or time.monotonic() >= deadline
        do_eval = step%a.eval_every == 0 or step == a.steps or pause
        if do_eval or step%a.save_every == 0:
            validation = evaluate() if do_eval else None
            if validation is not None and not math.isfinite(validation):
                raise RuntimeError("Non-finite validation loss")
            improved = validation is not None and validation < best
            if improved:
                best = validation
            state = dict(format="nexa-base-v1",metadata=metadata,model=model.state_dict(),optimizer=optimizer.state_dict(),
                         step=step,best=best,val_loss=validation,rng=rng.get_state(),torch_rng=torch.get_rng_state())
            save(latest,state)
            if improved:
                save(a.out/"best.pt",state)
            if validation is not None:
                print(f"Validation {validation:.4f}; best {best:.4f}",flush=True)
        if pause:
            print(f"Paused at step {step}. Repeat with --resume and the same training settings.",flush=True)
            break

if __name__ == "__main__":
    main()
