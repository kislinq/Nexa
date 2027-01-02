"""CPU benchmark for Nexa. Run: python -m benchmarks.benchmark --quick"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import time


def peak_mib():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024**2 if sys.platform == "darwin" else 1024)


def worker(a):
    import torch
    from core.nexa import Nexa, NexaConfig

    torch.set_num_threads(a.threads[0])
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    length = a.contexts[0]
    prompt_len = length - a.decode
    cfg = NexaConfig(vocab_size=a.vocab_size, context=length,
                     dim=a.dim, layers=a.layers, heads=a.heads,
                     kv_heads=a.kv_heads, hidden=a.hidden)
    model = Nexa(cfg).eval()
    ids = torch.randint(cfg.vocab_size, (1, length))
    prompt = ids[:, :prompt_len]
    continuation = ids[:, prompt_len:]
    times = {key: [] for key in ("prefill", "cached", "uncached", "train")}
    cache_bytes = 0

    @torch.inference_mode()
    def infer():
        nonlocal cache_bytes
        t = time.perf_counter()
        _, _, cache = model(prompt, use_cache=True)
        prefill = time.perf_counter() - t
        t = time.perf_counter()
        for i in range(a.decode):
            _, _, cache = model(continuation[:, i:i+1], cache=cache, use_cache=True)
        cached = time.perf_counter() - t
        cache_bytes = sum(x.numel()*x.element_size() for layer in cache for x in layer)
        del cache
        t = time.perf_counter()
        for i in range(a.decode):
            model(ids[:, :prompt_len+i+1])
        uncached = time.perf_counter() - t
        return prefill, cached, uncached

    # Short warm-up to initialize kernels without repeating a long prompt.
    with torch.inference_mode():
        _, _, cache = model(prompt[:, :min(16, prompt_len)], use_cache=True)
        model(continuation[:, :1], cache=cache, use_cache=True)
        del cache
    for _ in range(a.repeats):
        for key, elapsed in zip(("prefill", "cached", "uncached"), infer()):
            times[key].append(elapsed)

    train_len = min(length, a.train_cap)
    train_ids = torch.randint(cfg.vocab_size, (a.batch, train_len+1))
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    def train_step():
        optimizer.zero_grad(set_to_none=True)
        _, loss, _ = model(train_ids[:, :-1], train_ids[:, 1:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    train_step()
    for _ in range(a.repeats):
        t = time.perf_counter()
        train_step()
        times["train"].append(time.perf_counter()-t)

    med = {key: statistics.median(values) for key, values in times.items()}
    return dict(threads=a.threads[0], context=length, prompt_tokens=prompt_len,
                decode_tokens=a.decode, train_length=train_len, train_batch=a.batch,
                parameters=sum(p.numel() for p in model.parameters()),
                prefill_tok_s=prompt_len/med["prefill"],
                cached_tok_s=a.decode/med["cached"],
                uncached_tok_s=a.decode/med["uncached"],
                cache_speedup=med["uncached"]/med["cached"],
                train_tok_s=a.batch*train_len/med["train"],
                peak_process_rss_mib=peak_mib(), kv_cache_mib=cache_bytes/1024**2,
                timing_seconds=times, model=asdict(cfg), torch_version=str(torch.__version__))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads", nargs="+", type=int, default=[2,4,6,8])
    p.add_argument("--contexts", nargs="+", type=int, default=[128,256,512,1024,2048])
    p.add_argument("--decode", type=int, default=8)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--train-cap", type=int, default=512)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--vocab-size", type=int, default=4096)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--hidden", type=int, default=704)
    p.add_argument("--out", type=Path, default=Path("logs/benchmark.json"))
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.quick:
        a.threads, a.contexts, a.repeats, a.decode = [4,6,8], [128,512], 1, 4
    if min(*a.threads,*a.contexts,a.decode,a.repeats,a.train_cap,a.batch,
           a.vocab_size,a.dim,a.layers,a.heads,a.kv_heads,a.hidden,a.timeout) < 1:
        p.error("All numeric options must be positive")
    if min(a.contexts) <= a.decode:
        p.error("Each context must exceed --decode")
    if a.worker:
        print(json.dumps(worker(a)), flush=True)
        return
    report = dict(format="nexa-benchmark-v1", platform=platform.platform(),
                  machine=platform.machine(), python=platform.python_version(),
                  notes="CPU FP32, random weights, teacher-forced continuation; RSS is process high-water mark including PyTorch and training. Train length capped independently.",
                  results=[], errors=[])
    a.out.parent.mkdir(parents=True, exist_ok=True)

    def persist():
        tmp = a.out.with_suffix(a.out.suffix+".tmp")
        tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
        tmp.replace(a.out)

    persist()
    print("threads | context | prefill | cached | uncached | train | peak MiB", flush=True)
    for threads in a.threads:
        for length in a.contexts:
            cmd = [sys.executable,"-m","benchmarks.benchmark","--worker",
                   "--threads",str(threads),"--contexts",str(length)]
            for name in ("decode","repeats","train_cap","batch","vocab_size","dim","layers","heads","kv_heads","hidden"):
                cmd.extend(["--"+name.replace("_","-"),str(getattr(a,name))])
            try:
                result = subprocess.run(cmd,capture_output=True,text=True,timeout=a.timeout)
                if result.returncode:
                    raise RuntimeError(f"Exit {result.returncode}: {result.stderr[-2000:]}")
                row = json.loads(result.stdout)
                report["results"].append(row)
                print(f"{threads:7} | {length:7} | {row['prefill_tok_s']:7.1f} | {row['cached_tok_s']:6.1f} | {row['uncached_tok_s']:8.1f} | {row['train_tok_s']:6.1f} | {row['peak_process_rss_mib']:8.1f}",flush=True)
            except (subprocess.TimeoutExpired,RuntimeError,ValueError) as exc:
                report["errors"].append(dict(threads=threads,context=length,error=str(exc)))
                print(f"{threads:7} | {length:7} | ERROR: {exc}",flush=True)
            persist()
    print(f"Saved: {a.out} ({len(report['results'])} successful, {len(report['errors'])} failed)")
    if report["errors"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
