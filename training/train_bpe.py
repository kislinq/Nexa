import sys
import time
import math
import gc
from array import array
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.model import PadLM
from tokenizer.tokenizer import BPETokenizer


# =====================================
# CONFIGURATION — Nexa v0.71
# =====================================

BLOCK_SIZE = 256
BATCH_SIZE = 8

MAX_STEPS = 3000
LEARNING_RATE = 2e-4
MIN_LEARNING_RATE = 2e-5
WARMUP_STEPS = 150

EVAL_INTERVAL = 100
EVAL_BATCHES = 16

LOG_INTERVAL = 300

PATIENCE = 10
MIN_DELTA = 0.001

VOCAB_SIZE = 2048
BPE_SAMPLE_CHARS = 5_000_000

N_LAYER = 4
N_HEAD = 8
N_EMBD = 256
DROPOUT = 0.1

SEED = 42
THREADS = 8
DEVICE = "cpu"

RESUME = True


# =====================================
# PATHS
# =====================================

DATA_DIR = ROOT / "data"
CHECKPOINT_DIR = ROOT / "checkpoints"

TRAIN_PATH = DATA_DIR / "train.txt"
VAL_PATH = DATA_DIR / "val.txt"

TOKENIZER_PATH = CHECKPOINT_DIR / "tokenizer_bpe.json"

BEST_PATH = CHECKPOINT_DIR / "padlm_bpe_5m.pt"
LATEST_PATH = CHECKPOINT_DIR / "padlm_bpe_5m_latest.pt"


# =====================================
# INITIALIZATION
# =====================================

torch.manual_seed(SEED)
torch.set_num_threads(THREADS)

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

model_config = {
    "n_layer": N_LAYER,
    "n_head": N_HEAD,
    "n_embd": N_EMBD,
    "dropout": DROPOUT,
}

print("=== Nexa Training v0.71 ===")
print(f"Device: {DEVICE}")
print(f"Threads: {THREADS}")
print(f"Target steps: {MAX_STEPS}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Block size: {BLOCK_SIZE}")


# =====================================
# DATA
# =====================================

def load_text(path):
    if not path.exists():
        raise FileNotFoundError(path)

    return path.read_text(encoding="utf-8")


print("\nLoading datasets...")

train_text = load_text(TRAIN_PATH)
val_text = load_text(VAL_PATH)

print(f"Train characters: {len(train_text):,}")
print(f"Validation characters: {len(val_text):,}")


# =====================================
# TOKENIZER
# =====================================

if TOKENIZER_PATH.exists():
    print("\nLoading existing BPE tokenizer...")

    tokenizer = BPETokenizer()
    tokenizer.load(TOKENIZER_PATH)

else:
    print("\nTraining BPE tokenizer...")

    tokenizer = BPETokenizer()

    sample = train_text[:BPE_SAMPLE_CHARS]

    tokenizer.fit(
        sample,
        vocab_size=VOCAB_SIZE,
        min_frequency=2
    )

    del sample
    tokenizer.save(TOKENIZER_PATH)

print(f"Vocabulary: {tokenizer.vocab_size}")


# =====================================
# ENCODING
# =====================================

def encode_compact(text):
    buffer = array(
        "I",
        tokenizer.encode_iter(text)
    )

    if buffer.itemsize != 4:
        raise RuntimeError(
            "Expected 4-byte integers"
        )

    tensor = torch.frombuffer(
        buffer,
        dtype=torch.int32
    )

    return tensor, buffer


print("\nEncoding datasets...")

train_data, train_buffer = encode_compact(train_text)
val_data, val_buffer = encode_compact(val_text)

print(f"Training tokens: {len(train_data):,}")
print(f"Validation tokens: {len(val_data):,}")

del train_text
del val_text

gc.collect()

if len(train_data) <= BLOCK_SIZE:
    raise ValueError("Training dataset too small")

if len(val_data) <= BLOCK_SIZE:
    raise ValueError("Validation dataset too small")


# =====================================
# BATCHES
# =====================================

offsets = torch.arange(
    BLOCK_SIZE,
    dtype=torch.long
)


def get_batch(data, generator=None):
    starts = torch.randint(
        0,
        len(data) - BLOCK_SIZE,
        (BATCH_SIZE,),
        generator=generator
    )

    positions = starts[:, None] + offsets[None, :]

    x = data[positions].long()
    y = data[positions + 1].long()

    return x, y


# Separate deterministic generators for evaluation.

train_eval_generator = torch.Generator()
train_eval_generator.manual_seed(SEED + 2)

val_eval_generator = torch.Generator()
val_eval_generator.manual_seed(SEED + 1)


print("\nPreparing evaluation batches...")

train_eval_batches = [
    get_batch(train_data, train_eval_generator)
    for _ in range(EVAL_BATCHES)
]

val_eval_batches = [
    get_batch(val_data, val_eval_generator)
    for _ in range(EVAL_BATCHES)
]


# =====================================
# MODEL
# =====================================

model = PadLM(
    vocab_size=tokenizer.vocab_size,
    block_size=BLOCK_SIZE,
    **model_config
).to(DEVICE)

parameters = sum(
    p.numel()
    for p in model.parameters()
)

print(f"\nParameters: {parameters:,}")

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)


# =====================================
# CHECKPOINT LOADING
# =====================================

def load_checkpoint(path):
    try:
        return torch.load(
            path,
            map_location=DEVICE,
            weights_only=False
        )
    except TypeError:
        return torch.load(
            path,
            map_location=DEVICE
        )


start_step = 1
best_val_loss = float("inf")
last_train_loss = 0.0
no_improvement = 0

if RESUME and LATEST_PATH.exists():

    print("\nLoading existing checkpoint...")

    checkpoint = load_checkpoint(LATEST_PATH)

    if checkpoint.get("tokenizer_type") != "BPE":
        raise RuntimeError(
            "Checkpoint is not a BPE model"
        )

    if checkpoint["vocab_size"] != tokenizer.vocab_size:
        raise RuntimeError(
            "Tokenizer vocabulary mismatch"
        )

    if checkpoint["block_size"] != BLOCK_SIZE:
        raise RuntimeError(
            "Block size mismatch"
        )

    if checkpoint["model_config"] != model_config:
        raise RuntimeError(
            "Model configuration mismatch"
        )

    model.load_state_dict(
        checkpoint["model"],
        strict=True
    )

    optimizer.load_state_dict(
        checkpoint["optimizer"]
    )

    start_step = checkpoint["step"] + 1
    best_val_loss = checkpoint["best_val_loss"]
    last_train_loss = checkpoint["train_loss"]

    no_improvement = checkpoint.get(
        "no_improvement",
        0
    )

    if "rng_state" in checkpoint:
        torch.set_rng_state(
            checkpoint["rng_state"]
        )

    print(
        f"Resumed from step {start_step - 1}"
    )

    print(
        f"Best validation loss: {best_val_loss:.4f}"
    )

else:
    print("\nStarting fresh v0.7 model.")


if start_step > MAX_STEPS:
    print("Training has already reached MAX_STEPS.")
    sys.exit(0)


# =====================================
# LEARNING RATE SCHEDULE
# =====================================

def get_learning_rate(step):

    if step <= WARMUP_STEPS:
        return (
            LEARNING_RATE
            * step
            / WARMUP_STEPS
        )

    progress = (
        step - WARMUP_STEPS
    ) / (
        MAX_STEPS - WARMUP_STEPS
    )

    progress = min(
        max(progress, 0.0),
        1.0
    )

    cosine = 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )

    return MIN_LEARNING_RATE + (
        LEARNING_RATE - MIN_LEARNING_RATE
    ) * cosine


# =====================================
# CHECKPOINT SAVING
# =====================================

def save_checkpoint(path, step, val_loss):

    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),

        "vocab_size": tokenizer.vocab_size,
        "block_size": BLOCK_SIZE,
        "model_config": model_config,

        "step": step,
        "train_loss": last_train_loss,
        "val_loss": val_loss,
        "best_val_loss": best_val_loss,

        "no_improvement": no_improvement,
        "rng_state": torch.get_rng_state(),

        "tokenizer_type": "BPE",
        "version": "0.71",
    }

    temporary_path = path.with_suffix(".tmp")

    torch.save(
        checkpoint,
        temporary_path
    )

    temporary_path.replace(path)


# =====================================
# EVALUATION
# =====================================

@torch.no_grad()
def evaluate(batches):

    was_training = model.training
    model.eval()

    total_loss = 0.0

    for x, y in batches:

        _, loss = model(
            x.to(DEVICE),
            y.to(DEVICE)
        )

        total_loss += loss.item()

    if was_training:
        model.train()

    return total_loss / len(batches)


# =====================================
# TRAINING
# =====================================

print("\nStarting Nexa v0.71 training...\n")

model.train()

training_elapsed = 0.0
training_tokens = 0

evaluation_elapsed = 0.0

for step in range(start_step, MAX_STEPS + 1):

    step_start = time.perf_counter()

    current_lr = get_learning_rate(step)

    for group in optimizer.param_groups:
        group["lr"] = current_lr

    x, y = get_batch(train_data)

    _, loss = model(x, y)

    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        1.0
    )

    optimizer.step()

    step_elapsed = time.perf_counter() - step_start

    training_elapsed += step_elapsed

    training_tokens += (
        BATCH_SIZE * BLOCK_SIZE
    )

    last_train_loss = loss.item()

    should_evaluate = (
        step % EVAL_INTERVAL == 0
        or step == MAX_STEPS
    )

    should_log = (
        step % LOG_INTERVAL == 0
        or step == MAX_STEPS
    )

    if should_log:

        speed = (
            training_tokens
            / max(training_elapsed, 1e-9)
        )

        print(
            f"Step {step}/{MAX_STEPS} | "
            f"Train: {last_train_loss:.4f} | "
            f"LR: {current_lr:.6f} | "
            f"Speed: {speed:.1f} tok/s"
        )

        print(
            f"  Training time: "
            f"{training_elapsed:.1f}s"
        )

        training_elapsed = 0.0
        training_tokens = 0

    if should_evaluate:

        eval_start = time.perf_counter()

        train_eval_loss = evaluate(
            train_eval_batches
        )

        val_loss = evaluate(
            val_eval_batches
        )

        evaluation_time = (
            time.perf_counter() - eval_start
        )

        evaluation_elapsed += evaluation_time

        previous_best = best_val_loss

        improved = val_loss < best_val_loss

        if improved:

            best_val_loss = val_loss

            save_checkpoint(
                BEST_PATH,
                step,
                val_loss
            )

        if val_loss < previous_best - MIN_DELTA:
            no_improvement = 0
        else:
            no_improvement += 1

        save_checkpoint(
            LATEST_PATH,
            step,
            val_loss
        )

        if should_log or improved:

            print(
                f"  Train eval loss: "
                f"{train_eval_loss:.4f}"
            )

            print(
                f"  Validation loss: "
                f"{val_loss:.4f}"
            )

            if improved:
                print("  New best model saved!")

            print(
                f"  No improvement: "
                f"{no_improvement}/{PATIENCE}"
            )

            print(
                f"  Evaluation time: "
                f"{evaluation_time:.1f}s"
            )

            print(
                f"  Total evaluation time: "
                f"{evaluation_elapsed:.1f}s"
            )

            print()

        if no_improvement >= PATIENCE:

            print(
                "Early stopping: "
                "validation loss plateaued."
            )

            break

        model.train()


# =====================================
# FINISH
# =====================================

print("\n=== Nexa v0.71 finished ===")

print(
    f"Last train loss: {last_train_loss:.4f}"
)

print(
    f"Best validation loss: {best_val_loss:.4f}"
)

print(
    f"Evaluation time: {evaluation_elapsed:.1f}s"
)

print(f"Best model: {BEST_PATH}")
print(f"Latest checkpoint: {LATEST_PATH}")