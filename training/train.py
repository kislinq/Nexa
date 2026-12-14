import os
import sys
import time
import gc
from array import array
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from core.model import PadLM
from tokenizer.tokenizer import CharTokenizer


# =========================
# CONFIGURATION
# =========================

BLOCK_SIZE = 128
BATCH_SIZE = 16

# Первый тест производительности.
MAX_STEPS = 100

LEARNING_RATE = 3e-4
EVAL_INTERVAL = 50
EVAL_BATCHES = 16

N_LAYER = 2
N_HEAD = 4
N_EMBD = 128
DROPOUT = 0.1

SEED = 42
DEVICE = "cpu"

# Пока начинаем с нуля.
# Позже можно включить продолжение обучения.
RESUME = False

# =========================
# PATHS
# =========================

DATA_DIR = ROOT_DIR / "data"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"

TRAIN_PATH = DATA_DIR / "train.txt"
VAL_PATH = DATA_DIR / "val.txt"

TOKENIZER_PATH = CHECKPOINT_DIR / "tokenizer.json"
BEST_PATH = CHECKPOINT_DIR / "padlm.pt"
LATEST_PATH = CHECKPOINT_DIR / "padlm_latest.pt"


# =========================
# INITIALIZATION
# =========================

torch.manual_seed(SEED)
torch.set_num_threads(8)

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

print("=== PadLM Training v0.4 ===")
print(f"Device: {DEVICE}")
print(f"Threads: {torch.get_num_threads()}")
print(f"Steps: {MAX_STEPS}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Block size: {BLOCK_SIZE}")


# =========================
# DATA LOADING
# =========================

def load_text(path):
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    return path.read_text(encoding="utf-8")


def encode_compact(text, tokenizer):
    """
    Храним токены в компактном int32-буфере.
    Преобразуем отдельные батчи в int64 непосредственно
    перед передачей модели.
    """
    encoded = array(
        "I",
        (
            tokenizer.stoi.get(char, tokenizer.unk_id)
            for char in text
        )
    )

    if encoded.itemsize != 4:
        raise RuntimeError("Expected 4-byte integer array")

    tensor = torch.frombuffer(
        encoded,
        dtype=torch.int32
    )

    return tensor, encoded


print("\nLoading datasets...")

train_text = load_text(TRAIN_PATH)
val_text = load_text(VAL_PATH)

print(f"Train characters: {len(train_text):,}")
print(f"Validation characters: {len(val_text):,}")

if len(train_text) <= BLOCK_SIZE:
    raise ValueError("Training dataset is too small")

if len(val_text) <= BLOCK_SIZE:
    raise ValueError("Validation dataset is too small")


# =========================
# TOKENIZER
# =========================

print("\nBuilding tokenizer...")

tokenizer = CharTokenizer()
tokenizer.fit(train_text)

vocab_size = tokenizer.vocab_size

print(f"Vocabulary: {vocab_size}")

tokenizer.save(TOKENIZER_PATH)

train_data, train_buffer = encode_compact(
    train_text, tokenizer
)

val_data, val_buffer = encode_compact(
    val_text, tokenizer
)

del train_text
del val_text
gc.collect()

print(f"Encoded training tokens: {len(train_data):,}")
print(f"Encoded validation tokens: {len(val_data):,}")


# =========================
# BATCH GENERATION
# =========================

offsets = torch.arange(BLOCK_SIZE)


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


# Подготавливаем фиксированную выборку для оценки.
eval_generator = torch.Generator()
eval_generator.manual_seed(SEED + 1)

eval_batches = [
    get_batch(val_data, eval_generator)
    for _ in range(EVAL_BATCHES)
]


# =========================
# MODEL
# =========================

model_config = {
    "n_layer": N_LAYER,
    "n_head": N_HEAD,
    "n_embd": N_EMBD,
    "dropout": DROPOUT,
}

model = PadLM(
    vocab_size=vocab_size,
    block_size=BLOCK_SIZE,
    **model_config
).to(DEVICE)

parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

print(f"\nParameters: {parameters:,}")

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)


# =========================
# CHECKPOINTS
# =========================

start_step = 0
best_val_loss = float("inf")


def save_checkpoint(path, step, val_loss):
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "vocab_size": vocab_size,
        "block_size": BLOCK_SIZE,
        "model_config": model_config,
        "step": step,
        "train_loss": last_train_loss,
        "val_loss": val_loss,
        "best_val_loss": best_val_loss,
        "rng_state": torch.get_rng_state(),
    }

    torch.save(checkpoint, path)


if RESUME and LATEST_PATH.exists():
    print("\nResuming previous training...")

    checkpoint = torch.load(
        LATEST_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    if (
        checkpoint["vocab_size"] != vocab_size
        or checkpoint["block_size"] != BLOCK_SIZE
        or checkpoint["model_config"] != model_config
    ):
        raise ValueError(
            "Checkpoint configuration does not match current model"
        )

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    start_step = checkpoint["step"]
    best_val_loss = checkpoint["best_val_loss"]

    torch.set_rng_state(checkpoint["rng_state"])

    print(f"Resuming from step {start_step}")


# =========================
# EVALUATION
# =========================

@torch.no_grad()
def evaluate():
    was_training = model.training
    model.eval()

    total_loss = 0.0

    for x, y in eval_batches:
        _, loss = model(
            x.to(DEVICE),
            y.to(DEVICE)
        )

        total_loss += loss.item()

    if was_training:
        model.train()

    return total_loss / len(eval_batches)


# =========================
# TRAINING
# =========================

print("\nStarting training...\n")

model.train()

last_train_loss = 0.0
step_start_time = time.perf_counter()
window_steps = 0

for step in range(start_step + 1, MAX_STEPS + 1):
    x, y = get_batch(train_data)

    x = x.to(DEVICE)
    y = y.to(DEVICE)

    logits, loss = model(x, y)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        1.0
    )

    optimizer.step()

    last_train_loss = loss.item()
    window_steps += 1

    should_evaluate = (
        step % EVAL_INTERVAL == 0
        or step == MAX_STEPS
    )

    if step % 10 == 0 or should_evaluate:
        elapsed = time.perf_counter() - step_start_time

        processed = (
            window_steps * BATCH_SIZE * BLOCK_SIZE
        )

        speed = processed / max(elapsed, 1e-9)

        print(
            f"Step {step:>4}/{MAX_STEPS} | "
            f"Train: {last_train_loss:.4f} | "
            f"Speed: {speed:.0f} tok/s | "
            f"Time: {elapsed:.1f}s"
        )

        step_start_time = time.perf_counter()
        window_steps = 0

    if should_evaluate:
        val_loss = evaluate()

        print(
            f"  Validation loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            save_checkpoint(
                BEST_PATH,
                step,
                val_loss
            )

            print("  New best model saved!")

        save_checkpoint(
            LATEST_PATH,
            step,
            val_loss
        )

        print("  Latest checkpoint saved.\n")

        model.train()


# =========================
# FINISH
# =========================

print("=== Training finished ===")
print(f"Last training loss: {last_train_loss:.4f}")
print(f"Best validation loss: {best_val_loss:.4f}")
print(f"Best checkpoint: {BEST_PATH}")
print(f"Latest checkpoint: {LATEST_PATH}")