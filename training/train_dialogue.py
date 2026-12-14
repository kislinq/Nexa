
from pathlib import Path
import random
import re
import math
import time

import torch
import torch.nn.functional as F

from core.model import PadLM
from tokenizer.dialogue_tokenizer import DialogueBPETokenizer


ROOT = Path(__file__).resolve().parent.parent

SOURCE_CHECKPOINT = ROOT / "checkpoints" / "padlm_bpe_5m.pt"
BASE_TOKENIZER = ROOT / "checkpoints" / "tokenizer_bpe.json"

TRAIN_FILE = ROOT / "data" / "dialogue" / "train.txt"
VAL_FILE = ROOT / "data" / "dialogue" / "val.txt"

BEST_PATH = ROOT / "checkpoints" / "nexa_v072.pt"
LATEST_PATH = ROOT / "checkpoints" / "nexa_v072_latest.pt"

DEVICE = "cpu"
THREADS = 8
SEED = 42

BLOCK_SIZE = 256
BATCH_SIZE = 4

MAX_STEPS = 1200
LEARNING_RATE = 0.00003
MIN_LEARNING_RATE = 0.000005
WARMUP_STEPS = 50

EVAL_INTERVAL = 100
EVAL_BATCHES = 8
LOG_INTERVAL = 50

VOCAB_SIZE = 2052


def load_checkpoint(path):
    try:
        return torch.load(
            path,
            map_location=DEVICE,
            weights_only=False
        )
    except TypeError:
        return torch.load(path, map_location=DEVICE)


def read_dialogues(path):
    text = path.read_text(encoding="utf-8").strip()

    # Каждый диалог начинается с <|user|>.
    parts = re.split(
        r"(?=<\|user\|>\s*\n)",
        text
    )

    return [
        part.strip()
        for part in parts
        if part.strip()
    ]


def encode_dialogue(text, tokenizer):
    ids = []
    assistant_mask = []

    pattern = re.compile(
        r"(<\|user\|>|<\|assistant\|>|<\|end\|>|<\|turn_end\|>)"
    )

    parts = pattern.split(text)

    current_role = None

    for part in parts:
        if not part:
            continue

        if part == "<|user|>":
            current_role = "user"
            ids.append(tokenizer.get_special_id(part))
            assistant_mask.append(False)

        elif part == "<|assistant|>":
            current_role = "assistant"
            ids.append(tokenizer.get_special_id(part))
            assistant_mask.append(False)

        elif part == "<|end|>":
            ids.append(tokenizer.get_special_id(part))
            assistant_mask.append(False)

        elif part == "<|turn_end|>":
            ids.append(tokenizer.get_special_id(part))
            assistant_mask.append(True)

        else:
            encoded = tokenizer.base.encode(part)

            ids.extend(encoded)
            assistant_mask.extend(
                [current_role == "assistant"] * len(encoded)
            )

    return ids, assistant_mask


def load_dataset(path, tokenizer):
    dialogues = read_dialogues(path)
    result = []

    for dialogue in dialogues:
        ids, mask = encode_dialogue(dialogue, tokenizer)

        if len(ids) >= 2 and any(mask[1:]):
            result.append((ids, mask))

    return result


def get_batch(dataset):
    x_batch = []
    y_batch = []
    mask_batch = []

    while len(x_batch) < BATCH_SIZE:
        ids, mask = random.choice(dataset)

        max_start = len(ids) - 2
        start = random.randint(0, max_start)

        chunk_ids = ids[start:start + BLOCK_SIZE + 1]
        chunk_mask = mask[start:start + BLOCK_SIZE + 1]

        # Дополняем короткие последовательности.
        padding = BLOCK_SIZE + 1 - len(chunk_ids)

        if padding > 0:
            chunk_ids += [0] * padding
            chunk_mask += [False] * padding

        target_mask = chunk_mask[1:]

        if not any(target_mask):
            continue

        x_batch.append(chunk_ids[:-1])
        y_batch.append(chunk_ids[1:])
        mask_batch.append(target_mask)

    x = torch.tensor(
        x_batch,
        dtype=torch.long,
        device=DEVICE
    )

    y = torch.tensor(
        y_batch,
        dtype=torch.long,
        device=DEVICE
    )

    mask = torch.tensor(
        mask_batch,
        dtype=torch.bool,
        device=DEVICE
    )

    return x, y, mask


def calculate_loss(model, x, y, mask):
    logits, _ = model(x)

    losses = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        y.reshape(-1),
        reduction="none"
    ).view_as(y)

    selected = losses[mask]

    if selected.numel() == 0:
        return None

    return selected.mean()


@torch.no_grad()
def estimate_loss(model, dataset):
    model.eval()

    losses = []

    for _ in range(EVAL_BATCHES):
        x, y, mask = get_batch(dataset)
        loss = calculate_loss(model, x, y, mask)

        if loss is not None:
            losses.append(loss.item())

    model.train()

    if not losses:
        return float("nan")

    return sum(losses) / len(losses)


def get_lr(step):
    if step < WARMUP_STEPS:
        return LEARNING_RATE * (step + 1) / WARMUP_STEPS

    progress = (step - WARMUP_STEPS) / max(
        1,
        MAX_STEPS - WARMUP_STEPS
    )

    progress = min(progress, 1.0)

    coefficient = 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )

    return (
        MIN_LEARNING_RATE
        + coefficient * (
            LEARNING_RATE - MIN_LEARNING_RATE
        )
    )


def expand_model(checkpoint, tokenizer):
    old_vocab = checkpoint["vocab_size"]

    if old_vocab != tokenizer.base.vocab_size:
        raise ValueError(
            "Base tokenizer and checkpoint vocabulary mismatch"
        )

    if tokenizer.vocab_size != VOCAB_SIZE:
        raise ValueError(
            f"Expected vocabulary {VOCAB_SIZE}, "
            f"got {tokenizer.vocab_size}"
        )

    config = checkpoint["model_config"].copy()

    model = PadLM(
        vocab_size=tokenizer.vocab_size,
        block_size=checkpoint["block_size"],
        **config
    )

    old_state = checkpoint["model"]
    new_state = model.state_dict()

    with torch.no_grad():
        for name, new_tensor in new_state.items():
            if name not in old_state:
                raise ValueError(
                    f"Missing parameter in old checkpoint: {name}"
                )

            old_tensor = old_state[name]

            if old_tensor.shape == new_tensor.shape:
                new_tensor.copy_(old_tensor)

            elif (
                name in (
                    "token_embedding.weight",
                    "lm_head.weight"
                )
                and old_tensor.ndim == 2
                and new_tensor.ndim == 2
                and old_tensor.shape[1] == new_tensor.shape[1]
                and old_tensor.shape[0] == old_vocab
                and new_tensor.shape[0] == tokenizer.vocab_size
            ):
                new_tensor[:old_vocab].copy_(old_tensor)

                # Новые строки уже имеют стандартную инициализацию модели.
            else:
                raise ValueError(
                    f"Unexpected shape mismatch: {name}: "
                    f"{old_tensor.shape} -> {new_tensor.shape}"
                )

    return model


def save_checkpoint(path, model, optimizer, step, train_loss, val_loss):
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "vocab_size": VOCAB_SIZE,
        "block_size": BLOCK_SIZE,
        "model_config": {
            "n_layer": 4,
            "n_head": 8,
            "n_embd": 256,
            "dropout": 0.1,
        },
        "step": step,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "tokenizer_type": "BPE_DIALOGUE",
        "version": "0.72",
    }

    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(THREADS)

    print("=" * 44)
    print("          Nexa v0.72 Dialogue Training")
    print("=" * 44)

    required = [
        SOURCE_CHECKPOINT,
        BASE_TOKENIZER,
        TRAIN_FILE,
        VAL_FILE,
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    print("\nLoading tokenizer...")
    tokenizer = DialogueBPETokenizer.load(BASE_TOKENIZER)

    print(f"Vocabulary: {tokenizer.vocab_size}")

    print("\nLoading dialogue datasets...")
    train_data = load_dataset(TRAIN_FILE, tokenizer)
    val_data = load_dataset(VAL_FILE, tokenizer)

    if not train_data or not val_data:
        raise ValueError("Training or validation dataset is empty")

    print(f"Training dialogues: {len(train_data)}")
    print(f"Validation dialogues: {len(val_data)}")

    print("\nLoading v0.71 checkpoint...")
    checkpoint = load_checkpoint(SOURCE_CHECKPOINT)

    model = expand_model(checkpoint, tokenizer)
    model.to(DEVICE)
    model.train()

    old_parameters = sum(
        p.numel() for p in model.parameters()
    )

    print(f"Parameters: {old_parameters:,}")
    print("Old weights transferred.")
    print("New special-token embeddings initialized.")

    # Новый оптимизатор: размеры словарных слоёв изменились.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01
    )

    BEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    start_time = time.time()

    print("\nStarting training...\n")

    for step in range(1, MAX_STEPS + 1):
        learning_rate = get_lr(step)

        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        x, y, mask = get_batch(train_data)

        loss = calculate_loss(model, x, y, mask)

        if loss is None:
            continue

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0
        )

        optimizer.step()

        if step % LOG_INTERVAL == 0:
            elapsed = time.time() - start_time

            print(
                f"Step {step}/{MAX_STEPS} | "
                f"Train loss: {loss.item():.4f} | "
                f"LR: {learning_rate:.7f} | "
                f"Time: {elapsed / 60:.1f} min"
            )

        if step % EVAL_INTERVAL == 0 or step == 1:
            val_loss = estimate_loss(model, val_data)

            print(
                f"\nEvaluation at step {step}: "
                f"val_loss={val_loss:.4f}\n"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss

                save_checkpoint(
                    BEST_PATH,
                    model,
                    optimizer,
                    step,
                    loss.item(),
                    val_loss
                )

                print(f"New best checkpoint: {BEST_PATH.name}")

            save_checkpoint(
                LATEST_PATH,
                model,
                optimizer,
                step,
                loss.item(),
                val_loss
            )

    print("\nTraining finished.")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best checkpoint: {BEST_PATH}")
    print(f"Latest checkpoint: {LATEST_PATH}")


if __name__ == "__main__":
    main()
