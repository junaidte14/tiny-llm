# ======================================================================================
# TINY GPT — LOCAL TRAINING SCRIPT
#
# Dataset: junaidte14/tinystories-bpe
# Tokenizer: junaid-bpe-tokenizer
# Architecture: 4-layer TinyGPT
#
# Supports:
#   - Windows CPU or CUDA
#   - Automatic Hugging Face dataset download
#   - Memory-mapped uint16 dataset shards
#   - Story-boundary-aware batching
#   - Masked next-token prediction
#   - Validation and checkpointing
# ======================================================================================

import argparse
import json
import math
import os
import random
import time

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from huggingface_hub import snapshot_download, get_token
from junaid_bpe import BPETokenizer

from tiny_gpt import GPTConfig, TinyGPT

# ======================================================================================
# 1. PATHS AND CONFIGURATION
# ======================================================================================

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODEL_DIR.parent

DATA_DIR = MODEL_DIR / "data" / "raw" / "tinystories-bpe"
CHECKPOINT_DIR = MODEL_DIR / "checkpoints"
OUTPUT_DIR = MODEL_DIR / "outputs"

LAST_CHECKPOINT_PATH = CHECKPOINT_DIR / "last_checkpoint.pt"
BEST_CHECKPOINT_PATH = CHECKPOINT_DIR / "best_checkpoint.pt"

DATASET_REPO = "junaidte14/tinystories-bpe"

TOKENIZER_PATH = DATA_DIR / "tokenizer" / "tinystories_tokenizer.json"

VOCAB_SIZE = 8192
EOS_ID = 0
BLOCK_SIZE = 256

EXPECTED_SHARDS = {
    "train": 458,
    "validation": 5,
    "test": 5,
}

SEED = 42

# ======================================================================================
# 2. ARGUMENTS
# ======================================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train TinyGPT locally on TinyStories."
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the latest checkpoint.",
    )

    parser.add_argument(
        "--stop-after",
        type=int,
        default=None,
        help="Stop at this step while preserving the planned --steps schedule.",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=10000,
        help="Number of training steps.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size. Default: 8 on CPU, 32 on CUDA.",
    )

    parser.add_argument(
        "--eval-interval",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--eval-batches",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
    )

    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=300,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
    )

    return parser.parse_args()


# ======================================================================================
# 3. REPRODUCIBILITY
# ======================================================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ======================================================================================
# 4. DATASET DOWNLOAD AND VALIDATION
# ======================================================================================

def ensure_dataset_exists():

    required_paths = [
        DATA_DIR / "train",
        DATA_DIR / "validation",
        DATA_DIR / "test",
        TOKENIZER_PATH,
    ]

    dataset_complete = all(path.exists() for path in required_paths)

    if dataset_complete:
        print("Dataset directory already exists.")
        print("Checking dataset files...")
    else:
        print("Dataset is missing or incomplete.")
        print("Downloading dataset from Hugging Face...")

        token = os.environ.get("HF_TOKEN") or get_token()

        if not token:
            raise RuntimeError(
                "Hugging Face authentication is required.\n"
                "Set the HF_TOKEN environment variable or run:\n"
                "hf auth login"
            )

        snapshot_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            local_dir=str(DATA_DIR),
            token=token,
        )

    for split, expected_count in EXPECTED_SHARDS.items():

        split_dir = DATA_DIR / split

        if not split_dir.exists():
            raise FileNotFoundError(
                f"Missing dataset directory: {split_dir}"
            )

        shards = sorted(split_dir.glob("*.bin"))

        if len(shards) != expected_count:
            raise RuntimeError(
                f"{split}: expected {expected_count} .bin shards, "
                f"found {len(shards)}."
            )

        metadata_path = split_dir / "metadata.json"

        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Missing metadata file: {metadata_path}"
            )

        print(
            f"{split:12s}: {len(shards)} shards — VALID"
        )

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(
            f"Tokenizer not found: {TOKENIZER_PATH}"
        )

    print("Dataset structure validation: PASSED")


# ======================================================================================
# 5. LOAD TOKENIZER
# ======================================================================================

def load_tokenizer():

    tokenizer = BPETokenizer(
        special_tokens=["<|endoftext|>"]
    )

    tokenizer.load(str(TOKENIZER_PATH))

    print("Tokenizer loaded successfully.")
    print(f"Tokenizer path: {TOKENIZER_PATH}")

    return tokenizer

# ======================================================================================
# 6. LOAD DATASET SPLIT USING MEMORY MAPPING
# ======================================================================================

def load_split(split_name):

    split_dir = DATA_DIR / split_name
    shard_paths = sorted(split_dir.glob("*.bin"))

    shards = []

    story_shard = []
    story_start = []
    story_end = []
    story_lengths = []

    total_tokens = 0
    total_eos = 0

    print(f"\nLoading {split_name} split...")

    for shard_index, path in enumerate(shard_paths):

        tokens = np.memmap(
            path,
            dtype="<u2",
            mode="r",
        )

        if len(tokens) == 0:
            raise ValueError(f"Empty shard: {path}")

        if int(tokens[-1]) != EOS_ID:
            raise ValueError(
                f"Last token is not EOS in shard: {path}"
            )

        eos_positions = np.flatnonzero(
            tokens == EOS_ID
        )

        if len(eos_positions) == 0:
            raise ValueError(
                f"No EOS tokens found in shard: {path}"
            )

        previous_end = 0

        for eos_position in eos_positions:

            start = previous_end
            end = int(eos_position) + 1

            length = end - start

            if length >= 2:
                story_shard.append(shard_index)
                story_start.append(start)
                story_end.append(end)
                story_lengths.append(length)

            previous_end = end

        shards.append(tokens)

        total_tokens += len(tokens)
        total_eos += len(eos_positions)

        print(
            f"  Shard {shard_index + 1:3d}/{len(shard_paths)} "
            f"| tokens: {len(tokens):,} "
            f"| stories: {len(eos_positions):,}"
        )

    story_lengths = np.asarray(
        story_lengths,
        dtype=np.int32,
    )

    result = {
        "shards": shards,
        "story_shard": np.asarray(
            story_shard,
            dtype=np.int32,
        ),
        "story_start": np.asarray(
            story_start,
            dtype=np.int64,
        ),
        "story_end": np.asarray(
            story_end,
            dtype=np.int64,
        ),
        "story_lengths": story_lengths,
    }

    print(f"\n{split_name.upper()} SUMMARY")
    print(f"Shards:         {len(shards):,}")
    print(f"Tokens:         {total_tokens:,}")
    print(f"EOS tokens:     {total_eos:,}")
    print(f"Usable stories: {len(story_lengths):,}")
    print(f"Shortest story: {story_lengths.min():,}")
    print(f"Longest story:  {story_lengths.max():,}")

    return result

# ======================================================================================
# 7. CREATE TRAINING BATCHES
# ======================================================================================

def get_batch(split_data, batch_size, rng):

    x = np.full(
        (batch_size, BLOCK_SIZE),
        EOS_ID,
        dtype=np.int64,
    )

    y = np.full(
        (batch_size, BLOCK_SIZE),
        EOS_ID,
        dtype=np.int64,
    )

    loss_mask = np.zeros(
        (batch_size, BLOCK_SIZE),
        dtype=np.bool_,
    )

    key_valid_mask = np.zeros(
        (batch_size, BLOCK_SIZE),
        dtype=np.bool_,
    )

    number_of_stories = len(
        split_data["story_lengths"]
    )

    selected_stories = rng.integers(
        0,
        number_of_stories,
        size=batch_size,
    )

    for row, story_index in enumerate(selected_stories):

        shard_index = split_data["story_shard"][story_index]

        start = split_data["story_start"][story_index]
        end = split_data["story_end"][story_index]

        story_length = end - start

        if story_length > BLOCK_SIZE + 1:

            max_start = story_length - BLOCK_SIZE - 1

            offset = rng.integers(
                0,
                max_start + 1,
            )

            start += offset
            end = start + BLOCK_SIZE + 1

        tokens = split_data["shards"][shard_index][start:end]

        tokens = np.asarray(
            tokens,
            dtype=np.int64,
        )

        input_tokens = tokens[:-1]
        target_tokens = tokens[1:]

        valid_length = len(input_tokens)

        x[row, :valid_length] = input_tokens
        y[row, :valid_length] = target_tokens

        loss_mask[row, :valid_length] = True
        key_valid_mask[row, :valid_length] = True

    return {
        "x": torch.from_numpy(x),
        "y": torch.from_numpy(y),
        "loss_mask": torch.from_numpy(loss_mask),
        "key_valid_mask": torch.from_numpy(key_valid_mask),
    }

# ======================================================================================
# 8. LOSS FUNCTION
# ======================================================================================

def calculate_loss(logits, targets, loss_mask):

    batch_size, sequence_length, vocab_size = logits.shape

    token_losses = F.cross_entropy(
        logits.reshape(-1, vocab_size),
        targets.reshape(-1),
        reduction="none",
    )

    token_losses = token_losses.view(
        batch_size,
        sequence_length,
    )

    mask = loss_mask.float()

    loss = (
        (token_losses * mask).sum()
        / mask.sum().clamp_min(1)
    )

    return loss

# ======================================================================================
# 9. VALIDATION
# ======================================================================================

@torch.no_grad()
def evaluate(
    model,
    validation_batches,
    device,
    use_amp,
    amp_dtype,
):

    model.eval()

    total_loss = 0.0
    total_tokens = 0

    for batch in validation_batches:

        x = batch["x"].to(device)
        y = batch["y"].to(device)

        loss_mask = batch["loss_mask"].to(device)
        key_valid_mask = batch["key_valid_mask"].to(device)

        with torch.autocast(
            device_type="cuda",
            dtype=amp_dtype,
            enabled=use_amp,
        ):

            logits = model(
                x,
                key_valid_mask=key_valid_mask,
            )

        loss = calculate_loss(
            logits.float(),
            y,
            loss_mask,
        )

        valid_tokens = int(loss_mask.sum().item())

        total_loss += loss.item() * valid_tokens
        total_tokens += valid_tokens

    model.train()

    return total_loss / total_tokens

# ======================================================================================
# 10. CHECKPOINTING
# ======================================================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    scaler,
    step,
    best_validation_loss,
    config,
    history,
    elapsed_training_seconds,
):

    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),

        "step": step,
        "best_validation_loss": best_validation_loss,
        "config": config,

        # New: preserve complete training history.
        "history": history,

        # New: preserve elapsed training time across sessions.
        "elapsed_training_seconds": elapsed_training_seconds,

        # New: preserve the schedule configuration.
        "schedule_config": {
            "steps": config["steps"],
            "warmup_steps": config["warmup_steps"],
            "learning_rate": config["learning_rate"],
        },

        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": DATA_RNG.bit_generator.state,
        "python_rng_state": random.getstate(),

        "cuda_rng_state": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),
    }

    torch.save(checkpoint, path)

def load_checkpoint(
    path,
    model,
    optimizer,
    scaler,
    device,
    current_config,
):
    """
    Restore a complete training checkpoint.

    Returns:
        start_step
        best_validation_loss
        history
        elapsed_training_seconds
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}"
        )

    print("\nLoading checkpoint...")
    print(f"Path: {path}")

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    # 1. Verify learning-rate schedule compatibility.
    saved_schedule = checkpoint.get("schedule_config")

    if saved_schedule is not None:

        current_schedule = {
            "steps": current_config["steps"],
            "warmup_steps": current_config["warmup_steps"],
            "learning_rate": current_config["learning_rate"],
        }

        if saved_schedule != current_schedule:
            raise ValueError(
                "Training schedule mismatch.\n"
                f"Saved schedule:   {saved_schedule}\n"
                f"Current schedule: {current_schedule}\n"
                "Use the same total steps, warmup steps, "
                "and learning rate when resuming."
            )

    else:
        print(
            "WARNING: This is an older checkpoint without "
            "schedule metadata. Schedule compatibility "
            "cannot be verified."
        )

    # Verify settings that affect training continuity.
    saved_config = checkpoint.get("config", {})

    continuity_keys = [
        "batch_size",
        "eval_interval",
        "eval_batches",
        "seed",
    ]

    for key in continuity_keys:

        if key in saved_config:

            if saved_config[key] != current_config[key]:

                raise ValueError(
                    f"Training configuration mismatch for '{key}'.\n"
                    f"Saved:   {saved_config[key]}\n"
                    f"Current: {current_config[key]}"
                )

    # 2. Restore model parameters.
    model.load_state_dict(checkpoint["model"])

    # 3. Restore optimizer state.
    optimizer.load_state_dict(checkpoint["optimizer"])

    # 4. Restore GradScaler state.
    scaler_state = checkpoint.get("scaler", {})

    if scaler_state:
        scaler.load_state_dict(scaler_state)

    # 5. Restore PyTorch CPU RNG.
    torch_rng_state = checkpoint["torch_rng_state"]

    if not isinstance(torch_rng_state, torch.Tensor):
        torch_rng_state = torch.tensor(
            torch_rng_state,
            dtype=torch.uint8,
        )
    else:
        torch_rng_state = torch_rng_state.cpu().to(torch.uint8)

    torch.set_rng_state(torch_rng_state)

    # 6. Restore NumPy RNG.
    DATA_RNG.bit_generator.state = checkpoint["numpy_rng_state"]

    # 7. Restore Python RNG.
    random.setstate(checkpoint["python_rng_state"])

    # 8. Restore CUDA RNG when available.
    cuda_rng_state = checkpoint.get("cuda_rng_state")

    if device.type == "cuda" and cuda_rng_state is not None:

        restored_cuda_states = [
            state.cpu().to(torch.uint8)
            if isinstance(state, torch.Tensor)
            else torch.tensor(state, dtype=torch.uint8)
            for state in cuda_rng_state
        ]

        torch.cuda.set_rng_state_all(restored_cuda_states)

    # 9. Restore training progress.
    start_step = checkpoint["step"] + 1

    best_validation_loss = checkpoint["best_validation_loss"]

    # 10. Restore complete validation history.
    history = checkpoint.get("history", [])

    # 11. Restore accumulated training time.
    elapsed_training_seconds = checkpoint.get(
        "elapsed_training_seconds",
        0.0,
    )

    print("Checkpoint restored successfully.")
    print(f"Previous step:       {checkpoint['step']}")
    print(f"Next step:           {start_step}")
    print(f"Best val loss:       {best_validation_loss:.6f}")
    print(f"History entries:     {len(history)}")
    print(
        f"Previous train time: "
        f"{elapsed_training_seconds / 60:.2f} minutes"
    )

    return (
        start_step,
        best_validation_loss,
        history,
        elapsed_training_seconds,
    )

# ======================================================================================
# 11. MAIN TRAINING FUNCTION
# ======================================================================================

def main():

    global DATA_RNG

    args = parse_args()

    if args.stop_after is not None:
        if not 1 <= args.stop_after <= args.steps:
            raise ValueError(
                "--stop-after must be between 1 and --steps."
            )

    set_seed(args.seed)

    DATA_RNG = np.random.default_rng(args.seed)

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    batch_size = args.batch_size

    if batch_size is None:
        batch_size = 32 if device.type == "cuda" else 8

    training_config = vars(args).copy()
    # Store the actual batch size, not None when using the default.
    training_config["batch_size"] = batch_size

    print("=" * 80)
    print("TINY GPT — LOCAL TRAINING")
    print("=" * 80)

    print(f"Device:      {device}")
    print(f"Batch size:  {batch_size}")
    print(f"Steps:       {args.steps}")
    print(f"Block size:  {BLOCK_SIZE}")

    if device.type == "cpu":
        print(
            "\nNOTE: CPU training can be considerably slower "
            "than the Kaggle GPU run."
        )

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------

    ensure_dataset_exists()
    tokenizer = load_tokenizer()

    train_data = load_split("train")
    validation_data = load_split("validation")

    # Test data is deliberately not used during training.
    # It will be loaded for final evaluation separately.

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------

    config = GPTConfig(
        vocab_size=VOCAB_SIZE,
        block_size=BLOCK_SIZE,
        n_embd=256,
        n_layer=4,
        n_head=4,
        dropout=0.1,
    )

    model = TinyGPT(config).to(device)

    print("\nMODEL")
    print(f"Parameters: {model.count_parameters():,}")

    # ------------------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=0.1,
    )

    # ------------------------------------------------------------------
    # Mixed precision
    # ------------------------------------------------------------------

    use_amp = device.type == "cuda"

    if use_amp and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
        use_scaler = False
    else:
        amp_dtype = torch.float16
        use_scaler = use_amp

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_scaler,
    )

    # ------------------------------------------------------------------
    # Fixed validation batches
    # ------------------------------------------------------------------

    validation_rng = np.random.default_rng(12345)

    validation_batches = [
        get_batch(
            validation_data,
            batch_size,
            validation_rng,
        )
        for _ in range(args.eval_batches)
    ]

    # ------------------------------------------------------------------
    # Resume state
    # ------------------------------------------------------------------

    start_step = 1
    best_validation_loss = float("inf")
    history = []
    previous_elapsed_seconds = 0.0

    if args.resume:

        (
            start_step,
            best_validation_loss,
            history,
            previous_elapsed_seconds,
        ) = load_checkpoint(
            path=LAST_CHECKPOINT_PATH,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            current_config=training_config,
        )

        if start_step > args.steps:
            raise ValueError(
                f"Checkpoint is already at step {start_step - 1}, "
                f"but requested total steps is {args.steps}."
            )
        
    # ------------------------------------------------------------------
    # Training session timing and history
    # ------------------------------------------------------------------
    session_start_time = time.time()
    stop_step = (
        args.steps
        if args.stop_after is None
        else args.stop_after
    )
    history_path = OUTPUT_DIR / "training_history.json"
    model.train()

    for step in range(start_step, stop_step + 1):

        # Learning-rate warmup followed by cosine decay.
        if step <= args.warmup_steps:
            learning_rate = (
                args.learning_rate
                * step
                / max(1, args.warmup_steps)
            )
        else:
            progress = (
                (step - args.warmup_steps)
                / max(1, args.steps - args.warmup_steps)
            )

            progress = min(progress, 1.0)

            minimum_lr = args.learning_rate * 0.1

            learning_rate = minimum_lr + (
                0.5
                * (args.learning_rate - minimum_lr)
                * (1.0 + math.cos(math.pi * progress))
            )

        for param_group in optimizer.param_groups:
            param_group["lr"] = learning_rate

        batch = get_batch(
            train_data,
            batch_size,
            DATA_RNG,
        )

        x = batch["x"].to(device)
        y = batch["y"].to(device)

        loss_mask = batch["loss_mask"].to(device)
        key_valid_mask = batch["key_valid_mask"].to(device)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type="cuda",
            dtype=amp_dtype,
            enabled=use_amp,
        ):

            logits = model(
                x,
                key_valid_mask=key_valid_mask,
            )

        loss = calculate_loss(
            logits.float(),
            y,
            loss_mask,
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite training loss at step {step}."
            )

        if use_scaler:

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
            )

            scaler.step(optimizer)
            scaler.update()

        else:

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
            )

            optimizer.step()

        if step == 1 or step % 100 == 0:

            elapsed = (
                previous_elapsed_seconds
                + time.time()
                - session_start_time
            )

            print(
                f"Step {step:5d}/{args.steps} "
                f"| Loss: {loss.item():.4f} "
                f"| LR: {learning_rate:.6f} "
                f"| Total time: {elapsed / 60:.2f} min"
            )

        # --------------------------------------------------------------
        # Evaluation
        # --------------------------------------------------------------

        if step % args.eval_interval == 0 or step == stop_step:

            validation_loss = evaluate(
                model,
                validation_batches,
                device,
                use_amp,
                amp_dtype,
            )

            validation_perplexity = math.exp(
                min(validation_loss, 20)
            )

            print("\nVALIDATION")
            print(f"Step:       {step}")
            print(f"Loss:       {validation_loss:.6f}")
            print(f"Perplexity: {validation_perplexity:.4f}")

            history.append({
                "step": step,
                "validation_loss": validation_loss,
                "validation_perplexity": validation_perplexity,
            })

            # Save the complete history after every evaluation.
            with open(history_path, "w", encoding="utf-8") as file:
                json.dump(history, file, indent=4)

            # Total training time across all sessions.
            elapsed_training_seconds = (
                previous_elapsed_seconds
                + time.time()
                - session_start_time
            )

            if validation_loss < best_validation_loss:

                best_validation_loss = validation_loss

                save_checkpoint(
                    BEST_CHECKPOINT_PATH,
                    model,
                    optimizer,
                    scaler,
                    step,
                    best_validation_loss,
                    training_config,
                    history,
                    elapsed_training_seconds,
                )

                print("New best checkpoint saved.")

            save_checkpoint(
                LAST_CHECKPOINT_PATH,
                model,
                optimizer,
                scaler,
                step,
                best_validation_loss,
                training_config,
                history,
                elapsed_training_seconds,
            )

            print("Latest checkpoint saved.\n")

            model.train()

    # ==================================================================================
    # 12. SAVE TRAINING HISTORY AND FINAL TIME
    # ==================================================================================

    # Save complete history one final time.
    with open(history_path, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)

    # Include previous sessions and the current session.
    total_training_seconds = (
        previous_elapsed_seconds
        + time.time()
        - session_start_time
    )

    print("=" * 80)

    if stop_step < args.steps:
        print("TRAINING SEGMENT COMPLETED — RESUMPTION PENDING")
    else:
        print("TRAINING COMPLETED")

    print("=" * 80)

    print(f"Planned total steps:  {args.steps}")
    print(f"Completed steps:     {stop_step}")
    print(f"Best validation loss: {best_validation_loss:.6f}")

    print(
        f"Total training time:  "
        f"{total_training_seconds / 60:.2f} minutes"
    )

    print(f"Best checkpoint:      {BEST_CHECKPOINT_PATH}")
    print(f"Latest checkpoint:    {LAST_CHECKPOINT_PATH}")
    print(f"Training history:     {history_path}")


# ======================================================================================
# ENTRY POINT
# ======================================================================================

if __name__ == "__main__":
    main()
# python train.py --steps 10000 --batch-size 32 --eval-interval 500 --eval-batches 10 --learning-rate 3e-4 --warmup-steps 300 --seed 42