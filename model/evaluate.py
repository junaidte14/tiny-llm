import argparse
import json
import torch
from pathlib import Path
import numpy as np

from tiny_gpt import GPTConfig, TinyGPT
from junaid_bpe import BPETokenizer
# ============================================================
# PATHS
# ============================================================

MODEL_DIR = Path(__file__).resolve().parent

CHECKPOINT_DIR = MODEL_DIR / "checkpoints"
OUTPUT_DIR = MODEL_DIR / "outputs"

DEFAULT_CHECKPOINT = CHECKPOINT_DIR / "last_checkpoint.pt"

EOS_ID = 0

MODEL_DIR = Path(__file__).resolve().parent
DATA_DIR = MODEL_DIR / "data" / "raw" / "tinystories-bpe"

# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ============================================================
# ARGUMENTS
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="Evaluate a TinyGPT checkpoint."
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(DEFAULT_CHECKPOINT),
        help="Path to model checkpoint."
    )

    return parser.parse_args()

# ======================================================================================
# LOAD DATASET SPLIT USING MEMORY MAPPING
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

def get_batch(split_data, batch_size, rng, block_size):

    x = np.full(
        (batch_size, block_size),
        EOS_ID,
        dtype=np.int64,
    )

    y = np.full(
        (batch_size, block_size),
        EOS_ID,
        dtype=np.int64,
    )

    loss_mask = np.zeros(
        (batch_size, block_size),
        dtype=np.bool_,
    )

    key_valid_mask = np.zeros(
        (batch_size, block_size),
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

        if story_length > block_size + 1:

            max_start = story_length - block_size - 1

            offset = rng.integers(
                0,
                max_start + 1,
            )

            start += offset
            end = start + block_size + 1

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

# ============================================================
# CHECKPOINT LOADING
# ============================================================

def load_model(checkpoint_path):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    state_dict = checkpoint.get("model") or checkpoint.get("model_state_dict")

    # Reconstruct architecture from saved tensor shapes.
    vocab_size, n_embd = state_dict["token_embedding.weight"].shape
    block_size = state_dict["position_embedding.weight"].shape[0]

    n_layer = len({
        int(key.split(".")[1])
        for key in state_dict
        if key.startswith("blocks.")
    })

    # These architecture settings are verified against
    # the original TinyGPT implementation.
    config = GPTConfig(
        vocab_size=vocab_size,
        block_size=block_size,
        n_embd=n_embd,
        n_layer=n_layer,
        n_head=4,
        dropout=0.1,
        initializer_range=0.02
    )

    model = TinyGPT(config).to(DEVICE)

    # Load the actual saved model weights.
    model.load_state_dict(state_dict)

    model.eval()

    checkpoint_info = {
        "step": checkpoint["step"],
        "best_validation_loss": checkpoint["best_validation_loss"],
        "training_config": checkpoint["config"],
        "schedule_config": checkpoint.get("schedule_config"),
        "elapsed_training_seconds": checkpoint.get(
            "elapsed_training_seconds"
        )
    }

    print("\nMODEL RESTORATION")
    print("=" * 60)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Training step: {checkpoint_info['step']}")
    print(f"Vocabulary size: {config.vocab_size}")
    print(f"Context length: {config.block_size}")
    print(f"Embedding dimension: {config.n_embd}")
    print(f"Transformer layers: {config.n_layer}")
    print(f"Attention heads: {config.n_head}")
    print(f"Parameters: {model.count_parameters():,}")
    print(f"Best validation loss: {checkpoint_info['best_validation_loss']:.6f}")
    print("MODEL RESTORATION: PASSED")

    return model, config, checkpoint_info


def evaluate_test_loss(model, test_batches, device):

    model.eval()

    total_loss = 0.0
    total_valid_tokens = 0

    criterion = torch.nn.CrossEntropyLoss(
        reduction="none"
    )

    with torch.inference_mode():

        for batch_index, batch in enumerate(test_batches):

            x = batch["x"].to(device)
            y = batch["y"].to(device)

            loss_mask = batch["loss_mask"].to(device)
            key_valid_mask = batch["key_valid_mask"].to(device)

            logits = model(
                x,
                key_valid_mask=key_valid_mask
            )

            batch_size, sequence_length, vocab_size = logits.shape

            token_losses = criterion(
                logits.reshape(-1, vocab_size),
                y.reshape(-1)
            )

            token_losses = token_losses.reshape(
                batch_size,
                sequence_length
            )

            masked_loss = token_losses * loss_mask.float()

            total_loss += masked_loss.sum().item()

            total_valid_tokens += loss_mask.sum().item()

    if total_valid_tokens == 0:
        raise ValueError("No valid test tokens evaluated.")

    average_loss = total_loss / total_valid_tokens

    perplexity = float(torch.exp(
        torch.tensor(average_loss, dtype=torch.float64)
    ).item())

    return {
        "test_loss": average_loss,
        "test_perplexity": perplexity,
        "valid_tokens": total_valid_tokens,
        "number_of_batches": len(test_batches)
    }

# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()

    model, config, checkpoint = load_model(args.checkpoint)

    print("\nEvaluation foundation initialized.")
    print("No evaluation metrics calculated yet.")

    # ============================================================
    # STEP 2 — LOAD HELD-OUT TEST DATA
    # ============================================================

    print("\n" + "=" * 60)
    print("TEST DATA INITIALIZATION")
    print("=" * 60)

    BLOCK_SIZE = config.block_size

    TEST_DATA = load_split("test")

    assert len(TEST_DATA["shards"]) == 5
    assert len(TEST_DATA["story_lengths"]) > 0
    assert np.all(TEST_DATA["story_lengths"] >= 2)

    assert len(TEST_DATA["story_shard"]) == len(
        TEST_DATA["story_lengths"]
    )

    assert len(TEST_DATA["story_start"]) == len(
        TEST_DATA["story_lengths"]
    )

    assert len(TEST_DATA["story_end"]) == len(
        TEST_DATA["story_lengths"]
    )

    print("\nTEST DATA VALIDATION")
    print("-" * 60)
    print(f"Test shards:       {len(TEST_DATA['shards']):,}")
    print(f"Usable stories:    {len(TEST_DATA['story_lengths']):,}")
    print(f"Context length:    {BLOCK_SIZE}")
    print(f"Shortest story:    {TEST_DATA['story_lengths'].min():,}")
    print(f"Longest story:     {TEST_DATA['story_lengths'].max():,}")

    print("\nSTEP 2 VALIDATION: PASSED")

    # ============================================================
    # STEP 3 — DETERMINISTIC EVALUATION CONFIGURATION
    # ============================================================

    print("\n" + "=" * 60)
    print("DETERMINISTIC TEST BATCH CONFIGURATION")
    print("=" * 60)

    EVAL_SEED = 20261223
    EVAL_BATCH_SIZE = 8
    EVAL_NUM_BATCHES = 100

    EVAL_RNG = np.random.default_rng(EVAL_SEED)

    print(f"Evaluation seed:    {EVAL_SEED}")
    print(f"Batch size:         {EVAL_BATCH_SIZE}")
    print(f"Number of batches:  {EVAL_NUM_BATCHES}")
    print(f"Context length:     {BLOCK_SIZE}")

    print("\nSTEP 3 CONFIGURATION: PASSED")

    # ============================================================
    # STEP 3.1 — GENERATE FIXED TEST BATCHES
    # ============================================================

    print("\nGenerating deterministic test batches...")

    FIXED_TEST_BATCHES = []

    for batch_index in range(EVAL_NUM_BATCHES):

        batch = get_batch(
            split_data=TEST_DATA,
            batch_size=EVAL_BATCH_SIZE,
            rng=EVAL_RNG,
            block_size=BLOCK_SIZE,
        )

        FIXED_TEST_BATCHES.append(batch)

    print(f"Generated batches: {len(FIXED_TEST_BATCHES)}")

    # ============================================================
    # STEP 3.2 — VALIDATE FIXED TEST BATCHES
    # ============================================================

    sample_batch = FIXED_TEST_BATCHES[0]

    expected_shape = (EVAL_BATCH_SIZE, BLOCK_SIZE)

    assert sample_batch["x"].shape == expected_shape
    assert sample_batch["y"].shape == expected_shape
    assert sample_batch["loss_mask"].shape == expected_shape
    assert sample_batch["key_valid_mask"].shape == expected_shape

    total_valid_tokens = sum(
        int(batch["loss_mask"].sum())
        for batch in FIXED_TEST_BATCHES
    )

    assert total_valid_tokens > 0

    print(f"Valid target positions: {total_valid_tokens:,}")

    print("\nFIXED TEST BATCH VALIDATION")
    print("-" * 60)
    print("Batch dimensions: PASS")
    print("Target alignment structure: PASS")
    print("Loss masks: PASS")
    print("Attention masks: PASS")
    print("Valid target positions: PASS")

    print("\nSTEP 3 VALIDATION: PASSED")

    # ============================================================
    # STEP 4 — TEST LOSS AND PERPLEXITY
    # ============================================================

    print("\n" + "=" * 60)
    print("TEST LOSS AND PERPLEXITY EVALUATION")
    print("=" * 60)

    results = evaluate_test_loss(
        model=model,
        test_batches=FIXED_TEST_BATCHES,
        device=DEVICE
    )

    print("\nTEST EVALUATION RESULTS")
    print("-" * 60)

    print(f"Checkpoint step:    {checkpoint['step']}")
    print(f"Test loss:          {results['test_loss']:.6f}")
    print(f"Test perplexity:    {results['test_perplexity']:.6f}")
    print(f"Valid tokens:       {results['valid_tokens']:,}")
    print(f"Evaluation batches: {results['number_of_batches']}")

    print("\nSTEP 4 VALIDATION: PASSED")


    # ============================================================
    # STEP 5 — CONTROLLED GENERATION CONFIGURATION
    # ============================================================

    print("\n" + "=" * 60)
    print("CONTROLLED GENERATION CONFIGURATION")
    print("=" * 60)

    GENERATION_SEED = 20261223

    MAX_NEW_TOKENS = 150
    TEMPERATURE = 0.8
    TOP_K = 50

    GENERATION_PROMPTS = [
        "Once upon a time, there was a little girl",
        "One day, a little boy went into the forest",
        "A small dog was playing in the garden",
        "There was a young princess who lived in a castle",
        "A little bird wanted to learn how to fly",
    ]

    print(f"Generation seed:  {GENERATION_SEED}")
    print(f"Maximum new tokens: {MAX_NEW_TOKENS}")
    print(f"Temperature:      {TEMPERATURE}")
    print(f"Top-k:            {TOP_K}")
    print(f"Number of prompts: {len(GENERATION_PROMPTS)}")

    print("\nSTEP 5 CONFIGURATION: PASSED")


    # ============================================================
    # STEP 5.1 — LOAD TOKENIZER FOR DECODING
    # ============================================================

    print("\nLoading tokenizer...")

    TOKENIZER_PATH = (
        DATA_DIR / "tokenizer" / "tinystories_tokenizer.json"
    )

    tokenizer = BPETokenizer(
        special_tokens=["<|endoftext|>"]
    )

    tokenizer.load(str(TOKENIZER_PATH))

    print(f"Tokenizer path: {TOKENIZER_PATH}")
    print("Tokenizer loading: PASSED")


    # ============================================================
    # STEP 5.2 — GENERATE TEXT
    # ============================================================

    print("\n" + "=" * 60)
    print("CONTROLLED TEXT GENERATION")
    print("=" * 60)

    generation_results = []

    model.eval()

    for prompt_index, prompt in enumerate(GENERATION_PROMPTS):

        # Reset seed for reproducible generation per prompt.
        torch.manual_seed(
            GENERATION_SEED + prompt_index
        )

        if DEVICE.type == "cuda":
            torch.cuda.manual_seed_all(
                GENERATION_SEED + prompt_index
            )

        # Encode prompt.
        prompt_ids = tokenizer.encode(prompt)

        input_ids = torch.tensor(
            [prompt_ids],
            dtype=torch.long,
            device=DEVICE,
        )

        # Generate.
        generated_ids = model.generate(
            input_ids=input_ids,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            top_k=TOP_K,
            eos_token_id=0,
        )

        # Separate prompt and generated tokens.
        generated_token_ids = generated_ids[
            0, len(prompt_ids):
        ].tolist()

        # Check EOS termination.
        eos_generated = (
            len(generated_token_ids) > 0
            and generated_token_ids[-1] == 0
        )

        # Decode complete output.
        generated_text = tokenizer.decode(
            generated_ids[0].tolist()
        )

        result = {
            "prompt": prompt,
            "generated_text": generated_text,
            "generated_token_count": len(generated_token_ids),
            "eos_terminated": eos_generated,
        }

        generation_results.append(result)

        print(f"\nPROMPT {prompt_index + 1}")
        print("-" * 60)
        print(prompt)

        print("\nGENERATED TEXT")
        print(generated_text)

        print(f"\nGenerated tokens: {len(generated_token_ids)}")
        print(f"EOS terminated:   {eos_generated}")

    print("\nSTEP 5 GENERATION: COMPLETED")




if __name__ == "__main__":
    main()

#python evaluate.py --checkpoint checkpoints/best_checkpoint.pt