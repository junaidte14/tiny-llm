
from pathlib import Path

import numpy as np
import torch

from junaid_bpe import BPETokenizer


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "model" / "data" / "raw" / "tinystories-bpe"
TRAIN_DIR = DATA_DIR / "train"

TOKENIZER_PATH = DATA_DIR / "tokenizer" / "tinystories_tokenizer.json"

TOKEN_DTYPE = np.dtype("<u2")

BLOCK_SIZE = 8
BATCH_SIZE = 4
RANDOM_SEED = 42


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

torch.manual_seed(RANDOM_SEED)

# ============================================================
# 3. LOAD TOKENIZER
# ============================================================

print("=" * 70)
print("LOADING TOKENIZER")
print("=" * 70)

tokenizer = BPETokenizer(
    special_tokens=["<|endoftext|>"]
)

tokenizer.load(str(TOKENIZER_PATH))

print(f"Tokenizer loaded from: {TOKENIZER_PATH}")

print("\n" + "=" * 70)
print("UTF-8 CHARACTER DIAGNOSTIC")
print("=" * 70)

test_text = "“That was an adventure.”"

encoded_ids = tokenizer.encode(test_text)
decoded_text = tokenizer.decode(encoded_ids)

print("Original text:")
print(repr(test_text))

print("\nEncoded IDs:")
print(encoded_ids)

print("\nDecoded text:")
print(repr(decoded_text))

print("\nRound-trip successful:")
print(test_text == decoded_text)

# ============================================================
# 4. LOAD A TRAINING SHARD
# ============================================================

print("\n" + "=" * 70)
print("LOADING TRAINING TOKENS")
print("=" * 70)

shard_files = sorted(TRAIN_DIR.glob("*.bin"))

if not shard_files:
    raise FileNotFoundError(
        f"No binary training shards found in {TRAIN_DIR}"
    )

shard_path = shard_files[0]

print(f"Selected shard: {shard_path.name}")

# Read binary token IDs.
token_array = np.fromfile(
    shard_path,
    dtype=TOKEN_DTYPE
)

# Convert NumPy uint16 values to int64.
# PyTorch embedding layers expect integer token indices.
token_array = token_array.astype(np.int64)

# Convert the NumPy array into a PyTorch tensor.
tokens = torch.from_numpy(token_array)

print(f"Number of tokens: {len(tokens):,}")
print(f"Tensor shape: {tokens.shape}")
print(f"Tensor dtype: {tokens.dtype}")

print("\n" + "=" * 70)
print("TEXT ENCODING QUALITY CHECK")
print("=" * 70)

decoded_shard = tokenizer.decode(tokens.tolist())

suspect_patterns = [
    "â€œ",
    "â€",
    "â€™",
    "Ã©",
    "Ã¡",
    "Ã±",
]

for pattern in suspect_patterns:
    count = decoded_shard.count(pattern)

    print(f"{pattern!r}: {count:,} occurrences")

# ============================================================
# 5. INSPECT RAW TOKEN IDS AND DECODE THEM
# ============================================================

print("\n" + "=" * 70)
print("TOKEN ID AND TEXT INSPECTION")
print("=" * 70)

sample_ids = tokens[:30].tolist()

print("\nFirst 30 token IDs:")
print(sample_ids)

decoded_sample = tokenizer.decode(sample_ids)

print("\nDecoded text:")
print(repr(decoded_sample))


# ============================================================
# 6. CREATE ONE CONTEXT WINDOW
# ============================================================

print("\n" + "=" * 70)
print("CONTEXT WINDOW")
print("=" * 70)

start_position = 10

x = tokens[
    start_position : start_position + BLOCK_SIZE
]

y = tokens[
    start_position + 1 : start_position + BLOCK_SIZE + 1
]

print(f"\nBlock size: {BLOCK_SIZE}")
print(f"Start position: {start_position}")

print("\nInput token IDs (x):")
print(x.tolist())

print("\nTarget token IDs (y):")
print(y.tolist())

print("\nDecoded input:")
print(repr(tokenizer.decode(x.tolist())))

print("\nDecoded target:")
print(repr(tokenizer.decode(y.tolist())))

print("\nInput-target alignment:")

for input_id, target_id in zip(x.tolist(), y.tolist()):
    print(f"{input_id:5d} -> {target_id:5d}")

assert len(x) == BLOCK_SIZE
assert len(y) == BLOCK_SIZE
assert torch.equal(x[1:], y[:-1])

print("\nContext-window alignment: PASS")


# ============================================================
# 7. DEFINE THE BATCH GENERATOR
# ============================================================

def get_batch(data, batch_size, block_size):

    if data.ndim != 1:
        raise ValueError("Expected a one-dimensional token tensor.")

    if len(data) <= block_size:
        raise ValueError("Token stream is too short for this block size.")

    # Select random starting positions.
    start_positions = torch.randint(
        low=0,
        high=len(data) - block_size,
        size=(batch_size,)
    )

    # Build input and target sequences.
    x_sequences = [
        data[start : start + block_size]
        for start in start_positions.tolist()
    ]

    y_sequences = [
        data[start + 1 : start + block_size + 1]
        for start in start_positions.tolist()
    ]

    # Stack individual sequences into batches.
    x_batch = torch.stack(x_sequences)
    y_batch = torch.stack(y_sequences)

    return x_batch, y_batch, start_positions


# ============================================================
# 8. GENERATE A BATCH
# ============================================================

print("\n" + "=" * 70)
print("GENERATING A BATCH")
print("=" * 70)

x_batch, y_batch, start_positions = get_batch(
    data=tokens,
    batch_size=BATCH_SIZE,
    block_size=BLOCK_SIZE
)

print("\nBatch starting positions:")
print(start_positions.tolist())

print("\nInput batch:")
print(x_batch)

print("\nTarget batch:")
print(y_batch)

print(f"\nInput batch shape: {tuple(x_batch.shape)}")
print(f"Target batch shape: {tuple(y_batch.shape)}")

print("\n" + "=" * 70)
print("ORIGINAL DATASET CONTEXT")
print("=" * 70)

for i, start in enumerate(start_positions.tolist()):

    context_start = max(0, start - 20)
    context_end = min(len(tokens), start + BLOCK_SIZE + 20)

    surrounding_ids = tokens[context_start:context_end].tolist()
    surrounding_text = tokenizer.decode(surrounding_ids)

    print(f"\nExample {i + 1}")
    print(f"Starting position: {start}")
    print(f"Inspection range: {context_start} to {context_end}")

    print("Original surrounding text:")
    print(repr(surrounding_text))

# ============================================================
# 9. DECODE EACH BATCH EXAMPLE
# ============================================================

print("\n" + "=" * 70)
print("DECODED BATCH EXAMPLES")
print("=" * 70)

for i in range(BATCH_SIZE):

    input_ids = x_batch[i].tolist()
    target_ids = y_batch[i].tolist()

    input_text = tokenizer.decode(input_ids)
    target_text = tokenizer.decode(target_ids)

    print(f"\nExample {i + 1}")
    print("-" * 50)

    print("Input IDs:")
    print(input_ids)

    print("Input text:")
    print(repr(input_text))

    print("\nTarget IDs:")
    print(target_ids)

    print("Target text:")
    print(repr(target_text))


# ============================================================
# 10. VALIDATE BATCH SHAPES AND ALIGNMENT
# ============================================================

assert x_batch.shape == (BATCH_SIZE, BLOCK_SIZE)
assert y_batch.shape == (BATCH_SIZE, BLOCK_SIZE)

for i in range(BATCH_SIZE):
    assert torch.equal(
        x_batch[i, 1:],
        y_batch[i, :-1]
    )

print("\n" + "=" * 70)
print("VALIDATION")
print("=" * 70)

print("Batch input shape: PASS")
print("Batch target shape: PASS")
print("Next-token alignment: PASS")

print("\nExperiment completed.")
print("No model parameters were created or trained.")
