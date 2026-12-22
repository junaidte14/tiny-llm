from pathlib import Path
import re

import numpy as np
import torch
import torch.nn as nn

# ==================================================
# 1. PROJECT AND DATASET CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "model" / "data" / "raw" / "tinystories-bpe"
TRAIN_DIR = DATA_DIR / "train"
TOKENIZER_PATH = DATA_DIR / "tokenizer" / "tinystories_tokenizer.json"

# ==================================================
# 2. LOAD TOKENIZER
# ==================================================

from junaid_bpe import BPETokenizer

tokenizer = BPETokenizer(
    special_tokens=["<|endoftext|>"]
)

tokenizer.load(str(TOKENIZER_PATH))

# ==================================================
# 3. LOAD FIRST TRAINING SHARD
# ==================================================

shard_files = sorted(TRAIN_DIR.glob("*.bin"))

if not shard_files:
    raise FileNotFoundError("No training shards found.")

token_array = np.fromfile(
    shard_files[0],
    dtype=np.dtype("<u2")
).astype(np.int64)

# ==================================================
# 4. EXTRACT FIRST STORY AND SENTENCE
# ==================================================

eos_positions = np.flatnonzero(token_array == 0)

if len(eos_positions) == 0:
    raise ValueError("No EOS token found.")

story_ids = token_array[:int(eos_positions[0])].tolist()

story_text = tokenizer.decode(story_ids)

sentences = re.split(
    r"(?<=[.!?])\s+",
    story_text.strip()
)

sentence = next(
    (item.strip() for item in sentences if item.strip()),
    None
)

if sentence is None:
    raise ValueError("No sentence found.")

token_ids = tokenizer.encode(sentence)

tokens = torch.tensor(
    token_ids,
    dtype=torch.long
)

print("=" * 60)
print("POSITIONAL EMBEDDINGS — REAL DATA")
print("=" * 60)

print("Sentence:", sentence)
print("Token IDs:", token_ids)
print("Sequence length:", len(tokens))

for position, token_id in enumerate(token_ids):
    print(
        f"Position {position:2d} | "
        f"ID {token_id:5d} | "
        f"Token {repr(tokenizer.decode([token_id]))}"
    )

# ==================================================
# 5. CREATE EMBEDDING TABLES
# ==================================================

torch.manual_seed(42)

vocab_size = 8192
embedding_dim = 8
max_sequence_length = 32

token_embedding = nn.Embedding(
    num_embeddings=vocab_size,
    embedding_dim=embedding_dim
)

position_embedding = nn.Embedding(
    num_embeddings=max_sequence_length,
    embedding_dim=embedding_dim
)

positions = torch.arange(
    len(tokens),
    dtype=torch.long
)

print("\nEMBEDDING TABLES")
print("-" * 60)

print("Token embedding shape:", token_embedding.weight.shape)
print("Position embedding shape:", position_embedding.weight.shape)

print("Token parameter count:", token_embedding.weight.numel())
print("Position parameter count:", position_embedding.weight.numel())

# ==================================================
# 6. INSPECT POSITIONAL EMBEDDINGS
# ==================================================

print("\nPOSITIONAL VECTORS")
print("-" * 60)

for position in range(len(tokens)):

    token_id = tokens[position].item()
    token_vector = token_embedding(tokens[position])
    position_vector = position_embedding(
        positions[position]
    )

    print(
        f"\nPosition: {position}"
        f"\nToken: {repr(tokenizer.decode([token_id]))}"
        f"\nToken vector: {token_vector.detach()}"
        f"\nPosition vector: {position_vector.detach()}"
    )

# ==================================================
# 7. COMBINE TOKEN AND POSITION EMBEDDINGS
# ==================================================

token_vectors = token_embedding(tokens)
position_vectors = position_embedding(positions)
combined_embeddings = token_vectors + position_vectors

print("\nCOMBINED EMBEDDINGS")
print("-" * 60)

print("Token vectors shape:", token_vectors.shape)
print("Position vectors shape:", position_vectors.shape)
print("Combined shape:", combined_embeddings.shape)

for position in [3, 9]:

    print(f"\nPosition: {position}")
    print(
        "Token:",
        repr(tokenizer.decode([tokens[position].item()]))
    )

    print("Token vector:")
    print(token_vectors[position].detach())

    print("Position vector:")
    print(position_vectors[position].detach())

    print("Combined vector:")
    print(combined_embeddings[position].detach())

# ==================================================
# 8. VALIDATION
# ==================================================

print("\nVALIDATION")
print("-" * 60)

# The token "a" occurs at positions 3 and 9.

assert tokens[3].item() == tokens[9].item()

same_token_embedding = torch.equal(
    token_vectors[3],
    token_vectors[9]
)

different_position_embedding = not torch.equal(
    position_vectors[3],
    position_vectors[9]
)

different_combined_embedding = not torch.equal(
    combined_embeddings[3],
    combined_embeddings[9]
)

print("Same token ID:", tokens[3].item() == tokens[9].item())

print("Same token embedding:", same_token_embedding)

print(
    "Different positional embeddings:",
    different_position_embedding
)

print(
    "Different combined embeddings:",
    different_combined_embedding
)

assert same_token_embedding
assert different_position_embedding
assert different_combined_embedding

print("\nALL VALIDATIONS PASSED")

# ============================================================
# EXPERIMENT 4.1 — TRAINING TOKEN + POSITION EMBEDDINGS
# Using the real TinyStories sentence
# ============================================================

import torch.nn.functional as F

print("\n" + "=" * 70)
print("TRAINING TOKEN AND POSITION EMBEDDINGS")
print("=" * 70)

# ------------------------------------------------------------
# 1. Prepare next-token training examples
# ------------------------------------------------------------

input_tokens = tokens[:-1]
target_tokens = tokens[1:]

input_positions = torch.arange(len(input_tokens))

print("\nINPUT SHAPE:", input_tokens.shape)
print("TARGET SHAPE:", target_tokens.shape)

# ------------------------------------------------------------
# 2. Create a prediction layer
# ------------------------------------------------------------

prediction_layer = nn.Linear(
    embedding_dim,
    vocab_size
)

# ------------------------------------------------------------
# 3. Save initial parameter values
# ------------------------------------------------------------

token_before = token_embedding.weight.detach().clone()
position_before = position_embedding.weight.detach().clone()

# ------------------------------------------------------------
# 4. Create optimizer
# ------------------------------------------------------------

optimizer = torch.optim.Adam(
    list(token_embedding.parameters())
    + list(position_embedding.parameters())
    + list(prediction_layer.parameters()),
    lr=0.03
)

# ------------------------------------------------------------
# 5. Training loop
# ------------------------------------------------------------

training_steps = 300

for step in range(training_steps):

    # Retrieve token embeddings
    token_vectors = token_embedding(input_tokens)

    # Retrieve positional embeddings
    position_vectors = position_embedding(input_positions)

    # Combine both representations
    x = token_vectors + position_vectors

    # Predict next tokens
    logits = prediction_layer(x)

    # Calculate next-token prediction loss
    loss = F.cross_entropy(
        logits,
        target_tokens
    )

    # Reset gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Update parameters
    optimizer.step()

    if step in [0, 9, 49, 99, 199, 299]:
        print(
            f"Step {step + 1:3d} | "
            f"Loss: {loss.item():.6f}"
        )

# ------------------------------------------------------------
# 6. Check whether embeddings changed
# ------------------------------------------------------------

token_after = token_embedding.weight.detach()
position_after = position_embedding.weight.detach()

print("\n" + "-" * 70)
print("PARAMETER UPDATES")
print("-" * 70)

print(
    "Token embeddings changed:",
    not torch.equal(token_before, token_after)
)

print(
    "Position embeddings changed:",
    not torch.equal(position_before, position_after)
)

print(
    "Token embedding change magnitude:",
    (token_after - token_before).norm().item()
)

print(
    "Position embedding change magnitude:",
    (position_after - position_before).norm().item()
)

# ------------------------------------------------------------
# 7. Inspect the two occurrences of token 'a'
# ------------------------------------------------------------

token_a = 259

position_a1 = 3
position_a2 = 9

assert input_tokens[position_a1].item() == token_a
assert input_tokens[position_a2].item() == token_a

token_vector = token_embedding(
    input_tokens[position_a1]
)

# Use the same token embedding with two different positions
position_vector_1 = position_embedding(
    torch.tensor(position_a1)
)

position_vector_2 = position_embedding(
    torch.tensor(position_a2)
)

representation_1 = token_vector + position_vector_1
representation_2 = token_vector + position_vector_2

# Predict next-token distributions
with torch.no_grad():

    logits_1 = prediction_layer(
        representation_1
    )

    logits_2 = prediction_layer(
        representation_2
    )

    probabilities_1 = F.softmax(logits_1, dim=-1)
    probabilities_2 = F.softmax(logits_2, dim=-1)

# ------------------------------------------------------------
# 8. Compare predictions
# ------------------------------------------------------------

print("\n" + "-" * 70)
print("POSITION-DEPENDENT PREDICTIONS")
print("-" * 70)

print("\nOccurrence 1: 'a' at position 3")
print("Actual next token: little")

print(
    "Probability of 'little':",
    probabilities_1[399].item()
)

print("\nOccurrence 2: 'a' at position 9")
print("Actual next token: needle")

print(
    "Probability of 'needle':",
    probabilities_2[4089].item()
)

print(
    "\nAre the two prediction distributions identical?",
    torch.allclose(probabilities_1, probabilities_2)
)

# ------------------------------------------------------------
# 9. Display top predictions
# ------------------------------------------------------------

for name, probabilities in [
    ("Position 3", probabilities_1),
    ("Position 9", probabilities_2)
]:

    top_values, top_indices = torch.topk(
        probabilities,
        k=5
    )

    print(f"\nTop predictions for {name}:")

    for token_id, probability in zip(
        top_indices.tolist(),
        top_values.tolist()
    ):

        token_text = tokenizer.decode([token_id])

        print(
            f"Token: {token_text!r:15} "
            f"Probability: {probability:.6f}"
        )

print("\nEXPERIMENT COMPLETED")