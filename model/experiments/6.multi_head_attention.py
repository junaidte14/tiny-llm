# ============================================================
# EXPERIMENT 6 — MULTI-HEAD SELF-ATTENTION
#
# Purpose:
# Understand how multiple attention heads operate in parallel.
#
# Dataset:
# First sentence from the TinyStories BPE training shard.
#
# This experiment does not train a language model.
# ============================================================

from pathlib import Path
import re
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==================================================
# 1. PROJECT AND DATASET CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "model" / "data" / "raw" / "tinystories-bpe"
TRAIN_DIR = DATA_DIR / "train"
TOKENIZER_PATH = DATA_DIR / "tokenizer" / "tinystories_tokenizer.json"

VOCAB_SIZE = 8192
EMBEDDING_DIM = 8

NUM_HEADS = 2
HEAD_DIM = EMBEDDING_DIM // NUM_HEADS

MAX_SEQUENCE_LENGTH = 32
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
).unsqueeze(0)

batch_size, sequence_length = tokens.shape

print("\nINPUT SENTENCE")
print(sentence)

print("\nToken IDs:")
print(tokens)

print("\nInput shape:", tokens.shape)

# ============================================================
# 4. TOKEN AND POSITIONAL EMBEDDINGS
# ============================================================

token_embedding = nn.Embedding(
    VOCAB_SIZE,
    EMBEDDING_DIM
)

position_embedding = nn.Embedding(
    MAX_SEQUENCE_LENGTH,
    EMBEDDING_DIM
)

positions = torch.arange(sequence_length)

token_vectors = token_embedding(tokens)

position_vectors = position_embedding(positions)

position_vectors = position_vectors.unsqueeze(0)

x = token_vectors + position_vectors

print("\nEMBEDDINGS")
print("Token embeddings:", token_vectors.shape)
print("Position embeddings:", position_vectors.shape)
print("Combined embeddings:", x.shape)

# ============================================================
# 5. SPLIT EMBEDDINGS INTO ATTENTION HEADS
# ============================================================

# Original shape:
# (batch_size, sequence_length, embedding_dim)
#
# Reshape:
# (batch_size, sequence_length, num_heads, head_dim)
#
# Transpose:
# (batch_size, num_heads, sequence_length, head_dim)

x_heads = x.reshape(
    batch_size,
    sequence_length,
    NUM_HEADS,
    HEAD_DIM
)

x_heads = x_heads.transpose(1, 2)

print("\nHEAD INPUTS")
print("Shape after reshape:", (
    batch_size,
    sequence_length,
    NUM_HEADS,
    HEAD_DIM
))

print("Shape after transpose:", x_heads.shape)

# ============================================================
# 6. CREATE INDEPENDENT Q, K, V PROJECTIONS
# ============================================================

query_projections = nn.ModuleList([
    nn.Linear(HEAD_DIM, HEAD_DIM, bias=False)
    for _ in range(NUM_HEADS)
])

key_projections = nn.ModuleList([
    nn.Linear(HEAD_DIM, HEAD_DIM, bias=False)
    for _ in range(NUM_HEADS)
])

value_projections = nn.ModuleList([
    nn.Linear(HEAD_DIM, HEAD_DIM, bias=False)
    for _ in range(NUM_HEADS)
])

# ============================================================
# 7. ATTENTION COMPUTATION FOR EACH HEAD
# ============================================================

causal_mask = torch.triu(
    torch.ones(sequence_length, sequence_length),
    diagonal=1
).bool()

head_outputs = []
head_attention_weights = []

for head_index in range(NUM_HEADS):

    head_input = x_heads[:, head_index, :, :]

    Q = query_projections[head_index](head_input)
    K = key_projections[head_index](head_input)
    V = value_projections[head_index](head_input)

    scores = torch.matmul(
        Q,
        K.transpose(-2, -1)
    ) / math.sqrt(HEAD_DIM)

    masked_scores = scores.masked_fill(
        causal_mask,
        float("-inf")
    )

    attention_weights = torch.softmax(
        masked_scores,
        dim=-1
    )

    attention_output = torch.matmul(
        attention_weights,
        V
    )

    head_outputs.append(attention_output)

    head_attention_weights.append(attention_weights)

    print(f"\nHEAD {head_index + 1}")
    print("Q shape:", Q.shape)
    print("K shape:", K.shape)
    print("V shape:", V.shape)
    print("Attention scores:", scores.shape)
    print("Attention weights:", attention_weights.shape)
    print("Head output:", attention_output.shape)

# ============================================================
# 8. CONCATENATE HEAD OUTPUTS
# ============================================================

# Each head output:
# (batch_size, sequence_length, head_dim)
#
# Concatenated:
# (batch_size, sequence_length, embedding_dim)

concatenated = torch.cat(
    head_outputs,
    dim=-1
)

print("\nCONCATENATED OUTPUT")
print("Shape:", concatenated.shape)

# ============================================================
# 9. FINAL OUTPUT PROJECTION
# ============================================================

output_projection = nn.Linear(
    EMBEDDING_DIM,
    EMBEDDING_DIM
)

multi_head_output = output_projection(concatenated)

print("\nFINAL MULTI-HEAD OUTPUT")
print("Shape:", multi_head_output.shape)

# ============================================================
# 10. VALIDATION
# ============================================================

print("\nVALIDATION")
print("=" * 70)

assert x.shape == (
    batch_size,
    sequence_length,
    EMBEDDING_DIM
)

assert x_heads.shape == (
    batch_size,
    NUM_HEADS,
    sequence_length,
    HEAD_DIM
)

assert concatenated.shape == (
    batch_size,
    sequence_length,
    EMBEDDING_DIM
)

assert multi_head_output.shape == (
    batch_size,
    sequence_length,
    EMBEDDING_DIM
)

for head_index, weights in enumerate(head_attention_weights):

    row_sums = weights.sum(dim=-1)

    assert torch.allclose(
        row_sums,
        torch.ones_like(row_sums),
        atol=1e-6
    )

    future_attention = weights.masked_select(
        causal_mask.unsqueeze(0)
    )

    assert torch.all(future_attention == 0)

    print(f"Head {head_index + 1}:")
    print("  Attention rows sum to one: PASS")
    print("  Future attention blocked:  PASS")

print("\nAll shape and causal masking tests passed.")