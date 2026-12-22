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

decoded_text = tokenizer.decode(tokens.tolist())

print("=" * 70)
print("EXPERIMENT 5 — SINGLE-HEAD SELF-ATTENTION")
print("=" * 70)

print("\nSentence:")
print(decoded_text)

print("\nToken IDs:")
print(tokens.tolist())


# ------------------------------------------------------------
# 2. Define embedding dimensions
# ------------------------------------------------------------

vocab_size = 8192
embedding_dim = 8
max_sequence_length = 32

token_embedding = nn.Embedding(
    vocab_size,
    embedding_dim
)

position_embedding = nn.Embedding(
    max_sequence_length,
    embedding_dim
)

positions = torch.arange(len(tokens))

token_vectors = token_embedding(tokens)

position_vectors = position_embedding(positions)

# Add token and positional information
x = token_vectors + position_vectors

# Add batch dimension
x = x.unsqueeze(0)

print("\nINPUT REPRESENTATION")
print("Shape:", x.shape)

# ------------------------------------------------------------
# 3. Create Query, Key and Value projections
# ------------------------------------------------------------

query_layer = nn.Linear(
    embedding_dim,
    embedding_dim,
    bias=False
)

key_layer = nn.Linear(
    embedding_dim,
    embedding_dim,
    bias=False
)

value_layer = nn.Linear(
    embedding_dim,
    embedding_dim,
    bias=False
)

Q = query_layer(x)
K = key_layer(x)
V = value_layer(x)

print("\nQUERY, KEY AND VALUE")
print("Q shape:", Q.shape)
print("K shape:", K.shape)
print("V shape:", V.shape)


# ------------------------------------------------------------
# 4. Calculate attention scores
# ------------------------------------------------------------

scores = torch.matmul(
    Q,
    K.transpose(-2, -1)
)

scores = scores / math.sqrt(embedding_dim)

print("\nATTENTION SCORES")
print("Shape:", scores.shape)

print("\nAttention score matrix:")
print(scores[0].detach())

# CAUSAL MASKING
# ============================================================

# 2. Create a causal mask
sequence_length = x.shape[1]

causal_mask = torch.triu(
    torch.ones(sequence_length, sequence_length),
    diagonal=1
).bool()

print("\nCAUSAL MASK:")
print(causal_mask.int())


# 3. Apply the mask to attention scores
masked_scores = scores.masked_fill(
    causal_mask,
    float("-inf")
)

print("\nMASKED ATTENTION SCORES:")
print(masked_scores[0])


# ------------------------------------------------------------
# 5. Convert scores into attention weights
# ------------------------------------------------------------

# Apply softmax AFTER masking
attention_weights = torch.softmax(
    masked_scores,
    dim=-1
)

print("\nATTENTION WEIGHTS")
print("Shape:", attention_weights.shape)

print("\nAttention weight matrix:")
print(attention_weights[0].detach())


# ------------------------------------------------------------
# 6. Calculate attention output
# ------------------------------------------------------------

output = torch.matmul(
    attention_weights,
    V
)

print("\nATTENTION OUTPUT")
print("Shape:", output.shape)

# ============================================================
# VALIDATION
# ============================================================

# Every attention row should sum to 1
row_sums = attention_weights.sum(dim=-1)

assert torch.allclose(
    row_sums,
    torch.ones_like(row_sums),
    atol=1e-6
)

# Future-token attention probabilities must be zero
future_attention = attention_weights.masked_select(
    causal_mask.unsqueeze(0)
)

assert torch.all(future_attention == 0)

print("\nVALIDATION RESULTS:")
print("Every attention row sums to 1: PASS")
print("No attention to future positions: PASS")
print("Causal masking: PASS")

# ------------------------------------------------------------
# 7. Inspect attention for the token 'needle'
# ------------------------------------------------------------

needle_position = 10

needle_attention = attention_weights[
    0,
    needle_position
]

print("\nATTENTION DISTRIBUTION FOR 'needle'")

for i, weight in enumerate(needle_attention.tolist()):

    token_text = tokenizer.decode([tokens[i].item()])

    print(
        f"Position {i:2d} | "
        f"Token {token_text!r:12} | "
        f"Weight {weight:.6f}"
    )


# ------------------------------------------------------------
# 8. Find the five highest attention weights
# ------------------------------------------------------------

top_values, top_indices = torch.topk(
    needle_attention,
    k=5
)

print("\nTOP FIVE TOKENS ATTENDED TO BY 'needle'")

for index, weight in zip(
    top_indices.tolist(),
    top_values.tolist()
):

    token_text = tokenizer.decode([tokens[index].item()])

    print(
        f"Token: {token_text!r:12} "
        f"Weight: {weight:.6f}"
    )


# ------------------------------------------------------------
# 9. Validate the attention computation
# ------------------------------------------------------------

row_sums = attention_weights.sum(dim=-1)

print("\nVALIDATION")

print(
    "Q/K/V dimensions correct:",
    Q.shape == K.shape == V.shape == (1, 15, 8)
)

print(
    "Attention matrix shape correct:",
    attention_weights.shape == (1, 15, 15)
)

print(
    "Every attention row sums to 1:",
    torch.allclose(
        row_sums,
        torch.ones_like(row_sums),
        atol=1e-6
    )
)

print(
    "Output shape correct:",
    output.shape == x.shape
)


# ======================================================================
# EXPERIMENT 6 — TRAINING SINGLE-HEAD CAUSAL SELF-ATTENTION
# ======================================================================

print("\n")
print("=" * 70)
print("EXPERIMENT 6 — TRAINING CAUSAL SELF-ATTENTION")
print("=" * 70)


# ----------------------------------------------------------------------
# 1. PREPARE NEXT-TOKEN TRAINING DATA
# ----------------------------------------------------------------------

# Use the same 15-token sentence from Experiment 5.
training_token_ids = tokens.detach().clone().long()

# Input: all tokens except the last one.
# Target: all tokens except the first one.
input_tokens = training_token_ids[:-1].unsqueeze(0)
target_tokens = training_token_ids[1:].unsqueeze(0)

sequence_length = input_tokens.shape[1]

print("\nTRAINING DATA")
print("Input shape:", input_tokens.shape)
print("Target shape:", target_tokens.shape)
print("Sequence length:", sequence_length)

assert input_tokens.shape == target_tokens.shape


# ----------------------------------------------------------------------
# 2. DEFINE A TRAINABLE SINGLE-HEAD ATTENTION LANGUAGE MODEL
# ----------------------------------------------------------------------

class TrainableAttentionLM(nn.Module):

    def __init__(self, vocab_size, embedding_dim, max_sequence_length):

        super().__init__()

        # Token embedding table
        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        # Positional embedding table
        self.position_embedding = nn.Embedding(
            max_sequence_length,
            embedding_dim
        )

        # Independent Query, Key and Value projections
        self.query_projection = nn.Linear(
            embedding_dim,
            embedding_dim,
            bias=False
        )

        self.key_projection = nn.Linear(
            embedding_dim,
            embedding_dim,
            bias=False
        )

        self.value_projection = nn.Linear(
            embedding_dim,
            embedding_dim,
            bias=False
        )

        # Convert attention output into vocabulary logits
        self.output_projection = nn.Linear(
            embedding_dim,
            vocab_size
        )

        self.embedding_dim = embedding_dim

    def forward(self, input_ids, return_attention=False):

        batch_size, sequence_length = input_ids.shape

        # --------------------------------------------------------------
        # A. TOKEN + POSITION EMBEDDINGS
        # --------------------------------------------------------------

        positions = torch.arange(
            sequence_length,
            device=input_ids.device
        )

        token_vectors = self.token_embedding(input_ids)

        position_vectors = self.position_embedding(positions)

        x = token_vectors + position_vectors

        # --------------------------------------------------------------
        # B. QUERY, KEY AND VALUE
        # --------------------------------------------------------------

        Q = self.query_projection(x)
        K = self.key_projection(x)
        V = self.value_projection(x)

        # --------------------------------------------------------------
        # C. ATTENTION SCORES
        # --------------------------------------------------------------

        scores = torch.matmul(
            Q,
            K.transpose(-2, -1)
        ) / math.sqrt(self.embedding_dim)

        # --------------------------------------------------------------
        # D. CAUSAL MASK
        # --------------------------------------------------------------

        causal_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                device=input_ids.device
            ),
            diagonal=1
        ).bool()

        masked_scores = scores.masked_fill(
            causal_mask,
            float("-inf")
        )

        # --------------------------------------------------------------
        # E. ATTENTION WEIGHTS
        # --------------------------------------------------------------

        attention_weights = torch.softmax(
            masked_scores,
            dim=-1
        )

        # --------------------------------------------------------------
        # F. WEIGHTED VALUE AGGREGATION
        # --------------------------------------------------------------

        attention_output = torch.matmul(
            attention_weights,
            V
        )

        # --------------------------------------------------------------
        # G. NEXT-TOKEN PREDICTION
        # --------------------------------------------------------------

        logits = self.output_projection(attention_output)

        if return_attention:
            return logits, attention_weights

        return logits


# ----------------------------------------------------------------------
# 3. INITIALIZE MODEL
# ----------------------------------------------------------------------

TRAIN_VOCAB_SIZE = vocab_size
TRAIN_EMBEDDING_DIM = embedding_dim
TRAIN_MAX_SEQUENCE_LENGTH = 32

torch.manual_seed(42)

model = TrainableAttentionLM(
    vocab_size=TRAIN_VOCAB_SIZE,
    embedding_dim=TRAIN_EMBEDDING_DIM,
    max_sequence_length=TRAIN_MAX_SEQUENCE_LENGTH
)

# Keep this experiment on CPU.
device = torch.device("cpu")
model = model.to(device)

input_tokens = input_tokens.to(device)
target_tokens = target_tokens.to(device)

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

trainable_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print("\nMODEL INFORMATION")
print("Device:", device)
print("Vocabulary size:", TRAIN_VOCAB_SIZE)
print("Embedding dimension:", TRAIN_EMBEDDING_DIM)
print("Total parameters:", total_parameters)
print("Trainable parameters:", trainable_parameters)


# ----------------------------------------------------------------------
# 4. INSPECT INITIAL PREDICTIONS
# ----------------------------------------------------------------------

model.eval()

with torch.no_grad():

    initial_logits, initial_attention = model(
        input_tokens,
        return_attention=True
    )

    initial_loss = nn.functional.cross_entropy(
        initial_logits.reshape(-1, TRAIN_VOCAB_SIZE),
        target_tokens.reshape(-1)
    )

initial_attention = initial_attention.detach().clone()

print("\nINITIAL MODEL")
print("Initial loss:", initial_loss.item())
print("Logits shape:", initial_logits.shape)
print("Attention shape:", initial_attention.shape)


# ----------------------------------------------------------------------
# 5. CONFIGURE TRAINING
# ----------------------------------------------------------------------

learning_rate = 0.03
training_steps = 300

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=learning_rate
)

loss_function = nn.CrossEntropyLoss()

print("\nTRAINING CONFIGURATION")
print("Learning rate:", learning_rate)
print("Training steps:", training_steps)


# ----------------------------------------------------------------------
# 6. TRAIN THE MODEL
# ----------------------------------------------------------------------

model.train()

for step in range(1, training_steps + 1):

    # Forward pass
    logits = model(input_tokens)

    # Compare predictions against the correct next tokens
    loss = loss_function(
        logits.reshape(-1, TRAIN_VOCAB_SIZE),
        target_tokens.reshape(-1)
    )

    # Clear gradients from previous iteration
    optimizer.zero_grad()

    # Calculate gradients
    loss.backward()

    # Update model parameters
    optimizer.step()

    if step == 1 or step % 10 == 0 or step == training_steps:

        print(
            f"Step {step:3d}/{training_steps} "
            f"| Loss: {loss.item():.6f}"
        )


# ----------------------------------------------------------------------
# 7. EVALUATE TRAINED MODEL
# ----------------------------------------------------------------------

model.eval()

with torch.no_grad():

    final_logits, final_attention = model(
        input_tokens,
        return_attention=True
    )

    final_loss = loss_function(
        final_logits.reshape(-1, TRAIN_VOCAB_SIZE),
        target_tokens.reshape(-1)
    )

    predictions = final_logits.argmax(dim=-1)

    correct_predictions = (
        predictions == target_tokens
    ).sum().item()

    total_predictions = target_tokens.numel()

    accuracy = (
        correct_predictions / total_predictions
    ) * 100

print("\nFINAL MODEL RESULTS")
print("Initial loss:", initial_loss.item())
print("Final loss:", final_loss.item())
print("Loss reduction (%):",
      (1 - final_loss.item() / initial_loss.item()) * 100)

print("Correct predictions:", correct_predictions)
print("Total predictions:", total_predictions)
print("Training accuracy:", f"{accuracy:.2f}%")


# ----------------------------------------------------------------------
# 8. CHECK WHETHER MODEL PARAMETERS CHANGED
# ----------------------------------------------------------------------

print("\nPARAMETER UPDATE VALIDATION")

for name, parameter in model.named_parameters():

    print(
        f"{name:25s} "
        f"| Requires gradient: {parameter.requires_grad} "
        f"| Gradient exists: {parameter.grad is not None}"
    )


# ----------------------------------------------------------------------
# 9. COMPARE INITIAL AND TRAINED ATTENTION
# ----------------------------------------------------------------------

# Position 10 corresponds to 'needle' in the original sentence.
inspection_position = 10

initial_distribution = initial_attention[
    0, inspection_position
]

final_distribution = final_attention[
    0, inspection_position
]

print("\nATTENTION COMPARISON FOR 'needle'")
print("-" * 70)

for position in range(sequence_length):

    token_id = input_tokens[0, position].item()

    token_text = tokenizer.decode([token_id])

    initial_weight = initial_distribution[position].item()
    final_weight = final_distribution[position].item()

    print(
        f"Position {position:2d} | "
        f"Token: {token_text!r:12s} | "
        f"Initial: {initial_weight:.6f} | "
        f"Trained: {final_weight:.6f}"
    )


# ----------------------------------------------------------------------
# 10. VALIDATE CAUSALITY AFTER TRAINING
# ----------------------------------------------------------------------

trained_causal_mask = torch.triu(
    torch.ones(
        sequence_length,
        sequence_length,
        device=device
    ),
    diagonal=1
).bool()

future_weights = final_attention.masked_select(
    trained_causal_mask.unsqueeze(0)
)

assert torch.all(future_weights == 0)

assert torch.allclose(
    final_attention.sum(dim=-1),
    torch.ones_like(final_attention.sum(dim=-1)),
    atol=1e-6
)

print("\nFINAL VALIDATION")
print("Future attention blocked:", torch.all(future_weights == 0).item())
print("Attention rows sum to 1:",
      torch.allclose(
          final_attention.sum(dim=-1),
          torch.ones_like(final_attention.sum(dim=-1)),
          atol=1e-6
      ))

print("\nEXPERIMENT 6 COMPLETED")

