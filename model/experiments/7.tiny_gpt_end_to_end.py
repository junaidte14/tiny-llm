
# ==========================================================================================
# EXPERIMENT 7 — COMPLETE TINY GPT: END-TO-END TRAINING
#
# Objective:
# Build a small decoder-only Transformer language model from scratch.
#
# This experiment includes:
#   1. Loading our published BPE tokenizer.
#   2. Loading real TinyStories text.
#   3. Converting text into token IDs.
#   4. Creating next-token training examples.
#   5. Token embeddings.
#   6. Positional embeddings.
#   7. Multi-head causal self-attention.
#   8. Residual connections.
#   9. Layer normalization.
#  10. Feed-forward networks.
#  11. Complete Transformer blocks.
#  12. Stacking Transformer blocks.
#  13. Language model output head.
#  14. Cross-entropy loss.
#  15. Backpropagation and optimization.
#  16. Training evaluation.
#  17. Autoregressive text generation.
#
# Dataset:
# First three sentences from the first TinyStories training story.
#
# IMPORTANT:
# This is a small overfitting experiment, not full language-model training.
# We are validating the complete architecture and learning pipeline.
# ==========================================================================================


# ==========================================================================================
# PHASE 1 — IMPORTS AND CONFIGURATION
# ==========================================================================================

import math
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path
from junaid_bpe import BPETokenizer

# Fix random seeds so that experiments are reproducible.
torch.manual_seed(42)
np.random.seed(42)

# Our first complete model configuration.
VOCAB_SIZE = 8192

EMBEDDING_DIM = 32
NUM_HEADS = 4
NUM_LAYERS = 2

HEAD_DIM = EMBEDDING_DIM // NUM_HEADS
FEED_FORWARD_DIM = EMBEDDING_DIM * 4

BLOCK_SIZE = 128
DROPOUT = 0.0

LEARNING_RATE = 0.003
TRAINING_STEPS = 500

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


print("=" * 90)
print("EXPERIMENT 7 — COMPLETE TINY GPT")
print("=" * 90)

print("Device:", DEVICE)
print("Vocabulary size:", VOCAB_SIZE)
print("Embedding dimension:", EMBEDDING_DIM)
print("Attention heads:", NUM_HEADS)
print("Transformer blocks:", NUM_LAYERS)
print("Head dimension:", HEAD_DIM)
print("Feed-forward dimension:", FEED_FORWARD_DIM)
print("Context length:", BLOCK_SIZE)


assert EMBEDDING_DIM % NUM_HEADS == 0, (
    "Embedding dimension must be divisible by number of heads."
)


# ==========================================================================================
# PHASE 2 — LOAD OUR TOKENIZER AND REAL DATA
# ==========================================================================================

# Locate the project root.
# Script location:
# tiny-llm/model/experiments/7.tiny_gpt_end_to_end.py
#
# parents[0] = experiments
# parents[1] = model
# parents[2] = tiny-llm

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TOKENIZER_PATH = (
    PROJECT_ROOT
    / "model"
    / "data"
    / "raw"
    / "tinystories-bpe"
    / "tokenizer"
    / "tinystories_tokenizer.json"
)

SHARD_PATH = (
    PROJECT_ROOT
    / "model"
    / "data"
    / "raw"
    / "tinystories-bpe"
    / "train"
    / "shard_00000.bin"
)

tokenizer = BPETokenizer(
    special_tokens=["<|endoftext|>"]
)

tokenizer.load(str(TOKENIZER_PATH))

print("\nTokenizer loaded successfully.")


# Load the first training shard as little-endian uint16.
# Each token ID occupies two bytes.
data = np.memmap(
    SHARD_PATH,
    dtype="<u2",
    mode="r"
)

# Our dataset uses token ID 0 for EOS.
# Find the first story boundary.
eos_id = 0

first_story_end = np.where(data == eos_id)[0][0]

first_story_tokens = np.asarray(
    data[:first_story_end],
    dtype=np.int64
)

# Decode the actual first story.
first_story_text = tokenizer.decode(
    first_story_tokens.tolist()
)

# Select three sentences that we already inspected in our earlier experiments.
# Using three sentences from one story keeps the example coherent.
SAMPLE_TEXT = (
    "One day, a little girl named Lily found a needle in her room. "
    "She knew it was difficult to play with it because it was sharp. "
    "Lily wanted to share the needle with her mom, so she could sew a button on her shirt."
)

# Verify that the selected sample really exists in the loaded dataset.
# Normalize whitespace to avoid false failures caused by line breaks.
normalized_story = re.sub(r"\s+", " ", first_story_text).strip()
normalized_sample = re.sub(r"\s+", " ", SAMPLE_TEXT).strip()

if normalized_sample not in normalized_story:
    raise ValueError(
        "The selected sample was not found in the first training story. "
        "Please inspect the story text before continuing."
    )

print("\nTRAINING TEXT")
print("-" * 90)
print(SAMPLE_TEXT)

# ==========================================================================================
# PHASE 3 — TOKENIZATION AND NEXT-TOKEN TRAINING DATA
# ==========================================================================================

# Convert our three sentences into token IDs.
token_ids = tokenizer.encode(SAMPLE_TEXT)

# Check that token IDs are within our vocabulary.
assert min(token_ids) >= 0
assert max(token_ids) < VOCAB_SIZE

tokens = torch.tensor(
    token_ids,
    dtype=torch.long
)

print("\nTOKENIZATION")
print("Number of tokens:", len(token_ids))
print("Token tensor shape:", tokens.shape)

# Verify that encoding and decoding preserve the sample.
decoded_text = tokenizer.decode(token_ids)

assert decoded_text == SAMPLE_TEXT

print("Tokenizer round-trip: PASS")

# Next-token prediction:
#
# Input:  [A, B, C, D]
# Target: [B, C, D, E]
#
# At each position, the model predicts the next token.
#
# We do not include the last input token because it has no following
# target token inside this selected training sequence.

input_tokens = tokens[:-1].unsqueeze(0)
target_tokens = tokens[1:].unsqueeze(0)

input_tokens = input_tokens.to(DEVICE)
target_tokens = target_tokens.to(DEVICE)

BATCH_SIZE, SEQUENCE_LENGTH = input_tokens.shape

assert SEQUENCE_LENGTH <= BLOCK_SIZE

print("\nTRAINING DATA")
print("Input shape:", input_tokens.shape)
print("Target shape:", target_tokens.shape)
print("Sequence length:", SEQUENCE_LENGTH)


# ==========================================================================================
# PHASE 4 — MULTI-HEAD CAUSAL SELF-ATTENTION
# ==========================================================================================

class CausalSelfAttention(nn.Module):

    def __init__(self, embedding_dim, num_heads, block_size, dropout):

        super().__init__()

        assert embedding_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        # One projection generates queries, keys and values together.
        #
        # Each token representation is projected into 3 * embedding_dim.
        # We later split this result into Q, K and V.
        self.qkv_projection = nn.Linear(
            embedding_dim,
            3 * embedding_dim
        )

        # After attention, combine all heads through another projection.
        self.output_projection = nn.Linear(
            embedding_dim,
            embedding_dim
        )

        self.attention_dropout = nn.Dropout(dropout)
        self.residual_dropout = nn.Dropout(dropout)

        # A causal mask prevents a token from accessing future positions.
        #
        # True means the position must be blocked.
        #
        # Example for four positions:
        #
        # [[False, True,  True,  True ],
        #  [False, False, True,  True ],
        #  [False, False, False, True ],
        #  [False, False, False, False]]
        #
        # register_buffer means this tensor moves with the model device
        # but is not a trainable parameter.

        causal_mask = torch.triu(
            torch.ones(block_size, block_size, dtype=torch.bool),
            diagonal=1
        )

        self.register_buffer(
            "causal_mask",
            causal_mask
        )


    def forward(self, x):

        B, T, C = x.shape

        # Generate Q, K and V.
        qkv = self.qkv_projection(x)

        # Split the final dimension into three parts.
        #
        # Before:
        # (B, T, 3 * C)
        #
        # After:
        # (B, T, 3, num_heads, head_dim)

        qkv = qkv.reshape(
            B,
            T,
            3,
            self.num_heads,
            self.head_dim
        )

        # Move the Q/K/V dimension to the front.
        #
        # Shape:
        # (3, B, num_heads, T, head_dim)

        qkv = qkv.permute(2, 0, 3, 1, 4)

        Q, K, V = qkv.unbind(0)

        # Calculate scaled dot-product attention scores.
        #
        # K.transpose(-2, -1) changes:
        # (B, H, T, D) -> (B, H, D, T)
        #
        # Scores:
        # (B, H, T, T)

        scores = torch.matmul(
            Q,
            K.transpose(-2, -1)
        ) / math.sqrt(self.head_dim)

        # Prevent future-token access before softmax.
        masked_scores = scores.masked_fill(
            self.causal_mask[:T, :T],
            float("-inf")
        )

        # Convert scores into attention probabilities.
        attention_weights = torch.softmax(
            masked_scores,
            dim=-1
        )

        attention_weights = self.attention_dropout(
            attention_weights
        )

        # Weighted combination of values.
        #
        # Result:
        # (B, H, T, D)

        attention_output = torch.matmul(
            attention_weights,
            V
        )

        # Bring sequence length back before the head dimension.
        #
        # (B, H, T, D) -> (B, T, H, D)

        attention_output = attention_output.transpose(1, 2).contiguous()

        # Concatenate all attention heads.
        #
        # (B, T, H, D) -> (B, T, C)

        attention_output = attention_output.reshape(
            B,
            T,
            C
        )

        # Mix information from different heads.
        attention_output = self.output_projection(
            attention_output
        )

        return self.residual_dropout(attention_output)


# ==========================================================================================
# PHASE 5 — FEED-FORWARD NETWORK
# ==========================================================================================

class FeedForwardNetwork(nn.Module):

    def __init__(self, embedding_dim, hidden_dim, dropout):

        super().__init__()

        self.network = nn.Sequential(

            # Expand the feature dimension.
            nn.Linear(
                embedding_dim,
                hidden_dim
            ),

            # GELU introduces non-linearity.
            nn.GELU(),

            # Project back to the original embedding dimension.
            nn.Linear(
                hidden_dim,
                embedding_dim
            ),

            nn.Dropout(dropout)
        )


    def forward(self, x):

        return self.network(x)


# ==========================================================================================
# PHASE 6 — COMPLETE TRANSFORMER BLOCK
# ==========================================================================================

class TransformerBlock(nn.Module):

    def __init__(
        self,
        embedding_dim,
        num_heads,
        feed_forward_dim,
        block_size,
        dropout
    ):

        super().__init__()

        # Layer normalization before attention.
        self.ln1 = nn.LayerNorm(embedding_dim)

        # Multi-head causal self-attention.
        self.attention = CausalSelfAttention(
            embedding_dim,
            num_heads,
            block_size,
            dropout
        )

        # Layer normalization before feed-forward network.
        self.ln2 = nn.LayerNorm(embedding_dim)

        # Position-wise feed-forward network.
        self.feed_forward = FeedForwardNetwork(
            embedding_dim,
            feed_forward_dim,
            dropout
        )


    def forward(self, x):

        # PRE-NORM ARCHITECTURE:
        #
        # First normalize x, then apply attention.
        #
        # Residual connection:
        # x = original x + attention transformation

        x = x + self.attention(
            self.ln1(x)
        )

        # Normalize the updated representation.
        # Apply the feed-forward network.
        # Add another residual connection.

        x = x + self.feed_forward(
            self.ln2(x)
        )

        return x


# ==========================================================================================
# PHASE 7 — COMPLETE GPT LANGUAGE MODEL
# ==========================================================================================

class TinyGPT(nn.Module):

    def __init__(self):

        super().__init__()

        # Each token ID is mapped to a trainable vector.
        self.token_embedding = nn.Embedding(
            VOCAB_SIZE,
            EMBEDDING_DIM
        )

        # Each sequence position has a trainable positional vector.
        self.position_embedding = nn.Embedding(
            BLOCK_SIZE,
            EMBEDDING_DIM
        )

        self.embedding_dropout = nn.Dropout(DROPOUT)

        # Stack multiple independent Transformer blocks.
        self.blocks = nn.ModuleList([

            TransformerBlock(
                EMBEDDING_DIM,
                NUM_HEADS,
                FEED_FORWARD_DIM,
                BLOCK_SIZE,
                DROPOUT
            )

            for _ in range(NUM_LAYERS)
        ])

        # Normalize the final hidden representations.
        self.final_layer_norm = nn.LayerNorm(
            EMBEDDING_DIM
        )

        # Map each hidden representation to vocabulary logits.
        #
        # Bias is disabled because we will tie the output weight
        # to the input token embedding matrix.
        self.language_model_head = nn.Linear(
            EMBEDDING_DIM,
            VOCAB_SIZE,
            bias=False
        )

        # Weight tying:
        #
        # The input token embedding matrix and output projection
        # share the same trainable weight matrix.
        #
        # This reduces the number of independent parameters.
        self.language_model_head.weight = (
            self.token_embedding.weight
        )

        # Initialize parameters.
        self.apply(self._initialize_weights)


    def _initialize_weights(self, module):

        if isinstance(module, nn.Linear):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )


    def forward(self, token_ids, targets=None):

        B, T = token_ids.shape

        if T > BLOCK_SIZE:
            raise ValueError(
                "Input sequence exceeds configured context length."
            )

        # Generate position IDs: 0, 1, 2, ..., T-1.
        positions = torch.arange(
            T,
            device=token_ids.device
        )

        # Look up token embeddings.
        token_vectors = self.token_embedding(token_ids)

        # Look up positional embeddings.
        position_vectors = self.position_embedding(positions)

        # Add token and positional information.
        x = token_vectors + position_vectors

        x = self.embedding_dropout(x)

        # Pass representations through all Transformer blocks.
        for block in self.blocks:

            x = block(x)

        # Final normalization.
        x = self.final_layer_norm(x)

        # Predict vocabulary scores for every sequence position.
        logits = self.language_model_head(x)

        # Shape:
        # (B, T, VOCAB_SIZE)

        loss = None

        if targets is not None:

            # Cross-entropy expects:
            # predictions: (number_of_predictions, vocabulary_size)
            # targets:     (number_of_predictions)
            #
            # Flatten batch and sequence dimensions.

            loss = F.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE),
                targets.reshape(-1)
            )

        return logits, loss


# ==========================================================================================
# PHASE 8 — INITIALIZE MODEL AND INSPECT PARAMETERS
# ==========================================================================================

model = TinyGPT().to(DEVICE)

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

trainable_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print("\nMODEL ARCHITECTURE")
print("-" * 90)

print(model)

print("\nTotal parameters:", total_parameters)
print("Trainable parameters:", trainable_parameters)

# Confirm that input and output embeddings share the same weight.
assert (
    model.token_embedding.weight.data_ptr()
    ==
    model.language_model_head.weight.data_ptr()
)

print("Input/output weight tying: PASS")


# ==========================================================================================
# PHASE 9 — INITIAL FORWARD PASS AND LOSS
# ==========================================================================================

# Before training, ask the model to predict the next token.
# The predictions will initially be poor because parameters are random.

model.train()

initial_logits, initial_loss = model(
    input_tokens,
    target_tokens
)

print("\nINITIAL FORWARD PASS")
print("Logits shape:", initial_logits.shape)
print("Initial loss:", initial_loss.item())

assert initial_logits.shape == (
    BATCH_SIZE,
    SEQUENCE_LENGTH,
    VOCAB_SIZE
)


# ==========================================================================================
# PHASE 10 — OPTIMIZER
# ==========================================================================================

# AdamW updates trainable model parameters using gradients.
#
# Learning rate controls the update magnitude.
# Weight decay provides regularization.
#
# This is a small experimental setting, not our final training configuration.

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.01
)

print("\nOPTIMIZER")
print("Optimizer: AdamW")
print("Learning rate:", LEARNING_RATE)
print("Training steps:", TRAINING_STEPS)


# ==========================================================================================
# PHASE 11 — COMPLETE TRAINING LOOP
# ==========================================================================================

loss_history = []

print("\nTRAINING")
print("=" * 90)

for step in range(1, TRAINING_STEPS + 1):

    # Set the model to training mode.
    model.train()

    # Clear gradients left over from the previous step.
    optimizer.zero_grad(set_to_none=True)

    # Forward pass:
    # Predict the next token at every input position.
    logits, loss = model(
        input_tokens,
        target_tokens
    )

    # Backpropagation:
    # Calculate gradients for all trainable parameters.
    loss.backward()

    # Gradient clipping prevents excessively large gradients.
    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    # Update parameters using AdamW.
    optimizer.step()

    loss_history.append(loss.item())

    # Print progress every 50 steps.
    if step == 1 or step % 50 == 0:

        print(
            f"Step {step:4d}/{TRAINING_STEPS} "
            f"| Loss: {loss.item():.6f}"
        )


# ==========================================================================================
# PHASE 12 — FINAL TRAINING EVALUATION
# ==========================================================================================

# Evaluation mode disables training-only dropout behavior.
model.eval()

with torch.no_grad():

    final_logits, final_loss = model(
        input_tokens,
        target_tokens
    )

    # Select the most likely token at each position.
    predictions = final_logits.argmax(dim=-1)

    # Compare predictions against expected next tokens.
    correct_predictions = (
        predictions == target_tokens
    ).sum().item()

    total_predictions = target_tokens.numel()

    training_accuracy = (
        correct_predictions / total_predictions
    ) * 100


initial_loss_value = initial_loss.item()
final_loss_value = final_loss.item()

loss_reduction = (
    (initial_loss_value - final_loss_value)
    / initial_loss_value
) * 100


print("\nFINAL TRAINING RESULTS")
print("=" * 90)

print(f"Initial loss:       {initial_loss_value:.6f}")
print(f"Final loss:         {final_loss_value:.6f}")
print(f"Loss reduction:     {loss_reduction:.2f}%")

print(
    f"Correct predictions: {correct_predictions}/{total_predictions}"
)

print(f"Training accuracy:  {training_accuracy:.2f}%")


# ==========================================================================================
# PHASE 13 — CAUSAL MASK VALIDATION
# ==========================================================================================

# We verify that changing a future input token does not change
# predictions at earlier positions.
#
# If causality is correctly implemented, earlier positions cannot
# access the modified future token.

with torch.no_grad():

    original_logits, _ = model(input_tokens)

    modified_tokens = input_tokens.clone()

    test_position = min(5, SEQUENCE_LENGTH - 1)

    modified_tokens[0, test_position] = (
        modified_tokens[0, test_position] + 1
    ) % VOCAB_SIZE

    modified_logits, _ = model(modified_tokens)

    earlier_logits_original = original_logits[:, :test_position, :]
    earlier_logits_modified = modified_logits[:, :test_position, :]

    causal_validation = torch.allclose(
        earlier_logits_original,
        earlier_logits_modified,
        atol=1e-6
    )


print("\nCAUSAL VALIDATION")
print("Changing a future token leaves earlier predictions unchanged:",
      causal_validation)

assert causal_validation


# ==========================================================================================
# PHASE 14 — AUTOREGRESSIVE TEXT GENERATION
# ==========================================================================================

@torch.no_grad()
def generate(model, prompt_ids, max_new_tokens):

    model.eval()

    generated = prompt_ids.clone()

    for _ in range(max_new_tokens):

        # Keep only the most recent tokens that fit in the context.
        context = generated[:, -BLOCK_SIZE:]

        # Obtain predictions.
        logits, _ = model(context)

        # Use the final position's vocabulary scores.
        next_token_logits = logits[:, -1, :]

        # Greedy decoding:
        # Choose the token with the highest probability.
        next_token = torch.argmax(
            next_token_logits,
            dim=-1,
            keepdim=True
        )

        # Append the predicted token.
        generated = torch.cat(
            [generated, next_token],
            dim=1
        )

    return generated


# Use the first sentence as the generation prompt.
PROMPT_TEXT = (
    "One day, a little girl named Lily found a needle in her room."
)

prompt_ids = tokenizer.encode(PROMPT_TEXT)

prompt_tensor = torch.tensor(
    prompt_ids,
    dtype=torch.long
).unsqueeze(0).to(DEVICE)

# Generate as many tokens as remain in our three-sentence sample.
new_tokens = len(token_ids) - len(prompt_ids)

generated_ids = generate(
    model,
    prompt_tensor,
    max_new_tokens=new_tokens
)

generated_text = tokenizer.decode(
    generated_ids[0].tolist()
)

print("\nTEXT GENERATION")
print("=" * 90)

print("PROMPT:")
print(PROMPT_TEXT)

print("\nGENERATED TEXT:")
print(generated_text)


# ==========================================================================================
# PHASE 15 — FINAL EXPERIMENT SUMMARY
# ==========================================================================================

print("\nEXPERIMENT SUMMARY")
print("=" * 90)

print("Tokenizer loading:             PASS")
print("Real dataset sample verified:  PASS")
print("Tokenization:                  PASS")
print("Next-token data preparation:   PASS")
print("Complete Transformer forward:  PASS")
print("Loss computation:              PASS")
print("Backpropagation and training:  PASS")
print("Causal masking:                 PASS")
print("Autoregressive generation:     PASS")

print("\nExperiment 7 completed.")
print(
    "Remember: successful training on three sentences "
    "does not demonstrate general language understanding."
)
