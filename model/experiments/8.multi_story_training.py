# ==========================================================================================
# EXPERIMENT 8 — MULTI-STORY TINY GPT TRAINING
#
# Objective:
# Validate our complete GPT architecture on multiple TinyStories.
#
# Differences from Experiment 7:
#   - Multiple training stories instead of one sentence sequence.
#   - Separate validation stories.
#   - Story-aware random context-window sampling.
#   - Mini-batch training.
#   - Training and validation loss monitoring.
#   - Best-model checkpoint saving.
#   - CPU/GPU throughput measurement.
#   - Generation from a held-out validation prompt.
#
# IMPORTANT:
# This is still an intermediate experiment, not full-dataset training.
# The test split remains untouched.
# ==========================================================================================


# ==========================================================================================
# PHASE 1 — IMPORTS AND CONFIGURATION
# ==========================================================================================

import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path
from junaid_bpe import BPETokenizer

# Reproducibility.
torch.manual_seed(42)
np.random.seed(42)

# Dataset configuration.
VOCAB_SIZE = 8192
EOS_ID = 0

TRAIN_SHARD_LIMIT = 2
VALIDATION_SHARD_LIMIT = 1


# Model configuration.
EMBEDDING_DIM = 32
NUM_HEADS = 4
NUM_LAYERS = 2

HEAD_DIM = EMBEDDING_DIM // NUM_HEADS
FEED_FORWARD_DIM = EMBEDDING_DIM * 4

BLOCK_SIZE = 64
DROPOUT = 0.0

# Training configuration.
BATCH_SIZE = 4
TRAINING_STEPS = 500

LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.01

EVALUATION_INTERVAL = 50
EVALUATION_BATCHES = 20

MAX_GENERATION_TOKENS = 40

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_ROOT
    / "model"
    / "data"
    / "raw"
    / "tinystories-bpe"
)

TOKENIZER_PATH = (
    DATA_DIR
    / "tokenizer"
    / "tinystories_tokenizer.json"
)

CHECKPOINT_DIR = (
    PROJECT_ROOT
    / "model"
    / "checkpoints"
)

CHECKPOINT_PATH = (
    CHECKPOINT_DIR
    / "experiment_08_best.pt"
)


print("=" * 90)
print("EXPERIMENT 8 — MULTI-STORY TINY GPT TRAINING")
print("=" * 90)

print("Device:", DEVICE)
print("Training shards:", TRAIN_SHARD_LIMIT)
print("Validation shards:", VALIDATION_SHARD_LIMIT)
print("Context length:", BLOCK_SIZE)
print("Batch size:", BATCH_SIZE)
print("Training steps:", TRAINING_STEPS)
print("Learning rate:", LEARNING_RATE)

assert EMBEDDING_DIM % NUM_HEADS == 0

# ==========================================================================================
# PHASE 2 — LOAD TOKENIZER
# ==========================================================================================

tokenizer = BPETokenizer(
    special_tokens=["<|endoftext|>"]
)
tokenizer.load(str(TOKENIZER_PATH))

print("\nTokenizer loaded successfully.")

# ==========================================================================================
# PHASE 3 — LOAD STORIES WITHOUT CROSSING STORY BOUNDARIES
# ==========================================================================================

def load_stories(split, shard_limit):
    """
    Load complete stories from a selected number of dataset shards.

    Each story ends with EOS_ID.

    We preserve EOS as the final token of each story. This allows
    the model to learn when a story ends.

    We never concatenate separate stories into one training example.
    """

    split_dir = DATA_DIR / split

    shard_paths = sorted(
        split_dir.glob("shard_*.bin")
    )

    if not shard_paths:
        raise FileNotFoundError(
            f"No binary shards found in {split_dir}"
        )

    selected_shards = shard_paths[:shard_limit]

    stories = []

    total_tokens = 0
    total_eos = 0

    print(f"\nLoading {split} stories...")

    for shard_path in selected_shards:

        # Dataset format: little-endian uint16.
        mapped_data = np.memmap(
            shard_path,
            dtype="<u2",
            mode="r"
        )

        # Convert to int64 for PyTorch compatibility.
        shard = np.asarray(
            mapped_data,
            dtype=np.int64
        )

        total_tokens += len(shard)

        # Locate every EOS token.
        boundaries = np.flatnonzero(
            shard == EOS_ID
        )

        total_eos += len(boundaries)

        start = 0

        # Extract one complete story at a time.
        for end in boundaries:

            story = shard[start:end + 1]

            if len(story) >= 2:

                stories.append(story.copy())

            start = end + 1

        # Metadata says story boundaries are preserved.
        # An unfinished trailing sequence should not silently
        # become a training example.
        if start != len(shard):

            raise ValueError(
                f"Shard {shard_path.name} contains tokens "
                "after the last EOS boundary. "
                "Inspect shard integrity before training."
            )

        print(
            f"Loaded {shard_path.name}: "
            f"{len(shard):,} tokens, "
            f"{len(boundaries):,} stories"
        )

    # Only use stories long enough to produce a complete
    # fixed-length context and next-token target.
    #
    # For BLOCK_SIZE=64, a story must contain at least 65 tokens.
    eligible_stories = [
        story
        for story in stories
        if len(story) >= BLOCK_SIZE + 1
    ]

    print(f"\n{split.upper()} SUMMARY")
    print("Shards loaded:", len(selected_shards))
    print("Total tokens:", f"{total_tokens:,}")
    print("EOS boundaries:", f"{total_eos:,}")
    print("Complete stories:", f"{len(stories):,}")
    print("Eligible stories:", f"{len(eligible_stories):,}")

    if not eligible_stories:
        raise ValueError(
            f"No stories in {split} are long enough "
            f"for context length {BLOCK_SIZE}."
        )

    return eligible_stories


# Training and validation are loaded independently.
train_stories = load_stories(
    "train",
    TRAIN_SHARD_LIMIT
)

validation_stories = load_stories(
    "validation",
    VALIDATION_SHARD_LIMIT
)

# ==========================================================================================
# PHASE 4 — RANDOM STORY-AWARE MINI-BATCH SAMPLING
# ==========================================================================================

def get_batch(stories, batch_size, block_size, rng):
    """
    Sample random context windows from complete stories.

    For a selected story:

        Story:  [A, B, C, D, E, F, EOS]

        Input:  [A, B, C, D]
        Target: [B, C, D, E]

    A window never crosses its story boundary.

    The final EOS token can appear as a target, teaching the model
    how to end a story.
    """

    x_batch = []
    y_batch = []

    for _ in range(batch_size):

        # Select a random eligible story.
        story_index = int(
            rng.integers(0, len(stories))
        )

        story = stories[story_index]

        # A story of length L permits starts from:
        # 0 through L - block_size - 1.
        #
        # NumPy's upper bound is exclusive.
        start = int(
            rng.integers(
                0,
                len(story) - block_size
            )
        )

        x = story[
            start:start + block_size
        ]

        y = story[
            start + 1:start + block_size + 1
        ]

        x_batch.append(x)
        y_batch.append(y)

    # Convert each list into a fixed-size batch.
    x_batch = np.stack(x_batch)
    y_batch = np.stack(y_batch)

    x_tensor = torch.from_numpy(
        x_batch
    ).long().to(DEVICE)

    y_tensor = torch.from_numpy(
        y_batch
    ).long().to(DEVICE)

    return x_tensor, y_tensor


# Independent random generators prevent validation sampling
# from changing the training sample sequence.
train_rng = np.random.default_rng(42)
validation_rng = np.random.default_rng(12345)


# Test batch generation before training.
test_x, test_y = get_batch(
    train_stories,
    BATCH_SIZE,
    BLOCK_SIZE,
    train_rng
)

print("\nBATCH VALIDATION")
print("Input shape:", test_x.shape)
print("Target shape:", test_y.shape)

assert test_x.shape == (
    BATCH_SIZE,
    BLOCK_SIZE
)

assert test_y.shape == (
    BATCH_SIZE,
    BLOCK_SIZE
)

assert torch.equal(
    test_x[:, 1:],
    test_y[:, :-1]
)

print("Next-token alignment: PASS")


# ==========================================================================================
# PHASE 5 — CREATE A FIXED VALIDATION SAMPLE
# ==========================================================================================

# Validation examples are sampled once and reused throughout training.
#
# This makes comparisons between validation checkpoints meaningful.
#
# Validation stories come from the separate validation split,
# not from the training shards.

validation_batches = []

for _ in range(EVALUATION_BATCHES):

    x, y = get_batch(
        validation_stories,
        BATCH_SIZE,
        BLOCK_SIZE,
        validation_rng
    )

    validation_batches.append((x, y))


print("\nValidation batches prepared:", len(validation_batches))


# ==========================================================================================
# PHASE 6 — CAUSAL MULTI-HEAD SELF-ATTENTION
# ==========================================================================================

class CausalSelfAttention(nn.Module):

    def __init__(
        self,
        embedding_dim,
        num_heads,
        block_size,
        dropout
    ):

        super().__init__()

        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        # Produce Q, K and V using one projection.
        self.qkv_projection = nn.Linear(
            embedding_dim,
            3 * embedding_dim
        )

        # Combine the attention heads.
        self.output_projection = nn.Linear(
            embedding_dim,
            embedding_dim
        )

        self.attention_dropout = nn.Dropout(dropout)
        self.residual_dropout = nn.Dropout(dropout)

        # True entries represent future positions.
        causal_mask = torch.triu(
            torch.ones(
                block_size,
                block_size,
                dtype=torch.bool
            ),
            diagonal=1
        )

        self.register_buffer(
            "causal_mask",
            causal_mask
        )


    def forward(self, x):

        B, T, C = x.shape

        qkv = self.qkv_projection(x)

        # (B,T,3*C) -> (B,T,3,H,D)
        qkv = qkv.reshape(
            B,
            T,
            3,
            self.num_heads,
            self.head_dim
        )

        # (B,T,3,H,D) -> (3,B,H,T,D)
        qkv = qkv.permute(2, 0, 3, 1, 4)

        Q, K, V = qkv.unbind(0)

        # Scaled dot-product attention.
        scores = torch.matmul(
            Q,
            K.transpose(-2, -1)
        ) / math.sqrt(self.head_dim)

        # Block future tokens.
        scores = scores.masked_fill(
            self.causal_mask[:T, :T],
            float("-inf")
        )

        weights = torch.softmax(
            scores,
            dim=-1
        )

        weights = self.attention_dropout(weights)

        output = torch.matmul(
            weights,
            V
        )

        # Concatenate attention heads.
        output = output.transpose(
            1,
            2
        ).contiguous()

        output = output.reshape(
            B,
            T,
            C
        )

        output = self.output_projection(output)

        return self.residual_dropout(output)


# ==========================================================================================
# PHASE 7 — FEED-FORWARD NETWORK
# ==========================================================================================

class FeedForwardNetwork(nn.Module):

    def __init__(
        self,
        embedding_dim,
        hidden_dim,
        dropout
    ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                embedding_dim,
                hidden_dim
            ),

            nn.GELU(),

            nn.Linear(
                hidden_dim,
                embedding_dim
            ),

            nn.Dropout(dropout)
        )


    def forward(self, x):

        return self.network(x)


# ==========================================================================================
# PHASE 8 — TRANSFORMER BLOCK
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

        # Pre-LayerNorm architecture.
        self.ln1 = nn.LayerNorm(embedding_dim)

        self.attention = CausalSelfAttention(
            embedding_dim,
            num_heads,
            block_size,
            dropout
        )

        self.ln2 = nn.LayerNorm(embedding_dim)

        self.feed_forward = FeedForwardNetwork(
            embedding_dim,
            feed_forward_dim,
            dropout
        )


    def forward(self, x):

        # Attention sublayer + residual connection.
        x = x + self.attention(
            self.ln1(x)
        )

        # Feed-forward sublayer + residual connection.
        x = x + self.feed_forward(
            self.ln2(x)
        )

        return x


# ==========================================================================================
# PHASE 9 — COMPLETE TINY GPT
# ==========================================================================================

class TinyGPT(nn.Module):

    def __init__(self):

        super().__init__()

        self.token_embedding = nn.Embedding(
            VOCAB_SIZE,
            EMBEDDING_DIM
        )

        self.position_embedding = nn.Embedding(
            BLOCK_SIZE,
            EMBEDDING_DIM
        )

        self.embedding_dropout = nn.Dropout(DROPOUT)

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

        self.final_layer_norm = nn.LayerNorm(
            EMBEDDING_DIM
        )

        self.language_model_head = nn.Linear(
            EMBEDDING_DIM,
            VOCAB_SIZE,
            bias=False
        )

        # Initialize the modules before tying weights.
        # This avoids initializing the shared embedding matrix
        # twice through two different module references.
        self.apply(self._initialize_weights)

        # Input/output weight tying.
        self.language_model_head.weight = (
            self.token_embedding.weight
        )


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
                "Input exceeds configured context length."
            )

        positions = torch.arange(
            T,
            device=token_ids.device
        )

        token_vectors = self.token_embedding(token_ids)

        position_vectors = self.position_embedding(positions)

        x = token_vectors + position_vectors

        x = self.embedding_dropout(x)

        for block in self.blocks:

            x = block(x)

        x = self.final_layer_norm(x)

        logits = self.language_model_head(x)

        loss = None

        if targets is not None:

            loss = F.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE),
                targets.reshape(-1)
            )

        return logits, loss


# ==========================================================================================
# PHASE 10 — INITIALIZE MODEL AND OPTIMIZER
# ==========================================================================================

model = TinyGPT().to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

total_parameters = sum(
    p.numel()
    for p in model.parameters()
)

print("\nMODEL")
print("Total parameters:", f"{total_parameters:,}")

assert (
    model.token_embedding.weight.data_ptr()
    ==
    model.language_model_head.weight.data_ptr()
)

print("Input/output weight tying: PASS")


# ==========================================================================================
# PHASE 11 — EVALUATION FUNCTION
# ==========================================================================================

def estimate_loss(model, batches):
    """
    Evaluate average cross-entropy over fixed batches.

    Evaluation uses no gradients and disables dropout.
    """

    model.eval()

    losses = []

    with torch.no_grad():

        for x, y in batches:

            _, loss = model(x, y)

            losses.append(loss.item())

    model.train()

    return float(np.mean(losses))


# ==========================================================================================
# PHASE 12 — INITIAL TRAINING AND VALIDATION BASELINE
# ==========================================================================================

initial_train_batches = [
    get_batch(
        train_stories,
        BATCH_SIZE,
        BLOCK_SIZE,
        train_rng
    )
    for _ in range(EVALUATION_BATCHES)
]

initial_train_loss = estimate_loss(
    model,
    initial_train_batches
)

initial_validation_loss = estimate_loss(
    model,
    validation_batches
)

print("\nINITIAL BASELINE")
print("Training loss:", f"{initial_train_loss:.6f}")
print("Validation loss:", f"{initial_validation_loss:.6f}")


# ==========================================================================================
# PHASE 13 — TRAINING LOOP
# ==========================================================================================

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

best_validation_loss = float("inf")
loss_history = []

training_start = time.perf_counter()

print("\nTRAINING")
print("=" * 90)

for step in range(1, TRAINING_STEPS + 1):

    model.train()

    # Get a new random mini-batch every training step.
    x, y = get_batch(
        train_stories,
        BATCH_SIZE,
        BLOCK_SIZE,
        train_rng
    )

    # Clear gradients.
    optimizer.zero_grad(set_to_none=True)

    # Forward pass.
    logits, loss = model(x, y)

    # Backpropagation.
    loss.backward()

    # Prevent excessively large gradient updates.
    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    # Update parameters.
    optimizer.step()

    loss_history.append(loss.item())

    # Evaluate periodically.
    if (
        step == 1
        or step % EVALUATION_INTERVAL == 0
        or step == TRAINING_STEPS
    ):

        train_eval_batches = [
            get_batch(
                train_stories,
                BATCH_SIZE,
                BLOCK_SIZE,
                train_rng
            )
            for _ in range(EVALUATION_BATCHES)
        ]

        train_loss = estimate_loss(
            model,
            train_eval_batches
        )

        validation_loss = estimate_loss(
            model,
            validation_batches
        )

        print(
            f"Step {step:4d}/{TRAINING_STEPS}"
            f" | Train loss: {train_loss:.6f}"
            f" | Validation loss: {validation_loss:.6f}"
        )

        # Save the best model according to validation loss.
        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss

            torch.save(
                model.state_dict(),
                CHECKPOINT_PATH
            )

            print(
                "  Best checkpoint saved:",
                CHECKPOINT_PATH.name
            )


training_elapsed = (
    time.perf_counter() - training_start
)


# ==========================================================================================
# PHASE 14 — RESTORE THE BEST CHECKPOINT
# ==========================================================================================

if not CHECKPOINT_PATH.exists():

    raise FileNotFoundError(
        "No model checkpoint was saved."
    )

best_state = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE
)

model.load_state_dict(best_state)

model.eval()

print("\nBest checkpoint restored successfully.")


# ==========================================================================================
# PHASE 15 — FINAL TRAINING AND VALIDATION EVALUATION
# ==========================================================================================

final_train_batches = [
    get_batch(
        train_stories,
        BATCH_SIZE,
        BLOCK_SIZE,
        train_rng
    )
    for _ in range(EVALUATION_BATCHES)
]

final_train_loss = estimate_loss(
    model,
    final_train_batches
)

final_validation_loss = estimate_loss(
    model,
    validation_batches
)

print("\nFINAL EVALUATION")
print("=" * 90)

print("Initial training loss:", f"{initial_train_loss:.6f}")
print("Final training loss:", f"{final_train_loss:.6f}")

print(
    "Initial validation loss:",
    f"{initial_validation_loss:.6f}"
)

print(
    "Final validation loss:",
    f"{final_validation_loss:.6f}"
)

print(
    "Best validation loss:",
    f"{best_validation_loss:.6f}"
)


# ==========================================================================================
# PHASE 16 — THROUGHPUT MEASUREMENT
# ==========================================================================================

# Each optimization step processes:
# BATCH_SIZE * BLOCK_SIZE input tokens.

training_tokens = (
    TRAINING_STEPS
    * BATCH_SIZE
    * BLOCK_SIZE
)

tokens_per_second = (
    training_tokens / training_elapsed
)

print("\nTHROUGHPUT")
print("Training duration:", f"{training_elapsed:.2f} seconds")
print("Training tokens processed:", f"{training_tokens:,}")
print("Approximate training tokens/second:", f"{tokens_per_second:.2f}")


# ==========================================================================================
# PHASE 17 — CAUSAL MASK VALIDATION
# ==========================================================================================

# Modify a future input token.
# Predictions at earlier positions must remain unchanged.

test_x, _ = get_batch(
    validation_stories,
    1,
    BLOCK_SIZE,
    validation_rng
)

test_position = 10

with torch.no_grad():

    original_logits, _ = model(test_x)

    modified_x = test_x.clone()

    modified_x[0, test_position] = (
        modified_x[0, test_position] + 1
    ) % VOCAB_SIZE

    modified_logits, _ = model(modified_x)

    causal_validation = torch.allclose(
        original_logits[:, :test_position, :],
        modified_logits[:, :test_position, :],
        atol=1e-6
    )

print("\nCAUSAL VALIDATION")
print(
    "Changing a future token leaves earlier predictions unchanged:",
    causal_validation
)

assert causal_validation


# ==========================================================================================
# PHASE 18 — GENERATION FROM A HELD-OUT VALIDATION PROMPT
# ==========================================================================================

@torch.no_grad()
def generate(model, prompt_ids, max_new_tokens):

    model.eval()

    generated = prompt_ids.clone()

    for _ in range(max_new_tokens):

        # Restrict context to the model's maximum length.
        context = generated[:, -BLOCK_SIZE:]

        logits, _ = model(context)

        # Select the final position's predictions.
        next_token_logits = logits[:, -1, :]

        # Greedy decoding.
        next_token = torch.argmax(
            next_token_logits,
            dim=-1,
            keepdim=True
        )

        generated = torch.cat(
            [generated, next_token],
            dim=1
        )

        # Stop if the model generates EOS.
        if next_token.item() == EOS_ID:
            break

    return generated


# Select a held-out validation story.
generation_story = validation_stories[0]

# Use its first 20 tokens as the prompt.
prompt_ids = generation_story[:20].tolist()

prompt_tensor = torch.tensor(
    prompt_ids,
    dtype=torch.long
).unsqueeze(0).to(DEVICE)

generated_ids = generate(
    model,
    prompt_tensor,
    MAX_GENERATION_TOKENS
)

prompt_text = tokenizer.decode(prompt_ids)

generated_text = tokenizer.decode(
    generated_ids[0].tolist()
)

print("\nHELD-OUT GENERATION")
print("=" * 90)

print("PROMPT:")
print(prompt_text)

print("\nGENERATED TEXT:")
print(generated_text)


# ==========================================================================================
# PHASE 19 — FINAL SUMMARY
# ==========================================================================================

print("\nEXPERIMENT 8 SUMMARY")
print("=" * 90)

print("Training stories:", len(train_stories))
print("Validation stories:", len(validation_stories))

print("Training loss:", f"{final_train_loss:.6f}")
print("Validation loss:", f"{final_validation_loss:.6f}")

print("Best checkpoint:", CHECKPOINT_PATH)
print("Training duration:", f"{training_elapsed:.2f} seconds")
print("Tokens per second:", f"{tokens_per_second:.2f}")

print("Causal validation:", "PASS" if causal_validation else "FAIL")

print("\nExperiment 8 completed.")

print(
    "Remember: validation performance on a small subset "
    "does not yet establish full-dataset generalization."
)
