from pathlib import Path
import re

import numpy as np

from junaid_bpe import BPETokenizer


# --------------------------------------------------
# 1. Locate the project and dataset
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "model" / "data" / "raw" / "tinystories-bpe"

TRAIN_DIR = DATA_DIR / "train"

TOKENIZER_PATH = (
    DATA_DIR / "tokenizer" / "tinystories_tokenizer.json"
)


# --------------------------------------------------
# 2. Load your published BPE tokenizer
# --------------------------------------------------

tokenizer = BPETokenizer(
    special_tokens=["<|endoftext|>"]
)

tokenizer.load(str(TOKENIZER_PATH))


# --------------------------------------------------
# 3. Load one real training shard
# --------------------------------------------------

shard_files = sorted(TRAIN_DIR.glob("*.bin"))

if not shard_files:
    raise FileNotFoundError("No training shards found.")

shard_path = shard_files[0]

token_array = np.fromfile(
    shard_path,
    dtype=np.dtype("<u2")
).astype(np.int64)

print("Loaded shard:", shard_path.name)
print("Total tokens:", len(token_array))


# --------------------------------------------------
# 4. Extract the first complete story
# --------------------------------------------------

eos_positions = np.flatnonzero(token_array == 0)

if len(eos_positions) == 0:
    raise ValueError("No EOS token found in the shard.")

first_eos_position = int(eos_positions[0])

story_ids = token_array[:first_eos_position].tolist()

story_text = tokenizer.decode(story_ids)

print("\nFIRST STORY")
print("-" * 60)
print(story_text)


# --------------------------------------------------
# 5. Extract the first sentence
# --------------------------------------------------

sentences = re.split(
    r"(?<=[.!?])\s+",
    story_text.strip()
)

sentence = next(
    (s.strip() for s in sentences if s.strip()),
    None
)

if sentence is None:
    raise ValueError("Could not extract a sentence.")

print("\nSELECTED SENTENCE")
print("-" * 60)
print(sentence)


# --------------------------------------------------
# 6. Convert the sentence into BPE token IDs
# --------------------------------------------------

sentence_ids = tokenizer.encode(sentence)

print("\nTOKENIZATION")
print("-" * 60)

print("Original sentence:")
print(sentence)

print("\nToken IDs:")
print(sentence_ids)

print("\nNumber of tokens:", len(sentence_ids))


# --------------------------------------------------
# 7. Inspect each individual token
# --------------------------------------------------

print("\nINDIVIDUAL TOKEN REPRESENTATIONS")
print("-" * 60)

for position, token_id in enumerate(sentence_ids):

    token_piece = tokenizer.decode([token_id])

    print(
        f"Position: {position:2d} | "
        f"Token ID: {token_id:5d} | "
        f"Decoded piece: {repr(token_piece)}"
    )


# --------------------------------------------------
# 8. Verify that decoding reconstructs the sentence
# --------------------------------------------------

reconstructed = tokenizer.decode(sentence_ids)

print("\nROUND-TRIP VALIDATION")
print("-" * 60)

print("Original:     ", repr(sentence))
print("Reconstructed:", repr(reconstructed))

print("PASS:", reconstructed == sentence)

# ==================================================
# EXPERIMENT 2: LEARNING REAL TOKEN EMBEDDINGS
# ==================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------
# 1. Prepare the real token sequence
# --------------------------------------------------

torch.manual_seed(42)

tokens = torch.tensor(sentence_ids, dtype=torch.long)

# Inputs: every token except the last
x = tokens[:-1]

# Targets: every token except the first
y = tokens[1:]

print("\nNEXT-TOKEN TRAINING DATA")
print("-" * 60)

print("Input shape:", x.shape)
print("Target shape:", y.shape)

for i in range(len(x)):
    print(
        f"{tokenizer.decode([int(x[i])]):12s}"
        f" -> "
        f"{tokenizer.decode([int(y[i])])}"
    )


# --------------------------------------------------
# 2. Create a small embedding table
# --------------------------------------------------

vocab_size = 8192
embedding_dim = 8

embedding = nn.Embedding(
    num_embeddings=vocab_size,
    embedding_dim=embedding_dim
)

# A simple prediction layer:
# 8-dimensional embedding -> 8192 vocabulary scores

prediction_head = nn.Linear(
    embedding_dim,
    vocab_size
)

print("\nMODEL PARAMETERS")
print("-" * 60)

print("Embedding matrix:", embedding.weight.shape)
print("Prediction weights:", prediction_head.weight.shape)


# --------------------------------------------------
# 3. Inspect the embedding for token "a"
# --------------------------------------------------

token_a_id = 259

embedding_a_before = (
    embedding.weight[token_a_id]
    .detach()
    .clone()
)

print("\nEMBEDDING BEFORE TRAINING")
print("-" * 60)

print("Token:", repr(tokenizer.decode([token_a_id])))
print("Token ID:", token_a_id)
print("Embedding:", embedding_a_before)


# --------------------------------------------------
# 4. Define the next-token prediction process
# --------------------------------------------------

def predict_next(input_ids):

    # Convert token IDs into vectors
    vectors = embedding(input_ids)

    # Convert vectors into vocabulary scores
    logits = prediction_head(vectors)

    return logits


# --------------------------------------------------
# 5. Calculate the initial loss
# --------------------------------------------------

with torch.no_grad():

    initial_logits = predict_next(x)

    initial_loss = F.cross_entropy(
        initial_logits,
        y
    )

print("\nINITIAL LOSS")
print("-" * 60)

print("Loss:", initial_loss.item())


# --------------------------------------------------
# 6. Configure the optimizer
# --------------------------------------------------

optimizer = torch.optim.Adam(
    list(embedding.parameters())
    + list(prediction_head.parameters()),
    lr=0.03
)


# --------------------------------------------------
# 7. Train on our real sentence
# --------------------------------------------------

print("\nTRAINING")
print("-" * 60)

for step in range(1, 201):

    # Clear gradients from the previous step
    optimizer.zero_grad()

    # Predict next tokens
    logits = predict_next(x)

    # Compare predictions with actual next tokens
    loss = F.cross_entropy(logits, y)

    # Calculate gradients
    loss.backward()

    # Update model parameters
    optimizer.step()

    if step in [1, 10, 50, 100, 200]:
        print(
            f"Step {step:3d} | "
            f"Loss: {loss.item():.4f}"
        )


# --------------------------------------------------
# 8. Inspect the embedding after training
# --------------------------------------------------

embedding_a_after = (
    embedding.weight[token_a_id]
    .detach()
    .clone()
)

print("\nEMBEDDING AFTER TRAINING")
print("-" * 60)

print("Token:", repr(tokenizer.decode([token_a_id])))
print("Token ID:", token_a_id)
print("Embedding:", embedding_a_after)


# --------------------------------------------------
# 9. Compare the before and after values
# --------------------------------------------------

difference = embedding_a_after - embedding_a_before

print("\nEMBEDDING CHANGE")
print("-" * 60)

print("Before:", embedding_a_before)
print("After: ", embedding_a_after)
print("Change:", difference)

print(
    "Total change:",
    torch.norm(difference).item()
)


# --------------------------------------------------
# 10. Check that both occurrences of "a"
#     use the same embedding
# --------------------------------------------------

a_positions = [
    i for i, token_id in enumerate(sentence_ids)
    if token_id == token_a_id
]

print("\nREPEATED TOKEN CHECK")
print("-" * 60)

print("Positions of token 'a':", a_positions)

if len(a_positions) >= 2:

    first_vector = embedding(
        torch.tensor(sentence_ids[a_positions[0]])
    )

    second_vector = embedding(
        torch.tensor(sentence_ids[a_positions[1]])
    )

    print("First occurrence:", first_vector)
    print("Second occurrence:", second_vector)

    print(
        "Same embedding:",
        torch.equal(first_vector, second_vector)
    )


# --------------------------------------------------
# 11. Final loss
# --------------------------------------------------

with torch.no_grad():

    final_logits = predict_next(x)

    final_loss = F.cross_entropy(
        final_logits,
        y
    )

print("\nFINAL RESULT")
print("-" * 60)

print("Initial loss:", initial_loss.item())
print("Final loss:  ", final_loss.item())

print(
    "Loss decreased:",
    final_loss.item() < initial_loss.item()
)

# ==================================================
# EXPERIMENT 3: SAME TOKEN, DIFFERENT CONTEXTS
# ==================================================

print("\nCONTEXT LIMITATION EXPERIMENT")
print("-" * 60)

# The two occurrences of "a"
position_1 = 3
position_2 = 9

with torch.no_grad():

    logits = predict_next(x)

    # Predictions at both occurrences
    logits_1 = logits[position_1]
    logits_2 = logits[position_2]

    probabilities_1 = F.softmax(logits_1, dim=-1)
    probabilities_2 = F.softmax(logits_2, dim=-1)

    # Actual next tokens
    target_1 = y[position_1].item()
    target_2 = y[position_2].item()

print("First context:")
print(
    tokenizer.decode([sentence_ids[position_1]]),
    "->",
    tokenizer.decode([target_1])
)

print("\nSecond context:")
print(
    tokenizer.decode([sentence_ids[position_2]]),
    "->",
    tokenizer.decode([target_2])
)

print("\nPREDICTION COMPARISON")
print("-" * 60)

print("Are logits identical?",
      torch.equal(logits_1, logits_2))

print("Are probabilities identical?",
      torch.equal(probabilities_1, probabilities_2))

print("\nProbability of actual first target:",
      probabilities_1[target_1].item())

print("Probability of actual second target:",
      probabilities_2[target_2].item())

print("\nTOP 5 PREDICTIONS FOR FIRST OCCURRENCE")
top_1 = torch.topk(probabilities_1, k=5)

for token_id, probability in zip(
    top_1.indices.tolist(),
    top_1.values.tolist()
):
    print(
        repr(tokenizer.decode([token_id])),
        f"Probability: {probability:.4f}"
    )

print("\nTOP 5 PREDICTIONS FOR SECOND OCCURRENCE")
top_2 = torch.topk(probabilities_2, k=5)

for token_id, probability in zip(
    top_2.indices.tolist(),
    top_2.values.tolist()
):
    print(
        repr(tokenizer.decode([token_id])),
        f"Probability: {probability:.4f}"
    )