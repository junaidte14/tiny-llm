from bpe import BPETokenizer

# ============================================================
# STEP 1: INITIAL VOCABULARY
# ============================================================

tokenizer = BPETokenizer(
    special_tokens=["<|endoftext|>"]
)

print("INITIAL VOCABULARY")
print("------------------")

print("Vocabulary size:", len(tokenizer.vocab))
print("Special tokens:", tokenizer.special_tokens)
print("Special token IDs:", tokenizer.special_ids)

print("Token ID 0:", tokenizer.vocab[0])
print("Token ID 1:", tokenizer.vocab[1])
print("Token ID 2:", tokenizer.vocab[2])
print("Token ID 256:", tokenizer.vocab[256])

assert len(tokenizer.vocab) == 257
assert tokenizer.special_ids["<|endoftext|>"] == 0


# ============================================================
# STEP 2: TRAIN ON A SMALL EXAMPLE
# ============================================================

training_text = "low lower lowest café"

tokenizer.train(
    training_text,
    num_merges=5
)

print("\nTRAINING RESULTS")
print("----------------")

print("Number of merges:", len(tokenizer.merges))
print("Vocabulary size:", len(tokenizer.vocab))
print("Training statistics:", tokenizer.train_stats())

print("\nLEARNED MERGES")
print("--------------")

print(tokenizer.merges)


# ============================================================
# STEP 3: ENCODING
# ============================================================

test_text = "lowest slow café"

token_ids = tokenizer.encode(test_text)

print("\nENCODING")
print("--------")

print("Original text:", test_text)
print("Token IDs:", token_ids)
print("Number of tokens:", len(token_ids))


# ============================================================
# STEP 4: DECODING
# ============================================================

decoded_text = tokenizer.decode(token_ids)

print("\nDECODING")
print("--------")

print("Decoded text:", decoded_text)
print("Round trip successful:", decoded_text == test_text)

assert decoded_text == test_text


# ============================================================
# STEP 5: TOKEN STATISTICS
# ============================================================

print("\nTOKEN STATISTICS")
print("----------------")

print(tokenizer.stats(test_text))
