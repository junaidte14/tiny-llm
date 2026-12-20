from bpe import BPETokenizer

# --------------------------------------------------
# 1. TRAIN A TOKENIZER
# --------------------------------------------------

text = """
The little bird was sitting on a tree.
The bird was happy.
The little bird could fly.
"""

tokenizer = BPETokenizer(
    special_tokens=["<|endoftext|>"]
)

tokenizer.train(
    text,
    num_merges=30,
    min_count=2
)


# --------------------------------------------------
# 2. ENCODE BEFORE SAVING
# --------------------------------------------------

test_text = "The little bird was happy."

original_ids = tokenizer.encode(test_text)

print("ORIGINAL TOKENIZER")
print("=" * 45)
print("Vocabulary size:", len(tokenizer.vocab))
print("Number of merges:", len(tokenizer.merges))
print("Token IDs:", original_ids)
print("Decoded:", tokenizer.decode(original_ids))


# --------------------------------------------------
# 3. SAVE TOKENIZER
# --------------------------------------------------

tokenizer.save("tokenizer.json")

print()
print("Tokenizer saved.")


# --------------------------------------------------
# 4. LOAD INTO A NEW TOKENIZER
# --------------------------------------------------

loaded_tokenizer = BPETokenizer()

loaded_tokenizer.load("tokenizer.json")


# --------------------------------------------------
# 5. COMPARE RESULTS
# --------------------------------------------------

loaded_ids = loaded_tokenizer.encode(test_text)

print()
print("LOADED TOKENIZER")
print("=" * 45)
print("Vocabulary size:", len(loaded_tokenizer.vocab))
print("Number of merges:", len(loaded_tokenizer.merges))
print("Token IDs:", loaded_ids)
print("Decoded:", loaded_tokenizer.decode(loaded_ids))


# --------------------------------------------------
# 6. VALIDATE CONSISTENCY
# --------------------------------------------------

assert original_ids == loaded_ids

assert (
    tokenizer.decode(original_ids)
    == loaded_tokenizer.decode(loaded_ids)
)

assert tokenizer.vocab == loaded_tokenizer.vocab

assert tokenizer.merges == loaded_tokenizer.merges

print()
print("SUCCESS: Tokenizer save/load validation passed.")
