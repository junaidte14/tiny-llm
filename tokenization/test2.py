
from bpe import BPETokenizer

# Create tokenizer
tokenizer = BPETokenizer(
    special_tokens=["<|endoftext|>"]
)

# Train on a small corpus containing different character types
training_text = """
hello world
café naïve résumé
"""

tokenizer.train(
    training_text,
    num_merges=20
)

# Prepare test cases
test_cases = [
    "Hello world!",
    "café",
    "naïve résumé",
    "Hello café!",
    "123456789",
    "hello\nworld",
    "hello    world",
    "مرحبا",
    "こんにちは",
    "😊🚀",
    "Hello مرحبا 😊",
]

print("UTF-8 ROUND-TRIP TESTS")
print("=" * 60)

passed = 0
failed = 0

for text in test_cases:

    token_ids = tokenizer.encode(text)

    decoded_text = tokenizer.decode(token_ids)

    success = decoded_text == text

    if success:
        passed += 1
    else:
        failed += 1

    print("\nOriginal:", repr(text))
    print("Token IDs:", token_ids)
    print("Decoded:", repr(decoded_text))
    print("Passed:", success)

print("\n" + "=" * 60)
print("TOTAL:", len(test_cases))
print("PASSED:", passed)
print("FAILED:", failed)

assert failed == 0
