
# ==========================================================================================
# TINYSTORIES — COMPLETE DATASET PREPARATION PIPELINE
#
# Prerequisite:
#   tokenization/bpe.py
#
# This script performs:
#   1. Dataset configuration and reproducibility setup
#   2. Deterministic train/test assignment
#   3. Deterministic tokenizer-training sample selection
#   4. BPE tokenizer training (8,192 vocabulary)
#   5. Tokenizer saving and validation
#   6. Complete train/test tokenization
#   7. Complete validation tokenization
#   8. uint16 binary shard generation
#   9. Metadata generation and final reporting
#
# Output:
#   tokenization/tinystories_tokenizer.json
#   data/tokenized/train/
#   data/tokenized/validation/
#   data/tokenized/test/
#   data/tokenizer_training_sample.txt
#
# ==========================================================================================


# ==========================================================================================
# PHASE 1 — IMPORTS AND CONFIGURATION
# ==========================================================================================

import sys
import json
import hashlib
import time

from pathlib import Path

import numpy as np

from datasets import load_dataset, load_from_disk
from tqdm import tqdm


# Find the project root so this script works when executed from the project directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT))

from tokenization.bpe import BPETokenizer


# Dataset configuration.
DATASET_NAME = "roneneldan/TinyStories"

# Tokenizer configuration.
TARGET_VOCAB_SIZE = 8192
SPECIAL_TOKENS = ["<|endoftext|>"]

SPECIAL_TOKEN_COUNT = len(SPECIAL_TOKENS)
BASE_BYTE_COUNT = 256

NUM_MERGES = (
    TARGET_VOCAB_SIZE
    - SPECIAL_TOKEN_COUNT
    - BASE_BYTE_COUNT
)

EOS_TOKEN = "<|endoftext|>"
EOS_ID = 0

MIN_PAIR_COUNT = 2

# Approximately 1% of the original training stories go to test.
TEST_SPLIT_THRESHOLD = 2**64 // 100

# Approximately 0.5% of the remaining training stories are used
# to train the tokenizer.
TOKENIZER_SAMPLE_THRESHOLD = 2**64 // 200

# Binary shard target size.
SHARD_SIZE = 1_000_000

# Output paths.
TOKENIZATION_DIR = PROJECT_ROOT / "tokenization"

TOKENIZER_PATH = (
    TOKENIZATION_DIR / "tinystories_tokenizer.json"
)

DATA_DIR = PROJECT_ROOT / "data"

OUTPUT_ROOT = DATA_DIR / "tokenized"

TOKENIZER_SAMPLE_PATH = (
    DATA_DIR / "tokenizer_training_sample.txt"
)

# =============================================================================
# PHASE 0 — DATASET CONFIGURATION
# =============================================================================

DATASET_NAME = "roneneldan/TinyStories"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"

RAW_DATASET_DIR = DATA_DIR / "raw" / "tinystories"

TOKENIZED_DIR = DATA_DIR / "tokenized"

RAW_DATASET_DIR.parent.mkdir(parents=True, exist_ok=True)
TOKENIZED_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# PHASE 1 — DOWNLOAD AND SAVE THE ORIGINAL DATASET
# =============================================================================

def download_and_save_dataset():

    print("\n" + "=" * 80)
    print("PHASE 1 — DOWNLOADING TINYSTORIES")
    print("=" * 80)

    # Reuse the local dataset if it already exists.
    if RAW_DATASET_DIR.exists():

        print(f"Local dataset already exists:")
        print(RAW_DATASET_DIR)

        print("Skipping download.")

        return

    print(f"Downloading: {DATASET_NAME}")

    dataset = load_dataset(
        DATASET_NAME
    )

    print("\nDownloaded dataset:")
    print(dataset)

    print("\nSaving dataset locally...")

    dataset.save_to_disk(
        str(RAW_DATASET_DIR)
    )

    print("\nDataset successfully saved.")
    print(f"Location: {RAW_DATASET_DIR}")

# =============================================================================
# PHASE 2 — LOAD DATASET FROM LOCAL STORAGE
# =============================================================================

def load_local_dataset():

    print("\n" + "=" * 80)
    print("PHASE 2 — LOADING LOCAL DATASET")
    print("=" * 80)

    if not RAW_DATASET_DIR.exists():

        raise FileNotFoundError(
            "Local TinyStories dataset not found. "
            "Run the download phase first."
        )

    dataset = load_from_disk(
        str(RAW_DATASET_DIR)
    )

    train_dataset = dataset["train"]
    validation_dataset = dataset["validation"]

    print(f"Training stories: {len(train_dataset):,}")
    print(f"Validation stories: {len(validation_dataset):,}")

    return train_dataset, validation_dataset

# ==========================================================================================
# PHASE 2 — REPRODUCIBLE HASH FUNCTIONS
# ==========================================================================================

# Use SHA-256 rather than random assignment.
# This ensures the same story always receives the same assignment,
# even when the dataset is streamed again.

def get_hash_value(prefix, story):

    story_bytes = story.encode("utf-8")

    hash_input = prefix + story_bytes

    digest = hashlib.sha256(hash_input).digest()

    return int.from_bytes(
        digest[:8],
        byteorder="big"
    )


# Determine whether a story belongs to the test partition.
def is_test_story(story):

    hash_value = get_hash_value(
        b"tiny-stories-test-v1",
        story
    )

    return hash_value < TEST_SPLIT_THRESHOLD


# Determine whether a training story belongs to the tokenizer sample.
def is_tokenizer_sample(story):

    hash_value = get_hash_value(
        b"tiny-stories-tokenizer-v1",
        story
    )

    return hash_value < TOKENIZER_SAMPLE_THRESHOLD


# ==========================================================================================
# PHASE 3 — SELECT TOKENIZER TRAINING SAMPLE
# ==========================================================================================

def create_tokenizer_sample(dataset):

    print("\n" + "=" * 80)
    print("PHASE 3 — TOKENIZER TRAINING SAMPLE SELECTION")
    print("=" * 80)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer_sample_count = 0
    training_story_count = 0
    test_story_count = 0

    with open(
        TOKENIZER_SAMPLE_PATH,
        "w",
        encoding="utf-8"
    ) as output_file:

        for example in tqdm(
            dataset,
            desc="Selecting tokenizer sample"
        ):

            story = example["text"]

            if is_test_story(story):
                test_story_count += 1
                continue

            training_story_count += 1

            if is_tokenizer_sample(story):

                output_file.write(story)
                output_file.write("\n")

                tokenizer_sample_count += 1

    print("\nSAMPLE SELECTION RESULTS")
    print("-" * 60)

    print("Training stories:", training_story_count)
    print("Test stories:", test_story_count)
    print("Tokenizer sample stories:", tokenizer_sample_count)

    print("Sample saved to:", TOKENIZER_SAMPLE_PATH)

    return {
        "training_stories": training_story_count,
        "test_stories": test_story_count,
        "tokenizer_sample_stories": tokenizer_sample_count
    }


# ==========================================================================================
# PHASE 4 — TRAIN THE BPE TOKENIZER
# ==========================================================================================

def train_tokenizer():

    print("\n")
    print("=" * 80)
    print("PHASE 4 — BPE TOKENIZER TRAINING")
    print("=" * 80)

    print("Reading tokenizer training sample...")

    with open(
        TOKENIZER_SAMPLE_PATH,
        "r",
        encoding="utf-8"
    ) as input_file:

        training_corpus = input_file.read()

    corpus_bytes = len(training_corpus.encode("utf-8"))

    print("Corpus characters:", len(training_corpus))
    print("Corpus bytes:", corpus_bytes)

    print("\nTokenizer configuration:")
    print("Target vocabulary:", TARGET_VOCAB_SIZE)
    print("Special tokens:", SPECIAL_TOKENS)
    print("Base byte tokens:", BASE_BYTE_COUNT)
    print("Requested merges:", NUM_MERGES)
    print("Minimum pair frequency:", MIN_PAIR_COUNT)

    tokenizer = BPETokenizer(
        special_tokens=SPECIAL_TOKENS
    )

    print("\nStarting BPE training...")

    start_time = time.perf_counter()

    tokenizer.train(
        training_corpus,
        num_merges=NUM_MERGES,
        min_count=MIN_PAIR_COUNT
    )

    training_time = time.perf_counter() - start_time

    # Ensure the tokenizer reached the exact target vocabulary.
    if len(tokenizer.vocab) != TARGET_VOCAB_SIZE:

        raise RuntimeError(
            "Tokenizer did not reach the requested vocabulary size. "
            f"Expected {TARGET_VOCAB_SIZE}, "
            f"got {len(tokenizer.vocab)}."
        )

    # Save the tokenizer.
    tokenizer.save(str(TOKENIZER_PATH))

    print("\nTOKENIZER TRAINING RESULTS")
    print("-" * 60)

    print("Vocabulary size:", len(tokenizer.vocab))
    print("Merges learned:", len(tokenizer.merges))
    print("Training statistics:", tokenizer.train_stats())

    print("Training time:", round(training_time, 2), "seconds")

    print("Tokenizer saved to:", TOKENIZER_PATH)

    return tokenizer


# ==========================================================================================
# PHASE 5 — RELOAD AND VALIDATE SAVED TOKENIZER
# ==========================================================================================

def validate_saved_tokenizer():

    print("\n")
    print("=" * 80)
    print("PHASE 5 — TOKENIZER VALIDATION")
    print("=" * 80)

    # Reload from disk to ensure the saved artifact is usable.
    tokenizer = BPETokenizer()

    tokenizer.load(str(TOKENIZER_PATH))

    assert len(tokenizer.vocab) == TARGET_VOCAB_SIZE

    assert tokenizer.special_ids[EOS_TOKEN] == EOS_ID

    # Check ordinary text roundtrip.
    test_text = "A little rabbit lived in a beautiful forest."

    token_ids = tokenizer.encode_ordinary(test_text)

    decoded_text = tokenizer.decode(token_ids)

    assert decoded_text == test_text

    # Check special-token handling.
    assert tokenizer.encode(EOS_TOKEN) == [EOS_ID]

    print("Vocabulary size:", len(tokenizer.vocab))
    print("Merge count:", len(tokenizer.merges))
    print("EOS ID:", tokenizer.special_ids[EOS_TOKEN])

    print("Ordinary text roundtrip: PASS")
    print("Special-token test: PASS")
    print("Saved tokenizer reload: PASS")

    return tokenizer


# ==========================================================================================
# PHASE 6 — BINARY SHARD WRITER
# ==========================================================================================

class ShardWriter:

    def __init__(self, split_name):

        self.split_name = split_name

        self.output_dir = OUTPUT_ROOT / split_name

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # Remove old generated shards and metadata.
        # This prevents results from different runs being mixed.
        for old_file in self.output_dir.glob("shard_*.bin"):
            old_file.unlink()

        metadata_path = self.output_dir / "metadata.json"

        if metadata_path.exists():
            metadata_path.unlink()

        # Use explicit little-endian unsigned 16-bit integers.
        self.dtype = np.dtype("<u2")

        self.buffer = np.empty(
            SHARD_SIZE,
            dtype=self.dtype
        )

        self.position = 0

        self.total_stories = 0
        self.total_tokens = 0

        self.shard_index = 0

        self.shards = []

    # Write the populated portion of the buffer to disk.
    def flush(self):

        if self.position == 0:
            return

        shard_name = (
            f"shard_{self.shard_index:05d}.bin"
        )

        shard_path = self.output_dir / shard_name

        self.buffer[:self.position].tofile(shard_path)

        self.shards.append({
            "file": shard_name,
            "tokens": self.position,
            "bytes": self.position * 2
        })

        self.shard_index += 1

        self.position = 0

    # Add one complete story, including EOS.
    def add_story(self, token_ids):

        sequence = np.asarray(
            token_ids,
            dtype=self.dtype
        )

        sequence_length = len(sequence)

        if sequence_length == 0:
            raise ValueError("An empty token sequence was provided.")

        # If the complete story does not fit, finish this shard first.
        if self.position + sequence_length > len(self.buffer):

            self.flush()

        # Resize the buffer if one story is larger than the normal shard.
        if sequence_length > len(self.buffer):

            self.buffer = np.empty(
                sequence_length,
                dtype=self.dtype
            )

        # Copy the story into the shard buffer.
        self.buffer[
            self.position:self.position + sequence_length
        ] = sequence

        self.position += sequence_length

        self.total_stories += 1
        self.total_tokens += sequence_length

    # Finish the last shard and write metadata.
    def close(self):

        self.flush()

        metadata = {
            "dataset": DATASET_NAME,
            "split": self.split_name,
            "tokenizer_file": TOKENIZER_PATH.name,
            "vocab_size": TARGET_VOCAB_SIZE,
            "eos_token": EOS_TOKEN,
            "eos_token_id": EOS_ID,
            "dtype": "uint16",
            "byte_order": "little",
            "bytes_per_token": 2,
            "story_boundaries_preserved": True,
            "total_stories": self.total_stories,
            "total_tokens": self.total_tokens,
            "total_bytes": self.total_tokens * 2,
            "shard_count": len(self.shards),
            "shards": self.shards
        }

        metadata_path = self.output_dir / "metadata.json"

        with open(
            metadata_path,
            "w",
            encoding="utf-8"
        ) as output_file:

            json.dump(
                metadata,
                output_file,
                indent=4
            )

        return metadata


# ==========================================================================================
# PHASE 7 — TOKENIZE TRAIN AND TEST PARTITIONS
# ==========================================================================================

def tokenize_train_and_test(dataset, tokenizer):

    print("\n")
    print("=" * 80)
    print("PHASE 7 — TRAIN AND TEST TOKENIZATION")
    print("=" * 80)

    train_writer = ShardWriter("train")
    test_writer = ShardWriter("test")

    train_source_count = 0
    test_source_count = 0

    print("\nTokenizing original training split...")

    for example in tqdm(
        dataset,
        desc="Tokenizing train/test"
    ):

        story = example["text"]

        # Encode the story without interpreting special-token spellings.
        token_ids = tokenizer.encode_ordinary(story)

        # Append the dedicated EOS ID.
        token_ids.append(EOS_ID)

        # Validate token ID range before writing.
        if min(token_ids) < 0 or max(token_ids) >= TARGET_VOCAB_SIZE:

            raise ValueError(
                "Invalid token ID encountered."
            )

        # Reproduce the original deterministic split.
        if is_test_story(story):

            test_writer.add_story(token_ids)

            test_source_count += 1

        else:

            train_writer.add_story(token_ids)

            train_source_count += 1

    # Close both writers and save their metadata.
    train_metadata = train_writer.close()

    test_metadata = test_writer.close()

    print("\nTRAIN/TEST TOKENIZATION RESULTS")
    print("-" * 60)

    print("Training stories:", train_source_count)
    print("Test stories:", test_source_count)

    print("Training tokens:", train_metadata["total_tokens"])
    print("Test tokens:", test_metadata["total_tokens"])

    return train_metadata, test_metadata


# ==========================================================================================
# PHASE 8 — TOKENIZE OFFICIAL VALIDATION PARTITION
# ==========================================================================================

def tokenize_validation(dataset, tokenizer):

    print("\n")
    print("=" * 80)
    print("PHASE 8 — VALIDATION TOKENIZATION")
    print("=" * 80)

    validation_writer = ShardWriter("validation")

    print("\nTokenizing official validation split...")

    for example in tqdm(
        dataset,
        desc="Tokenizing validation"
    ):

        story = example["text"]

        token_ids = tokenizer.encode_ordinary(story)

        token_ids.append(EOS_ID)

        if min(token_ids) < 0 or max(token_ids) >= TARGET_VOCAB_SIZE:

            raise ValueError(
                "Invalid token ID encountered."
            )

        validation_writer.add_story(token_ids)

    validation_metadata = validation_writer.close()

    print("\nVALIDATION RESULTS")
    print("-" * 60)

    print("Validation stories:", validation_metadata["total_stories"])
    print("Validation tokens:", validation_metadata["total_tokens"])

    return validation_metadata


# ==========================================================================================
# PHASE 9 — FINAL SUMMARY
# ==========================================================================================

def print_final_summary(
    sample_info,
    train_metadata,
    validation_metadata,
    test_metadata,
    elapsed_time
):

    print("\n")
    print("=" * 80)
    print("TINYSTORIES DATASET PREPARATION COMPLETED")
    print("=" * 80)

    all_metadata = [
        train_metadata,
        validation_metadata,
        test_metadata
    ]

    total_stories = 0
    total_tokens = 0
    total_bytes = 0

    for metadata in all_metadata:

        print("\nSPLIT:", metadata["split"])

        print("Stories:", metadata["total_stories"])
        print("Tokens:", metadata["total_tokens"])
        print("Shards:", metadata["shard_count"])

        print(
            "Storage:",
            round(metadata["total_bytes"] / (1024 ** 2), 2),
            "MB"
        )

        total_stories += metadata["total_stories"]
        total_tokens += metadata["total_tokens"]
        total_bytes += metadata["total_bytes"]

    print("\nOVERALL DATASET")
    print("-" * 60)

    print("Total stories:", total_stories)
    print("Total tokens:", total_tokens)

    print(
        "Total storage:",
        round(total_bytes / (1024 ** 2), 2),
        "MB"
    )

    print("\nTOKENIZER")
    print("-" * 60)

    print("Vocabulary size:", TARGET_VOCAB_SIZE)
    print("BPE merges:", NUM_MERGES)
    print("EOS ID:", EOS_ID)

    print("\nREPRODUCIBILITY")
    print("-" * 60)

    print("Tokenizer sample stories:", sample_info["tokenizer_sample_stories"])
    print("Training source stories:", sample_info["training_stories"])
    print("Test source stories:", sample_info["test_stories"])

    print("\nOUTPUT PATHS")
    print("-" * 60)

    print("Tokenizer:", TOKENIZER_PATH)
    print("Tokenizer sample:", TOKENIZER_SAMPLE_PATH)
    print("Tokenized datasets:", OUTPUT_ROOT)

    print("\nTotal elapsed time:", round(elapsed_time, 2), "seconds")

    print("\nALL PHASES COMPLETED SUCCESSFULLY.")


def main():

    start_time = time.perf_counter()

    # Phase 1: Download and save original dataset.
    download_and_save_dataset()

    # Phase 2: Load local dataset.
    train_dataset, validation_dataset = load_local_dataset()

    # Phase 3: Select tokenizer sample.
    sample_info = create_tokenizer_sample(train_dataset)

    # Phase 4: Train BPE tokenizer.
    train_tokenizer()

    # Phase 5: Reload and validate tokenizer.
    tokenizer = validate_saved_tokenizer()

    # Phase 6: Tokenize training and test partitions.
    train_metadata, test_metadata = tokenize_train_and_test(
        train_dataset,
        tokenizer
    )

    # Phase 7: Tokenize official validation partition.
    validation_metadata = tokenize_validation(
        validation_dataset,
        tokenizer
    )

    # Phase 8: Final report.
    elapsed_time = time.perf_counter() - start_time

    print_final_summary(
        sample_info,
        train_metadata,
        validation_metadata,
        test_metadata,
        elapsed_time
    )

if __name__ == "__main__":
    main()
