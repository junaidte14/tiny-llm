
# =============================================================================
# TINY LANGUAGE MODEL
# DATASET DOWNLOAD, INSPECTION, AND VERIFICATION
#
# Responsibilities:
#   1. Download/synchronize the TinyStories BPE dataset.
#   2. Inspect dataset files and split structure.
#   3. Read split metadata.
#   4. Calculate actual token statistics from binary shards.
#   5. Verify token IDs against the tokenizer vocabulary.
#
# This file does NOT:
#   - Create context windows.
#   - Generate training batches.
#   - Create embeddings.
#   - Train a model.
# =============================================================================

import os
import json
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from huggingface_hub import snapshot_download


# =============================================================================
# 1. PROJECT CONFIGURATION
# =============================================================================

# data.py is located at:
# tiny-llm/model/experiments/data.py
#
# parents[0] = experiments
# parents[1] = model
# parents[2] = tiny-llm

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ID = "junaidte14/tinystories-bpe"

DATA_DIR = (
    PROJECT_ROOT
    / "model"
    / "data"
    / "raw"
    / "tinystories-bpe"
)

SPLITS = ["train", "validation", "test"]

VOCAB_SIZE = 8192
EOS_TOKEN_ID = 0

# Dataset binary format
TOKEN_DTYPE = np.dtype("<u2")
BYTES_PER_TOKEN = TOKEN_DTYPE.itemsize

# Number of tokens processed at a time during verification.
# This prevents loading an entire large shard into memory.
CHUNK_SIZE = 5_000_000


# =============================================================================
# 2. HUGGING FACE AUTHENTICATION
# =============================================================================

load_dotenv(PROJECT_ROOT / ".env")

HF_TOKEN = os.getenv("HF_TOKEN")

if not HF_TOKEN:
    raise EnvironmentError(
        "HF_TOKEN was not found. "
        "Please configure it in the project root .env file."
    )


# =============================================================================
# 3. DOWNLOAD DATASET
# =============================================================================

def download_dataset():
    """
    Download or synchronize the dataset from Hugging Face.

    snapshot_download:
        - Downloads missing files.
        - Reuses files already present locally.
        - Stores the snapshot in DATA_DIR.

    Returns:
        Path to the local dataset directory.
    """

    print("\n" + "=" * 80)
    print("DATASET DOWNLOAD")
    print("=" * 80)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    downloaded_path = snapshot_download(
        repo_id=DATASET_ID,
        repo_type="dataset",
        local_dir=str(DATA_DIR),
        token=HF_TOKEN,
    )

    local_path = Path(downloaded_path)

    print("\nDataset location:")
    print(local_path)

    print("\nDataset synchronization completed.")

    return local_path


# =============================================================================
# 4. INSPECT DATASET FILES
# =============================================================================

def inspect_dataset_files():
    """
    Inspect files stored in the local dataset directory.

    Returns:
        Dictionary containing binary shards and metadata files.
    """

    print("\n" + "=" * 80)
    print("DATASET FILE INSPECTION")
    print("=" * 80)

    all_files = [
        path for path in DATA_DIR.rglob("*")
        if path.is_file()
    ]

    binary_shards = sorted(DATA_DIR.rglob("*.bin"))
    metadata_files = sorted(DATA_DIR.rglob("metadata.json"))

    json_files = sorted(DATA_DIR.rglob("*.json"))

    total_size = sum(
        path.stat().st_size for path in all_files
    )

    print(f"\nTotal files: {len(all_files)}")
    print(f"Binary shards: {len(binary_shards)}")
    print(f"JSON files: {len(json_files)}")
    print(f"Metadata files: {len(metadata_files)}")

    print(
        f"Total local size: "
        f"{total_size / (1024 ** 3):.3f} GiB"
    )

    print("\nBinary shard counts:")

    for split in SPLITS:
        split_shards = [
            path for path in binary_shards
            if split in path.parts
        ]

        print(f"  {split}: {len(split_shards)}")

    tokenizer_path = DATA_DIR / "tokenizer" / "tinystories_tokenizer.json"

    print("\nTokenizer artifact:")

    if tokenizer_path.exists():
        print(f"  Found: {tokenizer_path}")
    else:
        print(f"  NOT FOUND: {tokenizer_path}")

    return {
        "all_files": all_files,
        "binary_shards": binary_shards,
        "metadata_files": metadata_files,
        "tokenizer_path": tokenizer_path,
    }


# =============================================================================
# 5. READ AND DISPLAY SPLIT METADATA
# =============================================================================

def inspect_metadata(metadata_files):
    """
    Read metadata.json for each dataset split.

    Only scalar metadata values are displayed. This avoids printing
    potentially large lists of individual shard records.
    """

    print("\n" + "=" * 80)
    print("DATASET METADATA")
    print("=" * 80)

    metadata_by_split = {}

    for metadata_path in metadata_files:

        split = next(
            (
                name for name in SPLITS
                if name in metadata_path.parts
            ),
            None,
        )

        if split is None:
            continue

        with open(metadata_path, "r", encoding="utf-8") as file:
            metadata = json.load(file)

        metadata_by_split[split] = metadata

        print(f"\n[{split.upper()}]")
        print(f"Metadata file: {metadata_path}")

        # Some metadata formats place information inside an "info" object.
        # Support both formats without assuming one specific structure.
        info = metadata.get("info", metadata)

        if not isinstance(info, dict):
            print("Unexpected metadata structure.")
            continue

        for key, value in info.items():

            # Skip large nested structures, such as shard listings.
            if isinstance(value, (str, int, float, bool)) or value is None:
                print(f"  {key}: {value}")

    return metadata_by_split


# =============================================================================
# 6. IDENTIFY SHARDS BY SPLIT
# =============================================================================

def identify_split_shards(binary_shards):
    """
    Group binary shard paths into train, validation, and test.
    """

    shards_by_split = {}

    for split in SPLITS:

        shards_by_split[split] = sorted([
            path for path in binary_shards
            if split in path.parts
        ])

    return shards_by_split


# =============================================================================
# 7. VERIFY AND ANALYZE BINARY TOKEN DATA
# =============================================================================

def analyze_split(split, shard_paths):
    """
    Analyze all binary shards belonging to one split.

    The binary files contain uint16 token IDs in little-endian format.

    Processing is performed in chunks so that the complete dataset
    does not need to be loaded into RAM.
    """

    print("\n" + "-" * 80)
    print(f"ANALYZING: {split.upper()}")
    print("-" * 80)

    total_tokens = 0
    total_bytes = 0
    total_eos = 0

    global_min = None
    global_max = None

    for shard_number, shard_path in enumerate(shard_paths, start=1):

        file_size = shard_path.stat().st_size

        if file_size % BYTES_PER_TOKEN != 0:
            raise ValueError(
                f"Invalid binary file size: {shard_path}. "
                "File size is not divisible by bytes per token."
            )

        shard_tokens = file_size // BYTES_PER_TOKEN

        # Memory-map the file.
        # This allows us to access its contents without loading
        # the entire file into ordinary Python memory.
        tokens = np.memmap(
            shard_path,
            dtype=TOKEN_DTYPE,
            mode="r",
            shape=(shard_tokens,),
        )

        shard_eos = 0

        for start in range(0, shard_tokens, CHUNK_SIZE):

            end = min(start + CHUNK_SIZE, shard_tokens)

            chunk = tokens[start:end]

            chunk_min = int(np.min(chunk))
            chunk_max = int(np.max(chunk))

            if global_min is None or chunk_min < global_min:
                global_min = chunk_min

            if global_max is None or chunk_max > global_max:
                global_max = chunk_max

            chunk_eos = int(
                np.count_nonzero(chunk == EOS_TOKEN_ID)
            )

            shard_eos += chunk_eos

        total_tokens += shard_tokens
        total_bytes += file_size
        total_eos += shard_eos

        print(
            f"Shard {shard_number:03d}/{len(shard_paths):03d}: "
            f"{shard_tokens:,} tokens | "
            f"{shard_eos:,} EOS"
        )

        del tokens

    # -------------------------------------------------------------------------
    # Split summary
    # -------------------------------------------------------------------------

    print(f"\n{split.upper()} SUMMARY")

    print(f"Number of shards: {len(shard_paths)}")
    print(f"Total tokens: {total_tokens:,}")
    print(f"Total EOS tokens: {total_eos:,}")

    print(
        f"Total size: "
        f"{total_bytes / (1024 ** 2):.2f} MiB"
    )

    print(f"Minimum token ID: {global_min}")
    print(f"Maximum token ID: {global_max}")

    return {
        "split": split,
        "shard_count": len(shard_paths),
        "total_tokens": total_tokens,
        "total_eos": total_eos,
        "total_bytes": total_bytes,
        "min_token_id": global_min,
        "max_token_id": global_max,
    }


# =============================================================================
# 8. VERIFY TOKEN IDs
# =============================================================================

def verify_token_ids(split_results):
    """
    Verify that all observed token IDs are within the tokenizer vocabulary.
    """

    print("\n" + "=" * 80)
    print("TOKEN ID VALIDATION")
    print("=" * 80)

    overall_min = min(
        result["min_token_id"]
        for result in split_results.values()
    )

    overall_max = max(
        result["max_token_id"]
        for result in split_results.values()
    )

    valid = (
        overall_min >= 0
        and overall_max < VOCAB_SIZE
    )

    print(f"\nVocabulary size: {VOCAB_SIZE}")
    print(f"Observed minimum token ID: {overall_min}")
    print(f"Observed maximum token ID: {overall_max}")

    print(
        f"Valid vocabulary range: "
        f"0 to {VOCAB_SIZE - 1}"
    )

    if valid:
        print("\nPASS: All token IDs are within the vocabulary.")
    else:
        raise ValueError(
            "FAIL: Found token IDs outside the configured vocabulary."
        )

    total_tokens = sum(
        result["total_tokens"]
        for result in split_results.values()
    )

    total_eos = sum(
        result["total_eos"]
        for result in split_results.values()
    )

    print(f"\nTotal tokens across all splits: {total_tokens:,}")
    print(f"Total EOS tokens across all splits: {total_eos:,}")

    print(
        "\nNote: EOS counts represent the number of EOS tokens "
        "observed in the binary data."
    )


# =============================================================================
# 9. DATASET STATISTICS SUMMARY
# =============================================================================

def print_dataset_summary(split_results):

    print("\n" + "=" * 80)
    print("COMPLETE DATASET SUMMARY")
    print("=" * 80)

    total_tokens = 0
    total_stories = 0
    total_bytes = 0
    total_shards = 0

    print(
        f"\n{'Split':<15}"
        f"{'Shards':>10}"
        f"{'Tokens':>18}"
        f"{'EOS / Stories':>18}"
        f"{'Size (MiB)':>15}"
    )

    print("-" * 76)

    for split in SPLITS:

        result = split_results[split]

        print(
            f"{split:<15}"
            f"{result['shard_count']:>10,}"
            f"{result['total_tokens']:>18,}"
            f"{result['total_eos']:>18,}"
            f"{result['total_bytes'] / (1024 ** 2):>15.2f}"
        )

        total_tokens += result["total_tokens"]
        total_stories += result["total_eos"]
        total_bytes += result["total_bytes"]
        total_shards += result["shard_count"]

    print("-" * 76)

    print(
        f"{'TOTAL':<15}"
        f"{total_shards:>10,}"
        f"{total_tokens:>18,}"
        f"{total_stories:>18,}"
        f"{total_bytes / (1024 ** 2):>15.2f}"
    )

    print("\nInterpretation:")
    print(f"  Total tokens: {total_tokens:,}")
    print(f"  Total EOS tokens: {total_stories:,}")
    print(f"  Total shards: {total_shards:,}")
    print(f"  Total size: {total_bytes / (1024 ** 3):.3f} GiB")


# =============================================================================
# 10. MAIN
# =============================================================================

def main():

    print("\n" + "=" * 80)
    print("TINY LANGUAGE MODEL — DATASET UTILITY")
    print("=" * 80)

    print(f"\nProject root: {PROJECT_ROOT}")
    print(f"Dataset ID: {DATASET_ID}")
    print(f"Local dataset directory: {DATA_DIR}")

    print(f"\nVocabulary size: {VOCAB_SIZE}")
    print(f"EOS token ID: {EOS_TOKEN_ID}")
    print(f"Token data type: {TOKEN_DTYPE}")
    print(f"Bytes per token: {BYTES_PER_TOKEN}")

    # 1. Download or synchronize dataset.
    download_dataset()

    # 2. Inspect local files.
    file_info = inspect_dataset_files()

    # 3. Read metadata.
    inspect_metadata(file_info["metadata_files"])

    # 4. Group shards by split.
    shards_by_split = identify_split_shards(
        file_info["binary_shards"]
    )

    # 5. Analyze each split.
    split_results = {}

    for split in SPLITS:

        if not shards_by_split[split]:
            raise FileNotFoundError(
                f"No binary shards found for split: {split}"
            )

        split_results[split] = analyze_split(
            split,
            shards_by_split[split],
        )

    # 6. Verify vocabulary range and EOS counts.
    verify_token_ids(split_results)

    # 7. Print complete summary.
    print_dataset_summary(split_results)

    print("\n" + "=" * 80)
    print("DATASET INSPECTION AND VERIFICATION COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()
