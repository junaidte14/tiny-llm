import os
from dotenv import load_dotenv
from pathlib import Path

from huggingface_hub import HfApi

# =============================================================================
# CONFIGURATION
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TOKENIZED_DIR = PROJECT_ROOT / "data" / "tokenized"

TOKENIZER_PATH = (
    PROJECT_ROOT
    / "tokenization"
    / "tinystories_tokenizer.json"
)

# Replace with your actual Hugging Face account/repository name.
REPO_ID = "junaidte14/tinystories-bpe"

REPO_TYPE = "dataset"

# Start private. We can change visibility later.
PRIVATE = True

# =============================================================================
# LOAD HUGGING FACE TOKEN FROM PROJECT ROOT
# =============================================================================

ENV_PATH = PROJECT_ROOT / ".env"

if not ENV_PATH.exists():
    raise FileNotFoundError(
        f".env file not found: {ENV_PATH}"
    )

load_dotenv(ENV_PATH)

HF_TOKEN = os.getenv("HF_TOKEN")

if not HF_TOKEN:
    raise ValueError(
        "HF_TOKEN is missing from the root .env file."
    )

# =============================================================================
# VALIDATE LOCAL FILES
# =============================================================================

def validate_files():

    required_dirs = [
        TOKENIZED_DIR / "train",
        TOKENIZED_DIR / "validation",
        TOKENIZED_DIR / "test",
    ]

    for directory in required_dirs:

        if not directory.exists():
            raise FileNotFoundError(directory)

        shards = list(directory.glob("shard_*.bin"))

        if not shards:
            raise FileNotFoundError(
                f"No binary shards found in {directory}"
            )

        if not (directory / "metadata.json").exists():
            raise FileNotFoundError(
                f"metadata.json missing in {directory}"
            )

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(TOKENIZER_PATH)

    print("Local dataset files validated.")

# =============================================================================
# CREATE DATASET CARD
# =============================================================================

def create_readme():

    readme = """---
license: cdla-sharing-1.0
task_categories:
- text-generation
language:
- en
pretty_name: TinyStories Tokenized with Custom BPE
---

# TinyStories — Custom BPE Tokenization

## Overview

A tokenized version of the TinyStories dataset prepared for
training a decoder-only Transformer from scratch.

Original dataset:
https://huggingface.co/datasets/roneneldan/TinyStories

Original dataset license: CDLA-Sharing-1.0.
Please consult the original license and dataset card for
redistribution requirements.

## Tokenizer

- Algorithm: Byte Pair Encoding (BPE)
- Vocabulary size: 8,192
- Base byte tokens: 256
- BPE merges: 7,935
- Special token: <|endoftext|>
- EOS token ID: 0

The tokenizer configuration is included in tokenizer/.

## Dataset partitions

- train: 2,098,638 stories
- validation: 21,990 stories
- test: 21,081 stories

The test partition was deterministically selected from
the original training split using SHA-256 hashing.

The official validation partition remains separate.

## Storage format

- Binary files (.bin)
- Unsigned 16-bit integers
- Little-endian byte order
- Stories are independently encoded and terminated by EOS.
- Each partition contains metadata.json.

## Intended use

Educational and research use for training small language
models and studying tokenizer and Transformer internals.

## Preprocessing

The original TinyStories text was tokenized using a custom
byte-level BPE tokenizer.

The tokenizer training sample was selected only from the
training partition. Validation and test stories were
excluded from tokenizer training.
"""

    readme_path = TOKENIZED_DIR / "README.md"

    readme_path.write_text(
        readme,
        encoding="utf-8"
    )

    return readme_path

# =============================================================================
# UPLOAD TO HUGGING FACE
# =============================================================================

def upload_dataset():

    api = HfApi(token=HF_TOKEN)

    print("\nCreating/checking dataset repository...")

    api.create_repo(
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        private=PRIVATE,
        exist_ok=True,
        token=HF_TOKEN
    )

    print("\nUploading tokenized dataset folders...")

    api.upload_folder(
        folder_path=str(TOKENIZED_DIR),
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        token=HF_TOKEN,
        commit_message="Upload tokenized TinyStories dataset"
    )

    print("\nUploading BPE tokenizer configuration...")

    api.upload_file(
        path_or_fileobj=str(TOKENIZER_PATH),
        path_in_repo="tokenizer/tinystories_tokenizer.json",
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        token=HF_TOKEN,
        commit_message="Upload trained BPE tokenizer"
    )

    print("\nUPLOAD COMPLETED")
    print("Repository:", f"https://huggingface.co/datasets/{REPO_ID}")

# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":

    validate_files()

    create_readme()

    upload_dataset()
