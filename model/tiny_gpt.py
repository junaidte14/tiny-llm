
"""
TinyGPT — Small GPT Language Model
==================================

Architecture:
    Vocabulary size:       8192
    Context length:        256
    Embedding dimension:   256
    Transformer layers:    4
    Attention heads:       4
    Feed-forward dimension:1024
    Dropout:               0.1

Design:
    - Decoder-only Transformer
    - Pre-LayerNorm
    - GELU activation
    - Learned positional embeddings
    - Tied token embedding and output weights
    - Causal attention
    - Optional padding-aware attention mask

This module contains model architecture only.
Dataset loading, training, evaluation, and checkpointing
belong in train.py.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# CONFIGURATION
# ============================================================

class GPTConfig:
    """Configuration for TinyGPT."""

    def __init__(
        self,
        vocab_size: int = 8192,
        block_size: int = 256,
        n_embd: int = 256,
        n_layer: int = 4,
        n_head: int = 4,
        dropout: float = 0.1,
        initializer_range: float = 0.02,
    ):
        if n_embd % n_head != 0:
            raise ValueError(
                "Embedding dimension must be divisible by "
                "the number of attention heads."
            )

        if vocab_size <= 0 or block_size <= 0:
            raise ValueError(
                "Vocabulary size and block size must be positive."
            )

        if n_layer <= 0 or n_head <= 0:
            raise ValueError(
                "Number of layers and heads must be positive."
            )

        if not 0.0 <= dropout < 1.0:
            raise ValueError("Dropout must be in [0, 1).")

        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_embd = n_embd
        self.n_layer = n_layer
        self.n_head = n_head
        self.dropout = dropout
        self.initializer_range = initializer_range

        self.head_dim = n_embd // n_head

# ============================================================
# CAUSAL SELF-ATTENTION
# ============================================================

class CausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention.

    Supports:
        1. Causal masking: tokens cannot attend to future tokens.
        2. Padding masking: tokens cannot attend to padding keys.

    PyTorch scaled_dot_product_attention uses Boolean True
    to indicate positions that are allowed to participate.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.head_dim
        self.dropout = config.dropout

        # One projection produces query, key, and value.
        self.qkv = nn.Linear(
            config.n_embd,
            3 * config.n_embd,
        )

        self.proj = nn.Linear(
            config.n_embd,
            config.n_embd,
        )

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x:
                Tensor with shape (batch, sequence, embedding).

            key_valid_mask:
                Optional Boolean tensor with shape
                (batch, sequence).

                True means a token is valid.
                False means a token is padding.

        Returns:
            Tensor with shape (batch, sequence, embedding).
        """

        batch_size, sequence_length, embedding_dim = x.shape

        if sequence_length == 0:
            raise ValueError("Sequence length cannot be zero.")

        # ----------------------------------------------------
        # Create query, key, and value
        # ----------------------------------------------------

        qkv = self.qkv(x)

        qkv = qkv.view(
            batch_size,
            sequence_length,
            3,
            self.n_head,
            self.head_dim,
        )

        # Shape:
        # (3, batch, heads, sequence, head_dim)

        q, k, v = qkv.permute(
            2, 0, 3, 1, 4
        ).unbind(0)

        # ----------------------------------------------------
        # Construct attention mask
        # ----------------------------------------------------

        if key_valid_mask is None:

            # Standard causal attention.
            attention_mask = None
            is_causal = True

        else:

            if key_valid_mask.shape != (
                batch_size,
                sequence_length,
            ):
                raise ValueError(
                    "key_valid_mask must have shape "
                    "(batch_size, sequence_length)."
                )

            key_valid_mask = key_valid_mask.to(
                device=x.device,
                dtype=torch.bool,
            )

            # Every sequence must contain at least one valid key.
            if not key_valid_mask.any(dim=1).all():
                raise ValueError(
                    "Every sequence must contain at least "
                    "one valid token."
                )

            # Causal mask:
            # True means key position <= query position.
            causal_mask = torch.tril(
                torch.ones(
                    sequence_length,
                    sequence_length,
                    device=x.device,
                    dtype=torch.bool,
                )
            )

            # Padding mask:
            # Only valid key positions can be attended to.
            padding_mask = key_valid_mask[:, None, None, :]

            # Combined shape:
            # (batch, 1, sequence, sequence)
            #
            # True means attention is allowed.
            attention_mask = (
                causal_mask[None, None, :, :]
                & padding_mask
            )

            is_causal = False

        # ----------------------------------------------------
        # Scaled dot-product attention
        # ----------------------------------------------------

        attention_output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attention_mask,
            dropout_p=(
                self.dropout if self.training else 0.0
            ),
            is_causal=is_causal,
        )

        # ----------------------------------------------------
        # Merge attention heads
        # ----------------------------------------------------

        attention_output = attention_output.transpose(
            1, 2
        ).contiguous()

        attention_output = attention_output.view(
            batch_size,
            sequence_length,
            embedding_dim,
        )

        attention_output = self.proj(attention_output)

        attention_output = self.resid_dropout(
            attention_output
        )

        return attention_output


# ============================================================
# FEED-FORWARD NETWORK
# ============================================================

class FeedForward(nn.Module):
    """
    Position-wise feed-forward network.

    256 -> 1024 -> 256
    """

    def __init__(self, config: GPTConfig):
        super().__init__()

        hidden_dim = 4 * config.n_embd

        self.network = nn.Sequential(
            nn.Linear(config.n_embd, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


# ============================================================
# TRANSFORMER BLOCK
# ============================================================

class TransformerBlock(nn.Module):
    """
    Pre-LayerNorm Transformer decoder block.

    Structure:

        x = x + Attention(LayerNorm(x))
        x = x + FeedForward(LayerNorm(x))
    """

    def __init__(self, config: GPTConfig):
        super().__init__()

        self.ln1 = nn.LayerNorm(config.n_embd)

        self.attention = CausalSelfAttention(config)

        self.ln2 = nn.LayerNorm(config.n_embd)

        self.feed_forward = FeedForward(config)

    def forward(
        self,
        x: torch.Tensor,
        key_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:

        # Attention residual connection.
        x = x + self.attention(
            self.ln1(x),
            key_valid_mask=key_valid_mask,
        )

        # Feed-forward residual connection.
        x = x + self.feed_forward(
            self.ln2(x)
        )

        return x

# ============================================================
# TINY GPT
# ============================================================

class TinyGPT(nn.Module):
    """
    Decoder-only GPT language model.

    Input:
        input_ids: (batch, sequence)

    Optional:
        key_valid_mask: (batch, sequence)

    Output:
        logits: (batch, sequence, vocabulary_size)
    """

    def __init__(self, config: GPTConfig | None = None):
        super().__init__()

        self.config = config or GPTConfig()

        # ----------------------------------------------------
        # Token and positional embeddings
        # ----------------------------------------------------

        self.token_embedding = nn.Embedding(
            self.config.vocab_size,
            self.config.n_embd,
        )

        self.position_embedding = nn.Embedding(
            self.config.block_size,
            self.config.n_embd,
        )

        self.embedding_dropout = nn.Dropout(
            self.config.dropout
        )

        # ----------------------------------------------------
        # Transformer blocks
        # ----------------------------------------------------

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(self.config)
                for _ in range(self.config.n_layer)
            ]
        )

        # ----------------------------------------------------
        # Final normalization
        # ----------------------------------------------------

        self.final_norm = nn.LayerNorm(
            self.config.n_embd
        )

        # ----------------------------------------------------
        # Language-model output head
        # ----------------------------------------------------

        self.lm_head = nn.Linear(
            self.config.n_embd,
            self.config.vocab_size,
            bias=False,
        )

        # Tie output weights to token embeddings.
        self.lm_head.weight = self.token_embedding.weight

        # Initialize model parameters.
        self.apply(self._initialize_weights)

    def _initialize_weights(self, module: nn.Module):
        """Initialize linear and embedding weights."""

        if isinstance(module, nn.Linear):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=self.config.initializer_range,
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=self.config.initializer_range,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        key_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            input_ids:
                Integer token IDs, shape (batch, sequence).

            key_valid_mask:
                Optional Boolean validity mask, shape
                (batch, sequence).

        Returns:
            Vocabulary logits with shape:
                (batch, sequence, vocab_size)
        """

        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must have shape "
                "(batch_size, sequence_length)."
            )

        batch_size, sequence_length = input_ids.shape

        if sequence_length > self.config.block_size:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds "
                f"the model context length "
                f"{self.config.block_size}."
            )

        if input_ids.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise TypeError(
                "input_ids must contain integer token IDs."
            )

        # ----------------------------------------------------
        # Token embeddings
        # ----------------------------------------------------

        token_embeddings = self.token_embedding(input_ids)

        # ----------------------------------------------------
        # Positional embeddings
        # ----------------------------------------------------

        positions = torch.arange(
            sequence_length,
            device=input_ids.device,
        )

        position_embeddings = self.position_embedding(
            positions
        )

        # ----------------------------------------------------
        # Combine embeddings
        # ----------------------------------------------------

        x = token_embeddings + position_embeddings

        x = self.embedding_dropout(x)

        # ----------------------------------------------------
        # Transformer blocks
        # ----------------------------------------------------

        for block in self.blocks:

            x = block(
                x,
                key_valid_mask=key_valid_mask,
            )

        # ----------------------------------------------------
        # Final normalization and vocabulary projection
        # ----------------------------------------------------

        x = self.final_norm(x)

        logits = self.lm_head(x)

        return logits

    def count_parameters(
        self,
        trainable_only: bool = True,
    ) -> int:
        """Return the number of model parameters."""

        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if (
                parameter.requires_grad
                or not trainable_only
            )
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: int | None = 50,
        eos_token_id: int | None = 0,
    ) -> torch.Tensor:
        """
        Autoregressive text generation.

        Args:
            input_ids:
                Prompt token IDs, shape (1, sequence).

            max_new_tokens:
                Maximum number of generated tokens.

            temperature:
                Sampling temperature. Must be positive.

            top_k:
                Restrict sampling to the top-k logits.
                Use None to disable top-k filtering.

            eos_token_id:
                Stop generation when this token is generated.

        Returns:
            Prompt and generated tokens together.
        """

        if input_ids.ndim != 2 or input_ids.size(0) != 1:
            raise ValueError(
                "generate currently expects one prompt "
                "with shape (1, sequence_length)."
            )

        if temperature <= 0:
            raise ValueError(
                "Temperature must be greater than zero."
            )

        if max_new_tokens < 0:
            raise ValueError(
                "max_new_tokens cannot be negative."
            )

        if top_k is not None and top_k <= 0:
            raise ValueError(
                "top_k must be positive or None."
            )

        was_training = self.training
        self.eval()

        generated = input_ids

        try:

            for _ in range(max_new_tokens):

                # Keep only the latest context window.
                context = generated[
                    :, -self.config.block_size:
                ]

                logits = self(context)

                # Select logits at the final position.
                logits = logits[:, -1, :]

                # Temperature scaling.
                logits = logits / temperature

                # Top-k filtering.
                if top_k is not None:

                    k = min(top_k, logits.size(-1))

                    threshold = torch.topk(
                        logits,
                        k,
                        dim=-1,
                    ).values[:, -1, None]

                    logits = logits.masked_fill(
                        logits < threshold,
                        float("-inf"),
                    )

                # Convert logits to probabilities.
                probabilities = F.softmax(
                    logits.float(),
                    dim=-1,
                )

                # Sample the next token.
                next_token = torch.multinomial(
                    probabilities,
                    num_samples=1,
                )

                generated = torch.cat(
                    (generated, next_token),
                    dim=1,
                )

                if (
                    eos_token_id is not None
                    and next_token.item() == eos_token_id
                ):
                    break

        finally:
            self.train(was_training)

        return generated


# ============================================================
# BASIC MODEL SMOKE TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 65)
    print("TINY GPT — MODEL SMOKE TEST")
    print("=" * 65)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    config = GPTConfig()

    model = TinyGPT(config).to(device)

    print(
        f"Parameters: {model.count_parameters():,}"
    )

    print(
        f"Trainable parameters: "
        f"{model.count_parameters(trainable_only=True):,}"
    )

    # Create a small synthetic batch.
    batch_size = 2
    sequence_length = 32

    input_ids = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(batch_size, sequence_length),
        device=device,
    )

    # First sequence has 32 valid positions.
    # Second sequence has 24 valid positions and 8 padding positions.
    key_valid_mask = torch.ones(
        batch_size,
        sequence_length,
        dtype=torch.bool,
        device=device,
    )

    key_valid_mask[1, 24:] = False

    model.eval()

    with torch.no_grad():

        logits = model(
            input_ids,
            key_valid_mask=key_valid_mask,
        )

    print(f"Input shape:  {tuple(input_ids.shape)}")
    print(f"Logits shape: {tuple(logits.shape)}")
    print(f"Logits dtype: {logits.dtype}")
    print(f"Finite logits: {torch.isfinite(logits).all().item()}")

    # Verify weight tying.
    tied = (
        model.token_embedding.weight.data_ptr()
        == model.lm_head.weight.data_ptr()
    )

    print(f"Weight tying: {tied}")

    assert tied
    assert logits.shape == (
        batch_size,
        sequence_length,
        config.vocab_size,
    )
    assert torch.isfinite(logits).all()

    print("\nMODEL SMOKE TEST: PASSED")
