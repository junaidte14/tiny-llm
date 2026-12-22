
import torch
from pathlib import Path

checkpoint_path = (
    Path(__file__).resolve().parent
    / "checkpoints"
    / "kaggle_last_checkpoint.pt"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=False
)

print("=" * 60)
print("CHECKPOINT STRUCTURE")
print("=" * 60)

print("\nTop-level keys:")
for key in checkpoint.keys():
    print(f"- {key}")

print("\nConfiguration type:")
print(type(checkpoint["config"]))

print("\nConfiguration contents:")
print(checkpoint["config"])

print("\nModel state dictionary keys (first 15):")
for key in list(checkpoint["model_state_dict"].keys())[:15]:
    print(key)

print("\nModel architecture clues:")

state_dict = checkpoint["model_state_dict"]

for key, tensor in state_dict.items():
    if key in [
        "token_embedding.weight",
        "position_embedding.weight",
        "lm_head.weight",
    ]:
        print(f"{key}: {tuple(tensor.shape)}")

print("\nTransformer block indices:")

block_indices = sorted({
    int(key.split(".")[1])
    for key in state_dict
    if key.startswith("blocks.")
})

print(block_indices)