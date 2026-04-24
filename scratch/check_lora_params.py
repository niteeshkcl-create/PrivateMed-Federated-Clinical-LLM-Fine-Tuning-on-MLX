from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers
import mlx.core as mx

model_path = "HuggingFaceTB/SmolLM-135M"
model, tokenizer = load(model_path)

# Add LoRA
config = {
    "rank": 8,
    "alpha": 16,
    "dropout": 0.05,
    "scale": 2.0, # alpha / rank
    "keys": ["q_proj", "v_proj"],
}
# The config structure for mlx-lm tuner usually looks like this
linear_to_lora_layers(model, 30, config)

# Filter parameters to only include LoRA
lora_params = [(k, v) for k, v in model.parameters().items() if "lora_" in k]

print(f"Number of LoRA parameter tensors: {len(lora_params)}")
for k, v in lora_params[:5]:
    print(f"{k}: {v.shape}")
