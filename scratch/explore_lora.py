from mlx_lm import load
from mlx_lm.utils import load_config
from mlx_lm.models import lora
import mlx.nn as nn

model_path = "HuggingFaceTB/SmolLM-135M"
model, tokenizer = load(model_path)

# Add LoRA to the model
# Typically we target q_proj and v_proj in the attention layers
lora_config = {
    "rank": 8,
    "alpha": 16,
    "dropout": 0.05,
    "target_modules": ["q_proj", "v_proj"]
}

# In mlx-lm, we can use lora.linear_to_lora_layers
# But let's see how it's structured
print("Model type:", type(model))

def count_params(m):
    return sum(p.size for _, p in m.parameters().items())

print("Original params:", count_params(model))

# Simple way to wrap layers with LoRA in MLX
class LoRALinear(nn.Module):
    def __init__(self, linear, rank=8, alpha=16):
        super().__init__()
        self.linear = linear
        self.lora_a = nn.Linear(linear.input_dims, rank, bias=False)
        self.lora_b = nn.Linear(rank, linear.output_dims, bias=False)
        self.scale = alpha / rank
        
    def __call__(self, x):
        return self.linear(x) + (self.lora_b(self.lora_a(x)) * self.scale)

# We'll need a more robust way to inject this into the transformer
# But for now, let's just see if we can get the parameters
