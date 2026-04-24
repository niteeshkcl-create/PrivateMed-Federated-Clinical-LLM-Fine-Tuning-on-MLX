from mlx_lm import load
model, _ = load("HuggingFaceTB/SmolLM-135M")
for k in list(model.parameters().keys())[:100]:
    print(k)
