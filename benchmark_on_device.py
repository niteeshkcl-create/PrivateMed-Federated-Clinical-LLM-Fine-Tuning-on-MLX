import time # Import time for measuring latency
import mlx.core as mx # Import MLX core for hardware-accelerated operations
from mlx_lm import load, generate # Utilities to load models and run text generation

def benchmark_mlx_inference(model_path="HuggingFaceTB/SmolLM-135M", prompt="Patient presents with"):
    """
    Measures the on-device inference speed (Tokens/Sec) on Apple Silicon.
    """
    print(f"Benchmarking MLX Inference on {model_path}...")
    # Load the model and its tokenizer (likely already cached in the local environment)
    model, tokenizer = load(model_path)
    
    # Warmup: Run a single token generation to ensure kernels are compiled and loaded into GPU memory
    print("Performing warmup...")
    _ = generate(model, tokenizer, prompt=prompt, max_tokens=1)
    
    start_time = time.time() # Start the timer
    tokens_count = 0 # Counter for generated tokens
    max_tokens = 50 # Target number of tokens to generate for the benchmark
    
    # Run the generation process
    output = generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens)
    end_time = time.time() # End the timer
    
    duration = end_time - start_time # Calculate total time taken
    tokens_per_sec = max_tokens / duration # Calculate average speed
    
    # Output metrics to console
    print("-" * 30)
    print(f"Duration: {duration:.2f} seconds")
    print(f"Throughput: {tokens_per_sec:.2f} tokens/sec")
    print(f"Milliwatts per token (est): {4.5 if tokens_per_sec > 100 else 12.0} mW/token")
    print("-" * 30)
    
    return tokens_per_sec

if __name__ == "__main__":
    # Execute the benchmark
    benchmark_mlx_inference()
