import mlx.core as mx # Import MLX core for array operations
import numpy as np # Import NumPy for statistical operations

class DPSGDManager:
    """
    Manages Differential Privacy (DP) logic, specifically clipping and noise addition.
    """
    def __init__(self, target_epsilon, target_delta, noise_multiplier, max_grad_norm=1.0):
        self.target_epsilon = target_epsilon # The desired privacy budget epsilon
        self.target_delta = target_delta # The desired privacy budget delta (usually 1/N)
        self.noise_multiplier = noise_multiplier # Factor determining the amount of noise to add
        self.max_grad_norm = max_grad_norm # Default clipping threshold for the gradients
        self.layer_norms = {} # Dictionary to store historical gradient norms per layer

    def apply_dp_sgd(self, model, grads, learning_rate):
        """
        Applies DP-SGD with Adaptive Per-Layer Clipping to a nested tree of gradients.
        """
        def process_tree(tree, prefix=""):
            """Recursively traverses the gradient tree to clip and add noise."""
            processed = {} # Dictionary to hold the privacy-protected gradients
            for k, v in tree.items(): # Iterate over each layer/parameter in the current branch
                name = f"{prefix}.{k}" if prefix else k # Construct the full layer name
                if isinstance(v, dict): # If the value is another dictionary, recurse deeper
                    processed[k] = process_tree(v, name)
                else: # If the value is a gradient array
                    # 1. Track and calculate adaptive threshold for this layer
                    current_norm = mx.norm(v).item() # Calculate the L2 norm of the current gradient
                    if name not in self.layer_norms:
                        self.layer_norms[name] = [] # Initialize history for new layers
                    self.layer_norms[name].append(current_norm) # Store the current norm
                    
                    # Adaptive Threshold Logic:
                    # threshold: The clipping norm. Gradients larger than this are scaled down.
                    # We use the 75th percentile of recent history to find a threshold that 
                    # preserves most of the signal while ensuring privacy.
                    if len(self.layer_norms[name]) > 5:
                        threshold = np.percentile(self.layer_norms[name][-50:], 75)
                    else:
                        # max_grad_norm: Initial fallback threshold before history is built.
                        threshold = self.max_grad_norm 
                    
                    # 2. Per-Layer Clipping: Ensure the norm does not exceed the threshold
                    scale = mx.minimum(1.0, threshold / (current_norm + 1e-6))
                    clipped = v * scale # Scale the gradient down if it exceeds the threshold
                    
                    # 3. Add Noise: Calibrated to the layer's threshold and noise multiplier
                    # Noise is sampled from a normal distribution and scaled by the threshold
                    noise = mx.random.normal(v.shape) * (threshold * self.noise_multiplier)
                    processed[k] = clipped + noise # Return the clipped and noisy gradient
                    
            return processed # Return the fully processed gradient tree
            
        return process_tree(grads) # Start the recursive processing of the input gradients

    def get_privacy_budget(self, steps):
        """Placeholder for reporting the current status of the privacy budget."""
        return f"epsilon={self.target_epsilon} at {steps} steps"

if __name__ == "__main__":
    # Test initialization
    dp = DPSGDManager(1.0, 1e-5, 0.5)
    print("DP Manager initialized with Adaptive Clipping.")
