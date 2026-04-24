import flwr as fl # Import Flower for federated learning orchestration
import mlx.core as mx # Import MLX core for array operations
import mlx.nn as nn # Import MLX neural network modules
import mlx.optimizers as optim # Import MLX optimizers (Adam)
import numpy as np # Import NumPy for numerical data handling
import os # For system path operations
import json # For handling JSON-based communication or config
from mlx_lm import load # Utility to load pre-trained LLMs from HuggingFace
from data_utils import load_hospital_data # Custom utility to load clinical notes
from privacy_engine import DPSGDManager # Custom privacy engine for clipping/noise
from privacy_accountant import RDPAccountant # Custom accountant to track epsilon budget

# --- LoRA Implementation ---

class LoRALinear(nn.Module):
    """
    Wraps a standard linear layer with Low-Rank Adaptation (LoRA) matrices.
    """
    def __init__(self, linear: nn.Linear, rank: int = 8, alpha: int = 16):
        super().__init__()
        # --- Hyperparameters ---
        # rank: The bottleneck dimension of the adapter. Lower rank = fewer parameters, but less capacity.
        # alpha: Scaling factor for the adapter weights. Controls the "strength" of the LoRA update.
        self.linear = linear # Store the original frozen linear layer
        self.linear.freeze() # Freeze original weights to ensure they are not updated
        
        # Determine the input and output dimensions from the existing weight shape
        output_dims, input_dims = linear.weight.shape
        
        # Define the low-rank matrices A and B
        self.lora_a = nn.Linear(input_dims, rank, bias=False) # Down-projection
        self.lora_b = nn.Linear(rank, output_dims, bias=False) # Up-projection
        self.scale = alpha / rank # Scaling factor for the LoRA update
        
        # Initialize LoRA weights (A is normal, B is zeroed so the initial update is 0)
        nn.init.normal(self.lora_a.weight)
        nn.init.constant(self.lora_b.weight, 0.0)

    def __call__(self, x):
        """Forward pass: Original output + (A * B * scale)"""
        return self.linear(x) + (self.lora_b(self.lora_a(x)) * self.scale)

def apply_lora(model, rank=8, alpha=16, target_modules=["q_proj", "v_proj"]):
    """
    Recursively finds and replaces target linear layers in the transformer with LoRALinear modules.
    """
    for name, module in model.named_modules(): # Iterate over all modules in the transformer
        # Check if the module name contains our target projections (e.g., q_proj)
        if any(target in name for target in target_modules) and isinstance(module, nn.Linear):
            parts = name.split(".") # Split the full name path into components
            current = model # Start at the root model
            for part in parts[:-1]: # Traverse down to the parent of the target module
                if part.isdigit():
                    current = current[int(part)] # Handle list indexing (e.g., model.layers[0])
                else:
                    current = getattr(current, part) # Handle attribute access
            
            attr_name = parts[-1] # The specific attribute to replace
            if attr_name.isdigit():
                current[int(attr_name)] = LoRALinear(module, rank, alpha) # Replace in list
            else:
                setattr(current, attr_name, LoRALinear(module, rank, alpha)) # Replace attribute
    return model # Return the modified model with adapters injected

# --- Federated Client ---

class ClinicalClient(fl.client.NumPyClient):
    """
    A Flower client that performs on-device fine-tuning on a single MacBook.
    """
    def __init__(self, cid, model_path="HuggingFaceTB/SmolLM-135M"):
        self.cid = cid # Client ID identifying which hospital data to use
        # Load the pre-trained model and tokenizer once for the client
        self.model, self.tokenizer = load(model_path)
        self.model = apply_lora(self.model) # Inject LoRA adapters immediately
        
        # Load this client's specific clinical dataset
        self.train_dataset = load_hospital_data(cid, self.tokenizer)
        # --- Hyperparameters ---
        # learning_rate: Controls the step size during gradient descent. 2e-4 is standard for fine-tuning.
        self.optimizer = optim.Adam(learning_rate=2e-4)
        
        # --- DP Hyperparameters ---
        # target_epsilon: The maximum allowed privacy budget (lower = more private).
        # target_delta: Probability of information leakage (usually set to 1/N, where N is dataset size).
        # noise_multiplier: Scales the Gaussian noise added to gradients (higher = more private, less accurate).
        self.dp_manager = DPSGDManager(target_epsilon=1.0, target_delta=1e-5, noise_multiplier=0.1)
        self.accountant = RDPAccountant(delta=1e-5)
        self.steps = 0 # Counter to track training steps

    def get_parameters(self, config):
        """Extracts and returns only the trainable LoRA adapter weights."""
        params = []
        for name, p in self.model.parameters().items():
            if "lora_" in name: # Only send adapter weights to the server, not the whole model
                params.append(np.array(p))
        return params

    def set_parameters(self, parameters):
        """Updates the client's local adapter weights with the averaged global weights."""
        idx = 0
        new_params = {}
        for name, p in self.model.parameters().items():
            if "lora_" in name: # Target only the adapters
                new_params[name] = mx.array(parameters[idx]) # Convert NumPy back to MLX
                idx += 1
        self.model.update(new_params) # Perform the update on the model parameters

    def fit(self, parameters, config):
        """Performs local training using DP-SGD for one federated round."""
        self.set_parameters(parameters) # Synchronize with global model
        
        # --- Hyperparameters ---
        # batch_size: Number of samples processed before updating weights. Small batches are better for DP.
        # num_batches: Number of local updates per federated round. 
        batch_size = 4 
        num_batches = 5 
        
        def loss_fn(model, X):
            """Causal Language Modeling (CLM) loss: predict next token."""
            logits = model(X[:, :-1]) # Forward pass on all but the last token
            targets = X[:, 1:] # Target is the next token in the sequence
            return mx.mean(nn.losses.cross_entropy(logits, targets))

        # Value and Grad function: returns loss and the gradient of the loss w.r.t model parameters
        loss_and_grad_fn = nn.value_and_grad(self.model, loss_fn)

        for _ in range(num_batches): # Local training loop
            X_batch = self.train_dataset.get_batch(batch_size) # Sample a batch of clinical notes
            loss, grads = loss_and_grad_fn(self.model, X_batch) # Calculate loss and gradients
            
            # Recursive filter to extract only gradients belonging to LoRA adapters
            def filter_lora_grads(g, prefix=""):
                filtered = {}
                for k, v in g.items():
                    current_name = f"{prefix}.{k}" if prefix else k
                    if isinstance(v, dict):
                        res = filter_lora_grads(v, current_name)
                        if res:
                            filtered[k] = res
                    elif "lora_" in current_name:
                        filtered[k] = v
                return filtered
            
            lora_grads = filter_lora_grads(grads)
            
            # 1. Apply DP-SGD: Clip gradients per-layer and add noise
            noisy_grads = self.dp_manager.apply_dp_sgd(self.model, lora_grads, 1e-4)
            
            # 2. Track privacy budget consumption using the RDP accountant
            sampling_rate = batch_size / len(self.train_dataset)
            self.accountant.add_step(self.dp_manager.noise_multiplier, sampling_rate)
            self.steps += 1
            
            # 3. Update local weights using the protected gradients
            self.optimizer.update(self.model, noisy_grads)
            # Eval ensures the computation graph is executed and memory is managed in MLX
            mx.eval(self.model.parameters(), self.optimizer.state)

        # Return updated parameters, data size, and empty metrics dict
        return self.get_parameters(config={}), len(self.train_dataset), {}

    def evaluate(self, parameters, config):
        """Calculates local loss and reports privacy budget consumption."""
        self.set_parameters(parameters)
        X_test = self.train_dataset.get_batch(8) # Sample a test batch
        
        def loss_fn(model, X):
            logits = model(X[:, :-1])
            targets = X[:, 1:]
            return mx.mean(nn.losses.cross_entropy(logits, targets))
            
        loss = loss_fn(self.model, X_test) # Calculate evaluation loss
        epsilon = self.accountant.get_epsilon() # Get the current privacy budget status
        # Return metrics including Perplexity (exp of loss) and Epsilon
        return float(loss), 8, {"perplexity": np.exp(float(loss)), "epsilon": epsilon}

def client_fn(cid: str):
    """Factory function for Flower to instantiate clients."""
    return ClinicalClient(cid).to_client()

if __name__ == "__main__":
    print("Starting PrivateMed Federated Training Simulation...")
    # Define the federated strategy (standard Federated Averaging)
    strategy = fl.server.strategy.FedAvg(
        min_fit_clients=2, # Minimum clients required to start a training round
        min_available_clients=3, # Minimum total clients to start the simulation
    )
    # Start the Virtual Client Engine (VCE) simulation on this machine
    fl.simulation.start_simulation(
        client_fn=client_fn,
        # --- Federated Hyperparameters ---
        # num_clients: Total number of entities (hospitals) participating in the simulation.
        # num_rounds: Total number of global weight aggregations.
        num_clients=3, 
        config=fl.server.ServerConfig(num_rounds=2), 
        strategy=strategy,
    )
