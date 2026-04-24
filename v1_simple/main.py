import flwr as fl
import mlx.core as mx
from model import ClinicalCNN
from data_utils import load_clinical_data
from client import PrivateMedClient
import numpy as np

# Load data once
client_data, test_data = load_clinical_data('pneumoniamnist', num_clients=3)

def client_fn(cid: str):
    # Initialize a fresh model for each client
    model = ClinicalCNN()
    # Use the specific data partition for this client
    idx = int(cid)
    train_data = client_data[idx]
    # Use global test data for evaluation within client (common in simulation)
    return PrivateMedClient(model, train_data, test_data).to_client()

# Define aggregation strategy
strategy = fl.server.strategy.FedAvg(
    fraction_fit=1.0,
    fraction_evaluate=1.0,
    min_fit_clients=3,
    min_evaluate_clients=3,
    min_available_clients=3,
)

if __name__ == "__main__":
    print("Starting PrivateMed Federated Simulation...")
    print(f"Number of clients: 3")
    print(f"Backend: MLX (Apple Silicon Optimized)")
    
    # Start simulation
    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=3,
        config=fl.server.ServerConfig(num_rounds=5),
        strategy=strategy,
    )
