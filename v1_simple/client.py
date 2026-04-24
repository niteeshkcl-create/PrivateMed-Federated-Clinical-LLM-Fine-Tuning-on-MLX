import flwr as fl
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from model import ClinicalCNN, loss_fn, eval_fn
from data_utils import batch_iterate

class PrivateMedClient(fl.client.NumPyClient):
    def __init__(self, model, train_data, val_data):
        self.model = model
        self.train_data = train_data
        self.val_data = val_data
        self.optimizer = optim.Adam(learning_rate=1e-3)
        self.loss_and_grad_fn = nn.value_and_grad(self.model, loss_fn)

    def get_parameters(self, config):
        # Extract flat list of parameters as numpy arrays
        params = []
        def extract(p):
            if isinstance(p, dict):
                for k in sorted(p.keys()):
                    extract(p[k])
            elif isinstance(p, mx.array):
                params.append(np.array(p))
        extract(self.model.parameters())
        return params

    def set_parameters(self, parameters):
        # Flattened parameters back to MLX tree
        new_params = {}
        idx = 0
        
        def update_recursive(current_params, prefix=""):
            nonlocal idx
            result = {}
            for k in sorted(current_params.keys()):
                v = current_params[k]
                if isinstance(v, dict):
                    result[k] = update_recursive(v, prefix + k + ".")
                else:
                    result[k] = mx.array(parameters[idx])
                    idx += 1
            return result

        updated_tree = update_recursive(self.model.parameters())
        self.model.update(updated_tree)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        X_train, y_train = self.train_data
        
        # Local training loop
        epochs = 1
        batch_size = 32
        for _ in range(epochs):
            for X_batch, y_batch in batch_iterate(batch_size, X_train, y_train):
                loss, grads = self.loss_and_grad_fn(self.model, X_batch, y_batch)
                self.optimizer.update(self.model, grads)
                mx.eval(self.model.parameters(), self.optimizer.state)
                
        return self.get_parameters(config={}), len(X_train), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        X_test, y_test = self.val_data
        
        X_test_mx = mx.array(X_test)
        y_test_mx = mx.array(y_test)
        
        loss = loss_fn(self.model, X_test_mx, y_test_mx)
        accuracy = eval_fn(self.model, X_test_mx, y_test_mx)
        
        return float(loss), len(X_test), {"accuracy": float(accuracy)}
