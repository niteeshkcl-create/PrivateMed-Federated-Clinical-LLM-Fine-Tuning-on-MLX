import numpy as np
import medmnist
from medmnist import INFO
import mlx.core as mx

def load_clinical_data(data_flag='pneumoniamnist', num_clients=3):
    """
    Loads PneumoniaMNIST and partitions it into multiple clients for FL simulation.
    """
    info = INFO[data_flag]
    DataClass = getattr(medmnist, info['python_class'])
    
    # Load dataset
    train_dataset = DataClass(split='train', download=True)
    test_dataset = DataClass(split='test', download=True)
    
    # Convert to numpy and normalize
    x_train = (train_dataset.imgs.astype(np.float32) / 255.0)
    y_train = train_dataset.labels.astype(np.int32).flatten()
    
    x_test = (test_dataset.imgs.astype(np.float32) / 255.0)
    y_test = test_dataset.labels.astype(np.int32).flatten()
    
    # Add channel dimension if grayscale
    if len(x_train.shape) == 3:
        x_train = x_train[..., np.newaxis]
        x_test = x_test[..., np.newaxis]
        
    # Partition data for clients (Simple IID partitioning)
    indices = np.random.permutation(len(x_train))
    split_indices = np.array_split(indices, num_clients)
    
    client_data = []
    for idx_list in split_indices:
        client_data.append((x_train[idx_list], y_train[idx_list]))
        
    return client_data, (x_test, y_test)

def batch_iterate(batch_size, X, y):
    perm = np.random.permutation(y.size)
    for s in range(0, y.size, batch_size):
        ids = perm[s : s + batch_size]
        yield mx.array(X[ids]), mx.array(y[ids])

if __name__ == "__main__":
    client_data, test_data = load_clinical_data()
    print(f"Loaded {len(client_data)} clients.")
    print(f"Client 0 data shape: {client_data[0][0].shape}")
    print(f"Test data shape: {test_data[0].shape}")
