import json # Import json to parse dataset files
import mlx.core as mx # Import MLX for array creation and evaluation
import numpy as np # Import numpy for data manipulation and random sampling
from mlx_lm.utils import load # Import model loading utility from MLX-LM

class ClinicalDataset:
    """
    Handles loading, tokenization, and batching of clinical text data.
    """
    def __init__(self, file_path, tokenizer, max_length=256):
        self.tokenizer = tokenizer # The tokenizer associated with the LLM
        self.max_length = max_length # Maximum sequence length for the model
        self.data = [] # List to store raw clinical text notes
        
        # Open and read the JSONL file line by line
        with open(file_path, "r") as f:
            for line in f:
                item = json.loads(line) # Convert JSON string to dictionary
                self.data.append(item["text"]) # Extract the 'text' field containing the note

    def __len__(self):
        """Returns the total number of notes in the dataset."""
        return len(self.data)

    def get_batch(self, batch_size):
        """
        Samples a random batch of text, tokenizes it, and returns a padded MLX array.
        """
        # Randomly select indices for the batch
        indices = np.random.choice(len(self.data), batch_size)
        batch_texts = [self.data[i] for i in indices]
        
        # Convert raw text into token IDs using the model's tokenizer
        tokenized = [self.tokenizer.encode(t) for t in batch_texts]
        
        # Determine the sequence length (padded to the longest in the batch, up to max_length)
        lengths = [len(t) for t in tokenized]
        max_l = min(max(lengths), self.max_length)
        
        # Initialize a zeroed numpy array for the batch tokens
        batch_tokens = np.zeros((batch_size, max_l), dtype=np.int32)
        for i, t in enumerate(tokenized):
            l = min(len(t), max_l) # Calculate how much of the token list to copy
            batch_tokens[i, :l] = t[:l] # Fill the array with tokens
            
        return mx.array(batch_tokens) # Convert the numpy array to an MLX array for training

def load_hospital_data(cid, tokenizer, batch_size=4):
    """
    Helper function to load a specific hospital's dataset by ID.
    """
    path = f"data/hospital_{cid}.jsonl" # Construct the path based on client ID
    dataset = ClinicalDataset(path, tokenizer) # Initialize the dataset object
    return dataset # Return the dataset for use in the federated client
