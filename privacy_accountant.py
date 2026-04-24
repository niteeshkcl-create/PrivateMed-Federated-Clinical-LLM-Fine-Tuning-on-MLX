import math # Import math for logarithmic calculations
import numpy as np # Import numpy for array and math operations

class RDPAccountant:
    """
    A Rényi Differential Privacy (RDP) accountant to track epsilon consumption.
    """
    def __init__(self, delta=1e-5):
        self.delta = delta # The failure probability delta (fixed for the tracking)
        self.rdp = [] # List to store the accumulated RDP values for each alpha
        # Pre-defined list of moments (alpha) to check for the tightest epsilon bound
        self.alphas = [1.1, 1.2, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0, 20.0, 50.0]

    def add_step(self, noise_multiplier, sampling_rate):
        """
        Adds a single DP-SGD step to the total privacy cost.
        """
        for i, alpha in enumerate(self.alphas):
            # Formula for RDP of Gaussian mechanism with subsampling:
            # R_alpha is approximately alpha * (q^2) / (2 * sigma^2) where q is the sampling rate
            step_rdp = alpha * (sampling_rate ** 2) / (2 * (noise_multiplier ** 2))
            
            if len(self.rdp) <= i:
                self.rdp.append(step_rdp) # Initialize for the first step
            else:
                self.rdp[i] += step_rdp # Accumulate the cost over training steps

    def get_epsilon(self):
        """
        Converts the accumulated RDP values into the standard (epsilon, delta) budget.
        """
        if not self.rdp:
            return 0.0 # Return 0 if no steps have been recorded
            
        epsilons = [] # List to hold the epsilon values calculated at different alphas
        for i, alpha in enumerate(self.alphas):
            # The conversion formula: epsilon = R_alpha + (log(1/delta) / (alpha - 1))
            eps = self.rdp[i] + (math.log(1.0 / self.delta) / (alpha - 1.0))
            epsilons.append(eps)
            
        return min(epsilons) # Return the smallest (tightest) epsilon found across all alphas

if __name__ == "__main__":
    # Test simulation
    accountant = RDPAccountant()
    for _ in range(100): # Simulate 100 mini-batch updates
        accountant.add_step(noise_multiplier=0.8, sampling_rate=0.01)
    print(f"Current Epsilon consumption: {accountant.get_epsilon():.2f}")
