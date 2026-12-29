"""Quantum-inspired evolutionary algorithm (classical simulation of Q-bits)."""

import math

import numpy as np


class QubitPopulation:
    """Each individual is a vector of angles; P(bit = 1) = sin^2(theta)."""

    def __init__(self, n_bits, population_size=4, seed=42,
                 delta=0.05 * math.pi, margin=0.1 * math.pi):
        self.rng = np.random.default_rng(seed)
        self.theta = np.full((population_size, n_bits), math.pi / 4)
        self.delta = delta
        # The margin keeps every bit able to flip, which limits early collapse.
        self.low, self.high = margin, math.pi / 2 - margin

    def observe(self):
        """Sample one bit string from each individual."""
        draws = self.rng.random(self.theta.shape)
        return (draws < np.sin(self.theta) ** 2).astype(int)

    def rotate_toward(self, best_bits):
        """Rotation gate: shift probabilities toward the best string so far."""
        direction = np.where(np.asarray(best_bits) == 1, 1.0, -1.0)
        self.theta = np.clip(self.theta + self.delta * direction, self.low, self.high)
