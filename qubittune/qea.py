"""Quantum-inspired evolutionary algorithm (classical simulation of Q-bits)."""

import math

import numpy as np


class QubitPopulation:
    """Each individual is a vector of angles; P(bit = 1) = sin^2(theta).

    Main version: all individuals turn towards the best solution found so far, so
    they share one set of probabilities and act as several draws from it.
    own_best=True: each turns towards the best solution IT found, and towards the
                   overall best only every third generation.
    adaptive=True: the turn starts large (explore) and shrinks (settle).
    """

    def __init__(self, n_bits, population_size=4, seed=42, generations=10,
                 own_best=False, adaptive=False, margin=0.1 * math.pi):
        self.rng = np.random.default_rng(seed)
        self.theta = np.full((population_size, n_bits), math.pi / 4)
        self.own_best, self.adaptive = own_best, adaptive
        self.generations, self.generation = generations, 0
        self.own_bits = [None] * population_size
        self.own_scores = np.full(population_size, -np.inf)
        # The margin keeps every bit able to flip, which limits early collapse.
        self.low, self.high = margin, math.pi / 2 - margin

    def observe(self, seen=()):
        """Draw one bit string per individual, avoiding strings already trained."""
        batch = []
        for angles in self.theta:
            for _ in range(200):
                bits = (self.rng.random(len(angles)) < np.sin(angles) ** 2).astype(int).tolist()
                if tuple(bits) not in seen and bits not in batch:
                    break
            batch.append(bits)
        return batch

    def step(self):
        """Turn in radians for this generation: 0.08 pi down to 0.02 pi, or 0.05 pi."""
        if not self.adaptive:
            return 0.05 * math.pi
        progress = min(1.0, self.generation / max(1, self.generations - 1))
        return (0.08 - 0.06 * progress) * math.pi

    def learn(self, batch, scores, best_bits):
        """Rotation gate. batch[i] and scores[i] belong to individual i."""
        for i, (bits, score) in enumerate(zip(batch, scores)):
            if score > self.own_scores[i]:
                self.own_bits[i], self.own_scores[i] = bits, score
        together = not self.own_best or self.generation % 3 == 2
        targets = np.array([best_bits] * len(batch) if together else self.own_bits)
        direction = np.where(targets == 1, 1.0, -1.0)
        self.theta = np.clip(self.theta + self.step() * direction, self.low, self.high)
        self.generation += 1
