"""PyTorch classifier adapted from TRAIN ME Python Edition."""
from __future__ import annotations
from typing import Any
import threading
import torch
from torch import nn

torch.set_num_threads(1)
_INIT_LOCK = threading.Lock()

class NeuralNetwork(nn.Module):
    """A small, configurable multilayer perceptron for binary classification.

    The network accepts two-dimensional points and emits one logit. Hidden
    layers use either ReLU or Tanh. BCEWithLogitsLoss and Adam are intentionally
    kept close to the model so the exhibit's training loop stays easy to read.
    """

    def __init__(self, hidden_layers: int, hidden_units: int, activation: str, seed: int = 7):
        super().__init__()
        dims = [2] + [hidden_units] * hidden_layers + [1]
        layers: list[nn.Module] = []
        activation_type: type[nn.Module] = nn.Tanh if activation == "tanh" else nn.ReLU
        with _INIT_LOCK, torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for index, (fan_in, fan_out) in enumerate(zip(dims, dims[1:])):
                layers.append(nn.Linear(fan_in, fan_out))
                if index < len(dims) - 2:
                    layers.append(activation_type())
        self.network = nn.Sequential(*layers)
        self.loss_function = nn.BCEWithLogitsLoss()
        self.optimizer = torch.optim.Adam(self.parameters(), lr=0.03)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)

    @staticmethod
    def _tensors(points: list[list[float]]) -> tuple[torch.Tensor, torch.Tensor]:
        values = torch.tensor(points, dtype=torch.float32)
        return values[:, :2], values[:, 2:3]

    def train_epoch(self, points: list[list[float]], learning_rate: float) -> tuple[float, float]:
        """Run one full-batch optimization step and return loss and accuracy."""
        inputs, targets = self._tensors(points)
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate
        self.train()
        self.optimizer.zero_grad()
        logits = self(inputs)
        loss = self.loss_function(logits, targets)
        loss.backward()
        self.optimizer.step()
        accuracy = ((logits.detach() >= 0) == targets.bool()).float().mean().item()
        return loss.item(), accuracy

    def evaluate(self, points: list[list[float]]) -> tuple[float, float]:
        """Evaluate labelled points without changing model parameters."""
        if not points:
            return 0.0, 0.0
        inputs, targets = self._tensors(points)
        self.eval()
        with torch.inference_mode():
            logits = self(inputs)
            loss = self.loss_function(logits, targets).item()
            accuracy = ((logits >= 0) == targets.bool()).float().mean().item()
        return loss, accuracy

    def decision_grid(self, size: int = 45) -> list[float]:
        """Predict a regular grid used to paint the decision surface."""
        axis = torch.linspace(-1.0, 1.0, size)
        y_axis = torch.flip(axis, dims=[0])
        yy, xx = torch.meshgrid(y_axis, axis, indexing="ij")
        coordinates = torch.stack((xx.flatten(), yy.flatten()), dim=1)
        self.eval()
        with torch.inference_mode():
            probabilities = torch.sigmoid(self(coordinates)).flatten()
        return [round(value, 4) for value in probabilities.tolist()]

    def inspect_point(self, x: float, y: float) -> dict[str, Any]:
        """Return activations and weights for the UI's forward-pass diagram."""
        current = torch.tensor([[x, y]], dtype=torch.float32)
        activations: list[list[float]] = [[round(x, 3), round(y, 3)]]
        weights: list[list[list[float]]] = []
        modules = list(self.network)
        self.eval()
        with torch.inference_mode():
            for index, module in enumerate(modules):
                current = module(current)
                if isinstance(module, nn.Linear):
                    weights.append([[round(value, 3) for value in row] for row in module.weight.tolist()])
                    if index == len(modules) - 1:
                        current = torch.sigmoid(current)
                        activations.append([round(value, 3) for value in current[0].tolist()])
                elif isinstance(module, (nn.ReLU, nn.Tanh)):
                    activations.append([round(value, 3) for value in current[0].tolist()])
        return {"activations": activations, "weights": weights}

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
