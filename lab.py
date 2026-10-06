"""Session-local experiment state; no shared model cache or HTTP server."""
from dataclasses import dataclass, field
import math
import random

import torch

from network import NeuralNetwork

TASKS = {'Gerade': 'linear', 'XOR': 'xor', 'Kreise': 'circle', 'Frei': 'free'}
MAX_POINTS = 500


def label_for(task, x, y):
    if task == 'linear':
        return int(x + 0.35 * y > 0)
    if task == 'xor':
        return int((x > 0) == (y > 0))
    if task == 'circle':
        return int(math.hypot(x, y) > 0.52)
    return None


@dataclass
class Experiment:
    task: str = 'xor'
    points: list = field(default_factory=list)
    tests: list = field(default_factory=list)
    model: NeuralNetwork | None = None
    signature: tuple | None = None
    epochs: int = 0
    history: list = field(default_factory=list)
    results: list = field(default_factory=list)
    undo_stack: list = field(default_factory=list)
    revision: int = 0
    last_event: str = ''
    selected: tuple = (0.0, 0.0)

    def reset_model(self):
        self.model = None
        self.signature = None
        self.epochs = 0
        self.history = []
        self.results = []

    def load(self, task):
        self.task = task
        rng = random.Random(42)
        self.points = []
        if task != 'free':
            for _ in range(36):
                x, y = rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9)
                label = label_for(task, x, y)
                self.points.append([max(-0.96, min(0.96, x + rng.uniform(-0.04, 0.04))),
                                    max(-0.96, min(0.96, y + rng.uniform(-0.04, 0.04))), label])
        self.tests = [[x, y, label_for(task, x, y)]
                      for x, y in ((rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9)) for _ in range(20))]
        self.undo_stack = []
        self.selected = (0.0, 0.0)
        self.reset_model()
        self.revision += 1

    def change_points(self, points):
        self.undo_stack.append([p[:] for p in self.points])
        self.undo_stack = self.undo_stack[-30:]
        self.points = points[:MAX_POINTS]
        self.reset_model()
        self.revision += 1

    def add_point(self, x, y, label):
        if not all(math.isfinite(v) and -1 <= v <= 1 for v in (x, y)) or label not in (0, 1):
            raise ValueError('Ungültiger Punkt.')
        if len(self.points) >= MAX_POINTS:
            raise ValueError('Maximal 500 Trainingspunkte.')
        self.change_points(self.points + [[x, y, label]])

    def undo(self):
        if self.undo_stack:
            self.points = self.undo_stack.pop()
            self.reset_model()
            self.revision += 1

    def corrupt(self, kind):
        rng = random.Random(self.revision + 17)
        pts = [p[:] for p in self.points]
        if kind == 'flip':
            pts = [[x, y, 1 - label] for x, y, label in pts]
        elif kind == 'remove':
            pts = rng.sample(pts, len(pts) // 2)
        elif kind == 'imbalance':
            blue = [p for p in pts if p[2] == 0]
            red = [p for p in pts if p[2] == 1]
            pts = red + blue[:max(1, len(blue) // 5)]
        elif kind == 'outliers':
            for _ in range(min(8, MAX_POINTS - len(pts))):
                x, y = rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9)
                truth = label_for(self.task, x, y)
                pts.append([x, y, 1 - truth if truth is not None else rng.randrange(2)])
        self.change_points(pts)

    def train(self, layers, units, activation, learning_rate, epochs, restart=False, progress=None):
        if len({p[2] for p in self.points}) != 2:
            raise ValueError('Setze mindestens einen roten und einen blauen Trainingspunkt.')
        if not (0 <= layers <= 3 and 1 <= units <= 32 and activation in ('relu', 'tanh')
                and 0.0001 <= learning_rate <= 1 and 1 <= epochs <= 1000):
            raise ValueError('Ungültige Trainingseinstellungen.')
        signature = (layers, units, activation)
        if restart or self.model is None or self.signature != signature:
            self.reset_model()
            self.model = NeuralNetwork(*signature)
            self.signature = signature
        self.results = []
        for step in range(1, epochs + 1):
            self.model.train_epoch(self.points, learning_rate)
            if step % max(1, epochs // 40) == 0 or step == epochs:
                loss, accuracy = self.model.evaluate(self.points)
                self.history.append({'Epoche': self.epochs + step, 'Loss': loss, 'Richtig': accuracy})
                if progress:
                    progress(step / epochs)
        self.epochs += epochs
        self.history = self.history[-2000:]

    def test(self):
        if self.model is None:
            raise ValueError('Trainiere zuerst die KI.')
        with torch.inference_mode():
            values = torch.tensor([[x, y] for x, y, _ in self.tests], dtype=torch.float32)
            probabilities = torch.sigmoid(self.model(values)).flatten().tolist()
        self.results = [{'x': x, 'y': y, 'actual': label, 'predicted': int(p >= 0.5),
                         'confidence': max(p, 1 - p),
                         'correct': None if label is None else int(p >= 0.5) == label}
                        for (x, y, label), p in zip(self.tests, probabilities)]
        return self.test_accuracy

    @property
    def test_accuracy(self):
        if not self.results or any(p['actual'] is None for p in self.results):
            return None
        return sum(p['correct'] for p in self.results) / len(self.results)
