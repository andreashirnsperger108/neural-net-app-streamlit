"""TRAIN ME: an interactive PyTorch neural-network exhibit.

The module provides three responsibilities in one small, inspectable file:

* a configurable PyTorch binary classifier;
* an in-memory model store for independent browser sessions; and
* a lightweight HTTP server that serves the UI and JSON API.

The browser handles input and visualization. Model construction, training,
inference, objective testing, and activation inspection run in Python with
PyTorch. Start the exhibit with ``python app.py`` and open
http://127.0.0.1:8000.
"""

from __future__ import annotations

import argparse
import json
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
MAX_POINTS = 500
MAX_EPOCHS = 1000


torch.set_num_threads(1)


class NeuralNetwork(nn.Module):
    """A small, configurable multilayer perceptron for binary classification.

    The network accepts two-dimensional points and emits one logit. Hidden
    layers use either ReLU or Tanh. BCEWithLogitsLoss and Adam are intentionally
    kept close to the model so the exhibit's training loop stays easy to read.
    """

    def __init__(self, hidden_layers: int, hidden_units: int, activation: str, seed: int = 7):
        super().__init__()
        torch.manual_seed(seed)
        dims = [2] + [hidden_units] * hidden_layers + [1]
        layers: list[nn.Module] = []
        activation_type: type[nn.Module] = nn.Tanh if activation == "tanh" else nn.ReLU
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


MODELS: dict[str, tuple[tuple[Any, ...], NeuralNetwork, int]] = {}
MODEL_LOCK = threading.Lock()


def validate_payload(payload: dict[str, Any]) -> tuple[list[list[float]], list[list[float]], dict[str, Any]]:
    """Validate and clamp all user-controlled training request values."""
    config = payload.get("config", {})
    parsed = {
        "layers": max(0, min(3, int(config.get("layers", 2)))),
        "units": max(1, min(32, int(config.get("units", 8)))),
        "activation": "tanh" if config.get("activation") == "tanh" else "relu",
        "learning_rate": max(0.0001, min(1.0, float(config.get("learning_rate", 0.03)))),
        "epochs": max(1, min(MAX_EPOCHS, int(config.get("epochs", 100)))),
    }

    def parse_points(values: Any) -> list[list[float]]:
        result = []
        for point in (values if isinstance(values, list) else [])[:MAX_POINTS]:
            if not isinstance(point, list) or len(point) != 3:
                continue
            x, y, label = float(point[0]), float(point[1]), int(point[2])
            result.append([max(-1.0, min(1.0, x)), max(-1.0, min(1.0, y)), 1 if label else 0])
        return result

    return parse_points(payload.get("points")), parse_points(payload.get("test_points")), parsed


def train(payload: dict[str, Any]) -> dict[str, Any]:
    """Create or continue a session model and return visualization data."""
    points, test_points, config = validate_payload(payload)
    if len(points) < 2 or len({p[2] for p in points}) < 2:
        raise ValueError("Setze mindestens einen roten und einen blauen Trainingspunkt.")

    client_id = str(payload.get("client_id", "default"))[:80]
    signature = (config["layers"], config["units"], config["activation"])
    with MODEL_LOCK:
        stored = MODELS.get(client_id)
        should_reset = bool(payload.get("reset")) or stored is None or stored[0] != signature
        if should_reset:
            model = NeuralNetwork(*signature)
            completed_epochs = 0
        else:
            _, model, completed_epochs = stored

        history = []
        sample_every = max(1, config["epochs"] // 40)
        for step in range(1, config["epochs"] + 1):
            loss, accuracy = model.train_epoch(points, config["learning_rate"])
            if step == 1 or step == config["epochs"] or step % sample_every == 0:
                history.append({
                    "epoch": completed_epochs + step,
                    "loss": round(loss, 5),
                    "accuracy": round(accuracy, 4),
                })
        completed_epochs += config["epochs"]
        MODELS[client_id] = (signature, model, completed_epochs)
        test_loss, test_accuracy = model.evaluate(test_points)
        return {
            "epoch": completed_epochs,
            "loss": history[-1]["loss"],
            "accuracy": history[-1]["accuracy"],
            "test_loss": round(test_loss, 5) if test_points else None,
            "test_accuracy": round(test_accuracy, 4) if test_points else None,
            "history": history,
            "grid": model.decision_grid(),
            "grid_size": 45,
            "parameters": model.parameter_count,
            "inspection": model.inspect_point(0.0, 0.0),
        }


def predict(payload: dict[str, Any]) -> dict[str, Any]:
    """Classify one visitor-selected point without changing the model."""
    client_id = str(payload.get("client_id", "default"))[:80]
    x = max(-1.0, min(1.0, float(payload.get("x", 0.0))))
    y = max(-1.0, min(1.0, float(payload.get("y", 0.0))))
    with MODEL_LOCK:
        stored = MODELS.get(client_id)
        if stored is None:
            raise ValueError("Trainiere zuerst die KI.")
        model = stored[1]
        inspection = model.inspect_point(x, y)
        probability = inspection["activations"][-1][0]
    label = 1 if probability >= 0.5 else 0
    confidence = probability if label else 1.0 - probability
    return {"label": label, "probability_red": round(probability, 4), "confidence": round(confidence, 4), **inspection}


def test_model(payload: dict[str, Any]) -> dict[str, Any]:
    """Classify an unseen batch without updating model parameters.

    Preset tasks include ground-truth labels and therefore return accuracy.
    Free-form tasks are intentionally unlabelled and only return predictions.
    """
    client_id = str(payload.get("client_id", "default"))[:80]
    unlabeled = bool(payload.get("unlabeled"))
    if unlabeled:
        points = []
        for point in payload.get("points", [])[:MAX_POINTS]:
            if isinstance(point, list) and len(point) >= 2:
                points.append([max(-1.0, min(1.0, float(point[0]))),
                               max(-1.0, min(1.0, float(point[1]))), None])
    else:
        points, _, _ = validate_payload({"points": payload.get("points", []), "config": {}})
    if not points:
        raise ValueError("Es wurden keine Testpunkte übergeben.")
    with MODEL_LOCK:
        stored = MODELS.get(client_id)
        if stored is None:
            raise ValueError("Trainiere zuerst die KI.")
        model = stored[1]
        inputs = torch.tensor([[point[0], point[1]] for point in points], dtype=torch.float32)
        model.eval()
        with torch.inference_mode():
            probabilities = torch.sigmoid(model(inputs)).flatten().tolist()
    results = []
    correct_count = 0
    shared_weights: list[list[list[float]]] | None = None
    for point, probability in zip(points, probabilities):
        predicted = 1 if probability >= 0.5 else 0
        correct = None if unlabeled else predicted == point[2]
        correct_count += int(bool(correct))
        confidence = probability if predicted else 1.0 - probability
        inspection = model.inspect_point(point[0], point[1])
        if shared_weights is None:
            shared_weights = inspection["weights"]
        results.append({"x": point[0], "y": point[1], "actual": point[2], "predicted": predicted,
                        "confidence": round(confidence, 4), "correct": correct,
                        "activations": inspection["activations"]})
    return {"results": results, "accuracy": None if unlabeled else round(correct_count / len(results), 4),
            "correct": correct_count, "total": len(results), "weights": shared_weights}


class Handler(BaseHTTPRequestHandler):
    """Serve static UI files and the small JSON API used by the exhibit."""
    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        filename = "index.html" if path == "/" else path.lstrip("/")
        target = (WEB / filename).resolve()
        if WEB.resolve() not in target.parents or not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        content_types = {".html": "text/html", ".css": "text/css", ".js": "text/javascript"}
        body = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{content_types.get(target.suffix, 'application/octet-stream')}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        if self.path not in {"/api/train", "/api/predict", "/api/test"}:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size > 200_000:
                raise ValueError("Zu viele Daten.")
            payload = json.loads(self.rfile.read(size))
            if self.path == "/api/train":
                response = train(payload)
            elif self.path == "/api/predict":
                response = predict(payload)
            else:
                response = test_model(payload)
            status = HTTPStatus.OK
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            response, status = {"error": str(exc)}, HTTPStatus.BAD_REQUEST
        body = json.dumps(response).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, message: str, *args: Any) -> None:
        print(f"[{self.log_date_time_string()}] {message % args}")


def main() -> None:
    """Parse command-line options and run the threaded local HTTP server."""
    parser = argparse.ArgumentParser(description="Interactive neural-network exhibit")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    url = f"http://{args.host}:{args.port}"
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"TRAIN ME läuft auf {url} – Beenden mit Strg+C")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStation beendet.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
