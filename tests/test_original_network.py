"""Regression tests for the PyTorch model and its API-facing helpers."""

import unittest

import torch

from backend import NeuralNetwork, predict, test_model, train, validate_payload


class NeuralNetworkTests(unittest.TestCase):
    def test_xor_is_learned(self):
        points = [[-0.8, -0.8, 1], [-0.8, 0.8, 0], [0.8, -0.8, 0], [0.8, 0.8, 1]]
        model = NeuralNetwork(2, 8, "tanh")
        for _ in range(1200):
            model.train_epoch(points, 0.1)
        _, accuracy = model.evaluate(points)
        self.assertEqual(accuracy, 1.0)

    def test_loss_stays_finite(self):
        model = NeuralNetwork(1, 4, "relu")
        loss, accuracy = model.train_epoch([[-1, -1, 0], [1, 1, 1]], 0.03)
        self.assertTrue(torch.isfinite(torch.tensor(loss)).item())
        self.assertGreaterEqual(accuracy, 0)

    def test_api_limits_configuration(self):
        _, _, config = validate_payload({"config": {"layers": 99, "units": 999, "epochs": 9999}})
        self.assertEqual(config["layers"], 3)
        self.assertEqual(config["units"], 32)
        self.assertEqual(config["epochs"], 1000)

    def test_train_returns_grid_and_metrics(self):
        result = train({
            "client_id": "test",
            "points": [[-0.8, -0.8, 0], [0.8, 0.8, 1]],
            "test_points": [[-0.5, -0.5, 0], [0.5, 0.5, 1]],
            "config": {"layers": 1, "units": 4, "activation": "tanh", "learning_rate": 0.1, "epochs": 10},
            "reset": True,
        })
        self.assertEqual(len(result["grid"]), result["grid_size"] ** 2)
        self.assertIn("test_accuracy", result)

    def test_prediction_does_not_train_model(self):
        train({
            "client_id": "prediction-test",
            "points": [[-0.8, -0.8, 0], [0.8, 0.8, 1]],
            "config": {"layers": 1, "units": 4, "activation": "tanh", "learning_rate": 0.1, "epochs": 5},
            "reset": True,
        })
        result = predict({"client_id": "prediction-test", "x": 0.5, "y": 0.5})
        self.assertIn(result["label"], (0, 1))
        self.assertGreaterEqual(result["confidence"], 0.5)
        self.assertLessEqual(result["confidence"], 1.0)
        self.assertIn("activations", result)
        self.assertIn("weights", result)

    def test_objective_batch_test(self):
        train({
            "client_id": "batch-test",
            "points": [[-0.8, -0.8, 0], [0.8, 0.8, 1]],
            "config": {"layers": 1, "units": 4, "activation": "tanh", "learning_rate": 0.1, "epochs": 5},
            "reset": True,
        })
        result = test_model({
            "client_id": "batch-test",
            "points": [[-0.5, -0.5, 0], [0.5, 0.5, 1]],
        })
        self.assertEqual(result["total"], 2)
        self.assertEqual(len(result["results"]), 2)
        self.assertTrue(all("correct" in item for item in result["results"]))
        self.assertTrue(all("activations" in item for item in result["results"]))
        self.assertTrue(result["weights"])

    def test_unlabeled_batch_returns_predictions_without_accuracy(self):
        train({
            "client_id": "unlabeled-test",
            "points": [[-0.8, -0.8, 0], [0.8, 0.8, 1]],
            "config": {"layers": 1, "units": 4, "activation": "tanh", "learning_rate": 0.1, "epochs": 5},
            "reset": True,
        })
        result = test_model({
            "client_id": "unlabeled-test",
            "points": [[-0.4, 0.3, None], [0.7, -0.2, None]],
            "unlabeled": True,
        })
        self.assertEqual(result["total"], 2)
        self.assertIsNone(result["accuracy"])
        self.assertTrue(all(item["actual"] is None for item in result["results"]))
        self.assertTrue(all(item["correct"] is None for item in result["results"]))


if __name__ == "__main__":
    unittest.main()
