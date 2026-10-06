import unittest
from concurrent.futures import ThreadPoolExecutor

import torch

from lab import Experiment
from network import NeuralNetwork


class LabTests(unittest.TestCase):
    def fresh(self, task='xor'):
        ex = Experiment()
        ex.load(task)
        return ex

    def test_xor_learns_and_tests_are_unseen(self):
        ex = self.fresh()
        before = [p[:] for p in ex.tests]
        ex.train(2, 8, 'tanh', 0.03, 800)
        self.assertGreater(ex.model.evaluate(ex.points)[1], .95)
        self.assertEqual(ex.tests, before)
        self.assertFalse(set(map(tuple, ex.points)) & set(map(tuple, ex.tests)))
        self.assertGreaterEqual(ex.test(), .8)
        self.assertEqual(len(ex.results), 20)

    def test_free_data_never_claim_accuracy(self):
        ex = self.fresh('free')
        ex.add_point(-.7, -.5, 0)
        ex.add_point(.7, .5, 1)
        ex.train(1, 4, 'tanh', .03, 20)
        self.assertIsNone(ex.test())
        self.assertTrue(all(p['correct'] is None for p in ex.results))

    def test_sessions_and_data_changes_are_isolated(self):
        a, b = self.fresh(), self.fresh()
        a.train(1, 4, 'tanh', .03, 10)
        self.assertIsNone(b.model)
        a.add_point(.1, .2, 0)
        self.assertIsNone(a.model)
        self.assertEqual(len(b.points), 36)
        a.undo()
        self.assertEqual(a.points, b.points)

    def test_continue_restart_and_architecture_change(self):
        ex = self.fresh()
        ex.train(1, 4, 'tanh', .03, 10)
        first = ex.model
        ex.train(1, 4, 'tanh', .03, 10)
        self.assertIs(ex.model, first)
        self.assertEqual(ex.epochs, 20)
        ex.train(0, 1, 'tanh', .03, 10)
        self.assertIsNot(ex.model, first)
        self.assertEqual(ex.epochs, 10)
        ex.train(0, 1, 'tanh', .03, 10, restart=True)
        self.assertEqual(ex.epochs, 10)

    def test_corruption_keeps_hidden_truth_and_undo(self):
        ex = self.fresh()
        original, tests = [p[:] for p in ex.points], [p[:] for p in ex.tests]
        for kind in ('flip', 'remove', 'imbalance', 'outliers'):
            ex.corrupt(kind)
            self.assertEqual(ex.tests, tests)
            ex.undo()
            self.assertEqual(ex.points, original)

    def test_validation_and_limits(self):
        ex = self.fresh('free')
        with self.assertRaises(ValueError):
            ex.train(1, 4, 'tanh', .03, 10)
        with self.assertRaises(ValueError):
            ex.add_point(float('nan'), 0, 1)
        ex.points = [[0, 0, 0]] * 500
        with self.assertRaises(ValueError):
            ex.add_point(0, 0, 1)

    def test_concurrent_initialization_is_reproducible(self):
        def build(_):
            return NeuralNetwork(2, 8, 'tanh').state_dict()
        with ThreadPoolExecutor(max_workers=4) as executor:
            states = list(executor.map(build, range(8)))
        for state in states[1:]:
            self.assertTrue(all(torch.equal(states[0][k], state[k]) for k in state))

    def test_testing_does_not_change_weights(self):
        ex = self.fresh()
        ex.train(1, 4, 'tanh', .03, 10)
        before = {k: v.clone() for k, v in ex.model.state_dict().items()}
        ex.test()
        self.assertTrue(all(torch.equal(v, ex.model.state_dict()[k]) for k, v in before.items()))


if __name__ == '__main__':
    unittest.main()
