import unittest
from concurrent.futures import ThreadPoolExecutor
import torch
import backend
from session_backend import SessionBackend, SessionNetwork, process_request

POINTS = [[-.8, -.8, 1], [-.8, .8, 0], [.8, -.8, 0], [.8, .8, 1]]
PAYLOAD = {'points': POINTS, 'config': {'layers': 2, 'units': 8, 'activation': 'tanh', 'epochs': 20}}

class SessionBackendTests(unittest.TestCase):
    def test_original_training_code_is_used(self):
        session = SessionBackend()
        for name in ('train', 'predict', 'test_model'):
            self.assertIs(session.operations[name].__code__, getattr(backend, name).__code__)

    def test_independent_visitors_and_reset(self):
        a, b = SessionBackend(), SessionBackend()
        a.dispatch('train', PAYLOAD)
        self.assertEqual(len(a.models), 1)
        self.assertFalse(b.models)
        with self.assertRaises(ValueError):
            b.dispatch('predict', {'x': 0, 'y': 0})
        a.dispatch('reset', {})
        self.assertFalse(a.models)

    def test_training_continues_and_reset_flag_restarts(self):
        session = SessionBackend()
        self.assertEqual(session.dispatch('train', PAYLOAD)['epoch'], 20)
        self.assertEqual(session.dispatch('train', dict(PAYLOAD, client_id='different'))['epoch'], 40)
        self.assertEqual(session.dispatch('train', dict(PAYLOAD, reset=True))['epoch'], 20)
        self.assertEqual(len(session.models), 1)

    def test_xor_and_unlabelled_tests(self):
        session = SessionBackend()
        result = session.dispatch('train', dict(PAYLOAD, config={**PAYLOAD['config'], 'epochs': 800}))
        self.assertEqual(result['accuracy'], 1)
        self.assertEqual(session.dispatch('test', {'points': POINTS})['accuracy'], 1)
        free = session.dispatch('test', {'points': [[.3, -.5, None]], 'unlabeled': True})
        self.assertIsNone(free['accuracy'])
        self.assertIsNone(free['results'][0]['correct'])

    def test_errors_return_to_original_frontend(self):
        response = process_request(SessionBackend(), {'id': 'request-1', 'operation': 'train', 'payload': {'points': []}})
        self.assertEqual(response['id'], 'request-1')
        self.assertFalse(response['ok'])
        self.assertIn('roten', response['data']['error'])
        for operation, payload in [('invalid', {}), ('train', {'x': float('nan')}), ('train', [])]:
            with self.assertRaises(ValueError):
                SessionBackend().dispatch(operation, payload)

    def test_initialization_remains_reproducible_across_visitors(self):
        def build(_):
            return SessionNetwork(2, 8, 'tanh').state_dict()
        with ThreadPoolExecutor(max_workers=4) as executor:
            states = list(executor.map(build, range(8)))
        self.assertTrue(all(torch.equal(states[0][k], state[k]) for state in states[1:] for k in state))

if __name__ == '__main__':
    unittest.main()
