import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest

class AppTests(unittest.TestCase):
    def app(self):
        return AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'), default_timeout=60).run()

    def test_exhibit_loads_without_native_widget_rebuilds(self):
        app = self.app()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.button), 0)
        self.assertEqual(len(app.radio), 0)
        self.assertEqual(len(app.get('component_instance')), 1)
        self.assertFalse(app.session_state['python_backend'].models)

    def test_component_request_trains_once_and_returns_correlated_response(self):
        app = self.app()
        app.session_state['train_me_lab'] = {'id': 'one-request', 'operation': 'train', 'payload': {
            'points': [[-.8, -.8, 0], [.8, .8, 1]], 'config': {'epochs': 10}}}
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state['api_response']['id'], 'one-request')
        self.assertTrue(app.session_state['api_response']['ok'])
        self.assertEqual(app.session_state['api_response']['data']['epoch'], 10)
        app.run()
        self.assertEqual(app.session_state['python_backend'].models['visitor'][2], 10)

if __name__ == '__main__':
    unittest.main()
