import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class AppTests(unittest.TestCase):
    def app(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'), default_timeout=60)
        app.run()
        self.assertFalse(app.exception)
        return app

    def button(self, app, label):
        return next(b for b in app.button if b.label == label)

    def test_train_test_and_reset(self):
        app = self.app()
        self.button(app, '▶ TRAIN AI').click().run()
        self.assertFalse(app.exception)
        self.assertGreater(app.session_state['experiment'].epochs, 0)
        self.button(app, '20 FARBLOSE PUNKTE TESTEN').click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state['experiment'].results), 20)
        self.button(app, 'Nächster Besucher · Zurücksetzen').click().run()
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state['experiment'].model)

    def test_empty_task_shows_validation(self):
        app = self.app()
        next(s for s in app.selectbox if s.label == 'Aufgabe').select('Frei').run()
        self.button(app, '▶ TRAIN AI').click().run()
        self.assertFalse(app.exception)
        self.assertTrue(app.error)


if __name__ == '__main__':
    unittest.main()
