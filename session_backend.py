"""Use the original Python app's functions with a session-local model store.

backend.py is an unchanged copy of the original app.py. Rebinding its three
API functions changes only their model store and lock, not their code. The
original HTTP server is never started; Streamlit transports requests instead.
"""
import json
import threading
from types import FunctionType

import torch

import backend

_INITIALIZATION_LOCK = threading.Lock()


class SessionNetwork(backend.NeuralNetwork):
    """Keep original initialization reproducible for simultaneous visitors."""
    def __init__(self, *args, **kwargs):
        with _INITIALIZATION_LOCK, torch.random.fork_rng(devices=[]):
            super().__init__(*args, **kwargs)


class SessionBackend:
    def __init__(self):
        self.models = {}
        self.lock = threading.RLock()
        namespace = dict(vars(backend), MODELS=self.models, MODEL_LOCK=self.lock,
                         NeuralNetwork=SessionNetwork)
        self.operations = {name: FunctionType(getattr(backend, name).__code__, namespace, name)
                           for name in ('train', 'predict', 'test_model')}

    def dispatch(self, operation, payload):
        if operation not in ('train', 'predict', 'test', 'reset'):
            raise ValueError('Unbekannte Aktion.')
        if not isinstance(payload, dict):
            raise ValueError('Ungültige Anfrage.')
        try:
            size = len(json.dumps(payload, allow_nan=False).encode('utf-8'))
        except (ValueError, TypeError) as exc:
            raise ValueError('Die Eingaben müssen endliche Zahlen enthalten.') from exc
        if size > 200_000:
            raise ValueError('Zu viele Daten.')
        if operation == 'reset':
            with self.lock:
                self.models.clear()
            return {'reset': True}
        # Browser identifiers cannot create additional models within a session.
        payload = dict(payload, client_id='visitor')
        return self.operations['test_model' if operation == 'test' else operation](payload)


def process_request(session, request):
    """Return the original API's JSON data, correlated with one browser request."""
    request_id = request.get('id') if isinstance(request, dict) else None
    if not isinstance(request_id, str) or not request_id or len(request_id) > 100:
        return {'id': request_id, 'ok': False, 'data': {'error': 'Ungültige Anfrage-ID.'}}
    try:
        data = session.dispatch(request.get('operation'), request.get('payload', {}))
        return {'id': request_id, 'ok': True, 'data': data}
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        return {'id': request_id, 'ok': False, 'data': {'error': str(exc)}}
