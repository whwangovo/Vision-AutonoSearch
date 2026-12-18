"""Run a tool environment as an HTTP service, and connect to one.

RL rollouts run in many Ray workers, so the environment usually lives in its own process:

    python -m vision_autonosearch.env.http --env mypkg.tools:build --port 18997   # serve
    HTTPToolEnvironment('http://tools-host:18997')                                # connect

`--env` names a zero-argument factory that returns a ToolEnvironment. The API (docs/tool_api.md):

    GET  /health                                              -> {"status": "ready"}
    POST /open     {"image": path, "work_dir": path}          -> {"id": session}
    POST /execute  {"id": session, "call": {"tool", "arguments"}} -> {"observation", "valid", "source_refs",
                                                                     "metadata", "environment_error"}
    POST /close    {"id": session}                            -> {"closed": true}

An environment failure travels as `environment_error` and is raised again as EnvironmentFailure on the
client side. A non-2xx status means the service itself failed.
"""
import argparse
from dataclasses import asdict
import importlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
import uuid

from .base import EnvironmentFailure, ToolEnvironment, ToolResult, ToolSession


class HTTPToolSession(ToolSession):
    def __init__(self, env, image, work_dir):
        self.env = env
        self.id = env._post('/open', {'image': str(image), 'work_dir': str(work_dir)}, retry=True)['id']

    def execute(self, action):
        raw = self.env._post('/execute', {'id': self.id, 'call': action})
        if raw.get('environment_error'):
            raise EnvironmentFailure(f'{action["tool"]}: {raw["environment_error"]}')
        return ToolResult(raw.get('observation', ''), bool(raw.get('valid')), tuple(raw.get('source_refs') or ()),
                          raw.get('metadata') or {})

    def text_search(self, query):
        return self.execute({'tool': 'text_search', 'arguments': {'query': query}})

    def visual_search(self, image, region):
        return self.execute({'tool': 'visual_search', 'arguments': {'image': image, 'region': region}})

    def visit(self, url, goal):
        return self.execute({'tool': 'visit', 'arguments': {'url': url, 'goal': goal}})

    def close(self):
        self.env._post('/close', {'id': self.id})


class HTTPToolEnvironment(ToolEnvironment):
    def __init__(self, url, *, timeout=180.0, max_attempts=3):
        import requests
        self.url, self.timeout, self.max_attempts = url.rstrip('/'), timeout, max_attempts
        self.http = requests.Session()
        self.http.trust_env = False

    def _post(self, path, data, retry=False):
        import requests
        error = None
        for attempt in range(self.max_attempts if retry else 1):
            try:
                response = self.http.post(self.url + path, json=data, timeout=self.timeout)
                response.raise_for_status()
                return response.json()
            except requests.ConnectTimeout as exc:  # nothing was sent, so trying again is safe
                error = exc
                time.sleep(2 ** attempt)
            except (requests.RequestException, ValueError) as exc:
                raise EnvironmentFailure(f'{path}: {type(exc).__name__}: {exc}') from exc
        raise EnvironmentFailure(f'{path}: {error}')

    def open(self, image, work_dir):
        return HTTPToolSession(self, image, work_dir)


def make_handler(env):
    sessions, lock = {}, threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, value):
            body = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(200, {'status': 'ready'}) if self.path == '/health' else self._send(404, {})

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
            try:
                if self.path == '/open':
                    sid = uuid.uuid4().hex
                    session = env.open(data['image'], data['work_dir'])
                    with lock:
                        sessions[sid] = session
                    return self._send(200, {'id': sid})
                with lock:
                    session = sessions.get(data.get('id'))
                if session is None:
                    return self._send(404, {'error': 'unknown session'})
                if self.path == '/execute':
                    try:
                        return self._send(200, asdict(session.execute(data['call'])))
                    except EnvironmentFailure as exc:
                        return self._send(200, {'environment_error': str(exc)})
                if self.path == '/close':
                    with lock:
                        sessions.pop(data['id'], None)
                    session.close()
                    return self._send(200, {'closed': True})
                return self._send(404, {})
            except Exception as exc:  # a bug or a dead backend: the client treats 5xx as an environment failure
                return self._send(500, {'error': f'{type(exc).__name__}: {exc}'})

        def log_message(self, *args):
            pass

    return Handler


def serve(env, host='0.0.0.0', port=18997):
    ThreadingHTTPServer((host, port), make_handler(env)).serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--env', required=True, help='module:factory returning a ToolEnvironment')
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=18997)
    args = parser.parse_args()
    module, name = args.env.split(':')
    serve(getattr(importlib.import_module(module), name)(), args.host, args.port)


if __name__ == '__main__':
    main()
