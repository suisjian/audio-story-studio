import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from app.config import DEFAULT_SETTINGS
from app.llm import chat


class _Handler(BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get('Content-Length', 0))
        body = json.loads(self.rfile.read(n).decode('utf-8'))
        _Handler.seen.append(body)
        if 'response_format' in body:
            data = json.dumps({'error': {'message': 'response_format not supported'}}).encode()
            self.send_response(400)
        else:
            data = json.dumps({'choices': [{'message': {'content': '{"ok":true}'}}]}).encode()
            self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class LocalProviderTests(unittest.TestCase):
    def test_local_chat_falls_back_without_json_mode(self):
        srv = ThreadingHTTPServer(('127.0.0.1', 0), _Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            s = dict(DEFAULT_SETTINGS)
            s['local_llm_base_url'] = 'http://127.0.0.1:%d/v1' % srv.server_address[1]
            s['local_llm_model'] = 'mock-local'
            out = chat(s, [{'role': 'user', 'content': 'hi'}], provider='local', json_mode=True, max_tokens=32)
            self.assertEqual(out, '{"ok":true}')
            self.assertEqual(len(_Handler.seen), 2)
            self.assertIn('response_format', _Handler.seen[0])
            self.assertNotIn('response_format', _Handler.seen[1])
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == '__main__':
    unittest.main()
