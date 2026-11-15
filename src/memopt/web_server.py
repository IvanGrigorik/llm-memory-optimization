"""Read-only HTTP API and bundled run viewer; no external dependencies."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .viewer import RunLibrary


def make_server(runs, host='127.0.0.1', port=8765):
    library = RunLibrary(runs)
    assets = Path(__file__).with_name('web')

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            try:
                if url.path == '/api/runs':
                    data, mime = json.dumps(library.index()).encode(), 'application/json'
                elif url.path == '/api/run':
                    data, mime = json.dumps(library.detail(query['id'][0])).encode(), 'application/json'
                elif url.path == '/api/file':
                    path = library.file(query['id'][0], query['path'][0])
                    data, mime = path.read_bytes(), 'text/plain; charset=utf-8'
                    if path.suffix in {'.ncu-rep', '.nsys-rep'}:
                        mime = 'application/octet-stream'
                elif url.path in {'/', '/index.html', '/app.js', '/evaluations.js', '/transcript.js', '/style.css'}:
                    name = 'index.html' if url.path == '/' else url.path[1:]
                    data = (assets / name).read_bytes()
                    mime = {'.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css'}[Path(name).suffix] + '; charset=utf-8'
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header('Content-Type', mime)
                self.send_header('Content-Length', str(len(data)))
                self.send_header('Cache-Control', 'no-store')
                self.send_header('X-Content-Type-Options', 'nosniff')
                self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; object-src 'none'; frame-ancestors 'none'")
                self.end_headers()
                self.wfile.write(data)
            except (KeyError, ValueError):
                self.send_error(400, 'Invalid request or artifact path')
            except (OSError, UnicodeError):
                self.send_error(404, 'Run or artifact unavailable; refresh to try again')

    return ThreadingHTTPServer((host, port), Handler)


def serve(runs, host='127.0.0.1', port=8765):
    with make_server(runs, host, port) as server:
        print(f'Memopt run explorer: http://{host}:{server.server_port}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
