"""Optional local preview of one self-contained HTML file. No directory listing."""
import argparse
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


class Hotel(BaseHTTPRequestHandler):
    def do_HEAD(self):
        if urlsplit(self.path).path not in ('/', '/index.html', '/AspenSquare.html'):
            self.send_error(404)
            return False
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(self.server.content)))
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        return True

    def do_GET(self):
        if self.do_HEAD():
            self.wfile.write(self.server.content)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('page', nargs='?', type=Path, default=Path(__file__).with_name('AspenSquare.html'))
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--lan', action='store_true', help='let phones on your trusted network open this page')
    args = parser.parse_args()
    html = args.page.read_bytes()
    host = '0.0.0.0' if args.lan else '127.0.0.1'
    with ThreadingHTTPServer((host, args.port), Hotel) as server:
        server.content = html
        port = server.server_port
        print(f'On this computer open http://127.0.0.1:{port}/', flush=True)
        if args.lan:
            # Detect the outgoing interface without sending a packet.
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
                    route.connect(('192.0.2.1', 80))
                    addr = route.getsockname()[0]
            except OSError:
                addr = '<computer LAN address>'
            print(f'On the same Wi-Fi open http://{addr}:{port}/', flush=True)
        print('Press Ctrl+C to stop.', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
