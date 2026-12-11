#!/usr/bin/env python3
"""Serve the dashboard on localhost and print the link in the terminal.

Run:   python serve_dashboard.py            (default port 8000)
       python serve_dashboard.py --port 8080
Stop with Ctrl+C.  Needs no extra packages (Python standard library only).
"""
import argparse
import functools
import http.server
import os
import socketserver
import threading
import webbrowser

HERE = os.path.dirname(os.path.abspath(__file__))


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):       # keep the terminal clean
        pass

    def end_headers(self):              # always send fresh files, never an old cached copy
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")
    args = ap.parse_args()

    if not os.path.exists(os.path.join(HERE, "dashboard.html")):
        print("dashboard.html not found in", HERE)
        return
    if not os.path.isdir(os.path.join(HERE, "results")):
        print("Note: no 'results' folder yet, so the figures tab will be empty. Run satellite_opt.py first.")

    handler = functools.partial(QuietHandler, directory=HERE)
    server = None
    for port in range(args.port, args.port + 20):       # if the port is busy, try the next one
        try:
            server = socketserver.ThreadingTCPServer(("127.0.0.1", port), handler)
            break
        except OSError:
            continue
    if server is None:
        print("Could not find a free port near", args.port)
        return

    url = "http://localhost:%d/dashboard.html" % port
    print("=" * 60)
    print(" Dashboard running at:  " + url)
    print(" (Ctrl+click the link, or it opens automatically)")
    print(" Press Ctrl+C to stop the server.")
    print("=" * 60)
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
