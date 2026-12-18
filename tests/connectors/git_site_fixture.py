"""A loopback Git origin and a static host with exactly one working file URL."""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

FILE = "/en-us/docs/guide/install.htm"
HTML = b'<main><h1 id="compiled-42">Installation</h1><p>Rendered xenolith instructions</p></main>'
AUTH = "Basic " + base64.b64encode(b"bot:fixture-password").decode()


@contextmanager
def published_site(repository: Path) -> Generator[str]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == FILE:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(HTML)
            elif self.path.startswith("/site/"):
                self.git()
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            self.git()

        def git(self) -> None:
            if self.headers.get("Authorization") != AUTH:
                self.send_response(401)
                self.send_header("WWW-Authenticate", 'Basic realm="test"')
                self.end_headers()
                return
            url = urlsplit(self.path)
            length = self.headers.get("Content-Length", "0")
            result = subprocess.run(  # noqa: S603 - local Git CGI fixture
                [shutil.which("git") or "git", "http-backend"],
                input=self.rfile.read(int(length)),
                env={
                    **os.environ,
                    "GIT_PROJECT_ROOT": str(repository.parent),
                    "GIT_HTTP_EXPORT_ALL": "1",
                    "REQUEST_METHOD": self.command,
                    "PATH_INFO": url.path,
                    "QUERY_STRING": url.query,
                    "CONTENT_TYPE": self.headers.get("Content-Type", ""),
                    "CONTENT_LENGTH": length,
                    "HTTP_GIT_PROTOCOL": self.headers.get("Git-Protocol", ""),
                },
                capture_output=True,
                check=True,
            )
            self.send_response(200)
            self.flush_headers()
            self.wfile.write(result.stdout)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()
