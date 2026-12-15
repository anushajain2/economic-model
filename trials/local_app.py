"""A tiny web page server for this computer only, used to review samples and grade outputs."""

import secrets
from collections.abc import Callable, Mapping
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs

HOST = "127.0.0.1"
LARGEST_FORM = 100_000  # bytes
Form = Mapping[str, str]

_PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>{title}</title>
<style>
body {{ font: 16px/1.5 system-ui, sans-serif }}
body {{ max-width: 60rem; margin: 2rem auto; padding: 0 1rem }}
pre {{ white-space: pre-wrap; background: #f4f4f2; padding: 1rem; overflow-wrap: anywhere }}
fieldset {{ margin: 1rem 0 }} label {{ display: block; margin: .3rem 0 }}
button {{ font: inherit; padding: .4rem 1rem; margin-right: .5rem }}
</style><h1>{title}</h1>{body}</html>"""


def page(title: str, body: str) -> str:
    """body is HTML that has been escaped already."""
    return _PAGE.format(title=escape(title), body=body)


def files(heading: str, contents: Mapping[str, str]) -> str:
    """Files as plain text. Nothing in them runs."""
    parts = [f"<h3>{escape(name)}</h3><pre>{escape(text)}</pre>" for name, text in contents.items()]
    return f"<h2>{escape(heading)}</h2>" + ("".join(parts) or "<p>None.</p>")


def form(body: str, token: str) -> str:
    return f'<form method="post"><input type="hidden" name="token" value="{token}">{body}</form>'


def serve(
    show: Callable[[str], str], save: Callable[[Form], str], port: int
) -> tuple[HTTPServer, str]:
    """A server for one page. show(token) gives the page; save(form) returns a problem or "".

    Only requests addressed to this computer are answered, and forms must carry this run's token,
    so other websites open in the same browser can't send anything.
    """
    token = secrets.token_urlsafe()

    class Handler(BaseHTTPRequestHandler):
        def _is_ours(self) -> bool:
            own = {f"{name}:{server.server_port}" for name in (HOST, "localhost")}
            return self.headers.get("Host") in own

        def _send(self, status: int, text: str, place: str | None = None) -> None:
            data = text.encode()
            self.send_response(status)
            if place:
                self.send_header("Location", place)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Content-Security-Policy", "default-src 'none'; style-src "
                             "'unsafe-inline'; form-action 'self'")  # fmt: skip
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if not self._is_ours():
                self._send(403, "")
            elif self.path != "/":
                self._send(404, "")
            else:
                self._send(200, show(token))

        def do_POST(self) -> None:
            size = int(self.headers.get("Content-Length") or 0)
            if not self._is_ours() or size > LARGEST_FORM:
                self._send(403, "")
                return
            sent = {
                key: value[0] for key, value in parse_qs(self.rfile.read(size).decode()).items()
            }
            if not secrets.compare_digest(sent.pop("token", ""), token):
                self._send(403, "")
                return
            problem = save(sent)
            if problem:
                self._send(400, page("That didn't work", f"<p>{escape(problem)}</p>"
                                     '<p><a href="/">Back</a></p>'))  # fmt: skip
            else:
                self._send(303, "", "/")

        def log_message(self, format: str, *args: object) -> None:
            """Keep quiet."""

    server = HTTPServer((HOST, port), Handler)
    return server, f"http://{HOST}:{server.server_port}/"
