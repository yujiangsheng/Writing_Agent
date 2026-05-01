"""Example 04 — embed Russell's web UI inside a host Flask app.

Demonstrates wiring `create_app` as a sub-application via `DispatcherMiddleware`.
After running, open http://127.0.0.1:8000/        for the host page,
and       http://127.0.0.1:8000/russell/  for the Russell UI.
"""
from flask import Flask
from werkzeug.middleware.dispatcher import DispatcherMiddleware
from werkzeug.serving import run_simple

from russell.web import create_app as create_russell_app


def build_host() -> Flask:
    host = Flask(__name__)

    @host.route("/")
    def index() -> str:
        return (
            "<h1>Host application</h1>"
            "<p>Russell is mounted at "
            "<a href=\"/russell/\">/russell/</a>.</p>"
        )

    return host


def main() -> None:
    host = build_host()
    russell = create_russell_app()
    dispatched = DispatcherMiddleware(host, {"/russell": russell})
    run_simple("127.0.0.1", 8000, dispatched, use_reloader=False)


if __name__ == "__main__":
    main()
