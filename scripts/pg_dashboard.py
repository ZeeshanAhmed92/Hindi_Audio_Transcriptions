#!/usr/bin/env python
"""Run the dashboard against Postgres, on its own port, with no ASR pipeline.

    python scripts/pg_dashboard.py [--port 5013]

Deliberately NOT app.py. That entrypoint also starts the worker pool, the VRAM
governor and continuous ingest — a second copy of which would take GPU away
from the real run and start writing transcripts into the test database. This
mounts the same Blueprint (so every page and endpoint is the real one) and
nothing else, which makes it safe to run alongside the production dashboard on
:5003.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, redirect          # noqa: E402

import dashboard                           # noqa: E402
import db                                  # noqa: E402
from dashboard import bp as dashboard_bp   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5013)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    app = Flask(__name__,
                template_folder=os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "templates"),
                static_folder=os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "static"))
    app.register_blueprint(dashboard_bp)
    dashboard.init_app(app)

    @app.route("/")
    def _home():
        return redirect("/search")

    db.init_dashboard_db()
    n = db.query("SELECT COUNT(*) AS n FROM segments", one=True)["n"]
    print(f"[pg-dashboard] backend={db.BACKEND} segments={n:,}")
    print(f"[pg-dashboard] http://{args.host}:{args.port}/search")
    app.run(debug=False, host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
