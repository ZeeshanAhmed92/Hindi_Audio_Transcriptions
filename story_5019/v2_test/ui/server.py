"""Test copy of the dashboard's Search page (port 5019): the page's template, script and stylesheet come from this
folder (the copies under review), its searches go to the test search service (:5014), and every other request is
passed to the live dashboard (:5003) read-only, so the player, channel list and other pages work as usual. Writes
(saving a search, ...) are refused here. Nothing in the repository or the live services is changed by running it."""
import os
import requests
from flask import Flask, Response, render_template, request

HERE = os.path.dirname(os.path.abspath(__file__))
LIVE = "http://127.0.0.1:5003"
ENGINE_PORT = int(os.environ.get("TEST_ENGINE_PORT", "5014"))
app = Flask(__name__, template_folder=os.path.join(HERE, "templates"), static_folder=os.path.join(HERE, "static"))
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
HOP = {"connection", "keep-alive", "transfer-encoding", "server", "date"}     # the body is passed as sent (encoding, length)


@app.route("/search")
def search_page():
    return render_template("search.html", active_page="search", hsearch_port=ENGINE_PORT)


@app.route("/alerts")
def alerts_page():
    """Story alerts demo (2026-11-15): translated stories matched like Search, re-checked for new stories, with tone."""
    return render_template("story_alerts.html", active_page="alerts", engine_port=ENGINE_PORT)


@app.route("/", defaults={"path": ""}, methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"])
@app.route("/<path:path>", methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"])
def proxy(path):
    if request.method not in ("GET", "HEAD"):
        return {"error": "This is the test copy of the Search page: changes are not saved here."}, 403
    headers = {k: v for k, v in request.headers if k.lower() in ("range", "accept", "accept-language", "if-none-match", "if-modified-since")}
    r = requests.request(request.method, f"{LIVE}/{path}", params=request.args, headers=headers, stream=True, timeout=600)
    out = [(k, v) for k, v in r.raw.headers.items() if k.lower() not in HOP]
    return Response(r.raw.stream(64 * 1024, decode_content=False), status=r.status_code, headers=out)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("TEST_UI_PORT", "5019")), threaded=True)
