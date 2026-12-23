# ─────────────────────────────────────────
#  web.py  —  Browser UI, shared by both runtimes
#
#  The video arrives one of two ways:
#    mjpeg   <img> pointing at /video_feed  (CPU mode, main.py)
#    webrtc  <video> fed by MediaMTX over WHEP  (DeepStream mode, ds_main.py)
#  The page is templates/index.html. Everything else (stats, chart, controls) polls /state and posts /command.
# ─────────────────────────────────────────

import json

from flask import Flask, Response, jsonify, render_template, request

from config import HEIGHT, WIDTH
from lab import PRESET_INFO

# Where MediaMTX serves the video (deepstream/mediamtx.yml)
WHEP_PORT = 8889
WHEP_PATH = "lab"


def create_app(lab, video_mode, mjpeg_stream=None):
    """Build the Flask app. mjpeg_stream is a generator function for mjpeg mode."""
    app = Flask(__name__)
    page_config = json.dumps({
        "mode": video_mode,
        "whepPort": WHEP_PORT,
        "whepPath": WHEP_PATH,
    })

    @app.route("/")
    def index():
        return render_template("index.html", presets=PRESET_INFO, config=page_config,
                               mode=video_mode, width=WIDTH, height=HEIGHT)

    @app.route("/state")
    def state():
        return jsonify(lab.snapshot())

    @app.route("/command/<name>", methods=["POST"])
    def command(name):
        body = request.get_json(silent=True) or {}
        if not lab.command(name, body.get("value")):
            return "Unknown command or bad value", 400
        return "OK"

    if mjpeg_stream is not None:
        @app.route("/video_feed")
        def video_feed():
            return Response(mjpeg_stream(),
                            mimetype="multipart/x-mixed-replace; boundary=frame")

    return app
