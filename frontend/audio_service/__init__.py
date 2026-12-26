"""One request in, one WAV out. There is no server-side recording library."""
from io import BytesIO
from time import perf_counter

import numpy as np
import soundfile as sf
from flask import Flask, Request, jsonify, request, send_file
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from .dsp import reduce_noise

# Include multipart overhead within the host's request limit. Bound decoded
# audio separately because a short compressed file can expand many times over.
MAX_BYTES = 4_100_000
MAX_SAMPLES = 1_960_000


class AudioRequest(Request):
    def _get_file_stream(self, total_content_length, content_type, filename=None, content_length=None):
        return BytesIO()


def create_app():
    app = Flask(__name__, static_folder=None)
    app.request_class = AudioRequest
    app.config.from_mapping(MAX_CONTENT_LENGTH=MAX_BYTES, MAX_FORM_PARTS=2)

    @app.after_request
    def private(response):
        response.headers["Cache-Control"] = "private, no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.errorhandler(RequestEntityTooLarge)
    def oversized(_error):
        return jsonify(error="This section is too large. Choose a shorter clip."), 413

    @app.errorhandler(BadRequest)
    def malformed(_error):
        return jsonify(error="Invalid form. Select an audio file and try again."), 400

    @app.get("/api/upload")
    @app.get("/upload")
    def health():
        return jsonify(status="ready", format="audio/wav", max_samples=MAX_SAMPLES)

    @app.post("/api/upload")
    @app.post("/upload")
    def upload():
        if request.headers.get("Sec-Fetch-Site") == "cross-site":
            return jsonify(error="Use the audio cleaner on its own website."), 403
        if request.mimetype != "multipart/form-data":
            return jsonify(error="Send an audio file in the file field."), 400
        parts = list(request.files.items(multi=True))
        if len(parts) != 1 or parts[0][0] != "file" or not parts[0][1].filename:
            return jsonify(error="Choose exactly one audio file."), 400
        started = perf_counter()
        try:
            with sf.SoundFile(parts[0][1].stream) as audio:
                if audio.format not in {"WAV", "WAVEX", "MP3", "FLAC", "OGG", "AIFF"}:
                    return jsonify(error="Use a WAV, MP3, FLAC, Ogg or AIFF file."), 415
                rate = audio.samplerate
                if audio.channels not in (1, 2) or not 8_000 <= rate <= 96_000:
                    return jsonify(error="Use mono or stereo audio at 8 to 96 kHz."), 422
                limit = min(MAX_SAMPLES // audio.channels, rate * 90)
                if audio.frames > limit:
                    raise RequestEntityTooLarge()
                samples = audio.read(frames=limit + 1, always_2d=True, dtype="float32")
                if len(samples) > limit:
                    raise RequestEntityTooLarge()
        except (sf.SoundFileError, ValueError, OverflowError):
            return jsonify(error="This file could not be decoded. Try exporting it as WAV."), 415
        if len(samples) < int(rate * 0.05) or not np.isfinite(samples).all():
            return jsonify(error="Select a valid recording at least 50 ms long."), 422

        clean = reduce_noise(np.clip(samples, -1, 1), rate)
        output = BytesIO()
        sf.write(output, clean, rate, format="WAV", subtype="PCM_16")
        output.seek(0)
        reply = send_file(output, mimetype="audio/wav", as_attachment=True,
                          download_name="denoised.wav", conditional=False, etag=False)
        reply.headers["Server-Timing"] = f"clean;dur={(perf_counter() - started) * 1000:.1f}"
        return reply

    return app
