"""End-to-end Flask checks with deterministic test signals and no recordings."""
import unittest
from io import BytesIO

import numpy as np
import soundfile as sf

from backend.app import app


def signal(rate=16000, seconds=4, channels=1):
    t = np.arange(int(rate * seconds)) / rate
    clean = np.column_stack([0.28 * np.sin(2 * np.pi * freq * t)
                             for freq in (440, 710)[:channels]])
    noise = np.random.default_rng(390).normal(0, 0.06, clean.shape)
    return clean, clean + noise


def encode(data, rate, kind="WAV"):
    buf = BytesIO()
    sf.write(buf, data, rate, format=kind)
    return buf.getvalue()


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def post(self, body, name="audio.wav", path="/api/upload", **kwargs):
        return self.client.post(path, data={"file": (BytesIO(body), name)}, **kwargs)

    def test_reduces_hiss_and_preserves_signal(self):
        for rate, channels in [(16000, 1), (44100, 2), (48000, 1)]:
            with self.subTest(rate=rate, channels=channels):
                target, original = signal(rate, channels=channels)
                response = self.post(encode(original, rate), "recording.wav")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.mimetype, "audio/wav")
                self.assertIn("no-store", response.headers["Cache-Control"])
                self.assertIn("attachment", response.headers["Content-Disposition"])
                self.assertNotIn("recording", response.headers["Content-Disposition"])
                result, sr = sf.read(BytesIO(response.data), always_2d=True)
                self.assertEqual(result.shape, original.shape)
                self.assertEqual(sr, rate)
                error = lambda x: np.mean((x - target) ** 2, axis=0)
                improvement = 10 * np.log10(error(original) / error(result))
                self.assertTrue((improvement > 6).all(), improvement)
                level = (result * target).sum(axis=0) / (target ** 2).sum(axis=0)
                self.assertTrue((np.abs(level - 1) < 0.1).all(), level)

    def test_mp3_and_flac_return_pcm(self):
        for kind in ["FLAC", "MP3"]:
            with self.subTest(kind=kind):
                target, samples = signal(44100, 1.5)
                response = self.post(encode(samples, 44100, kind), "sample." + kind.lower())
                self.assertEqual(response.status_code, 200)
                with sf.SoundFile(BytesIO(response.data)) as result:
                    self.assertEqual((result.format, result.subtype), ("WAV", "PCM_16"))
                    self.assertEqual(len(result), len(samples))
                    self.assertLess(np.mean((result.read(always_2d=True) - target) ** 2),
                                    np.mean((samples - target) ** 2))

    def test_silent_recording_and_old_upload_route(self):
        body = encode(np.zeros((817, 2)), 8000)
        result = self.post(body, path="/upload")
        self.assertEqual(result.status_code, 200)
        samples, sr = sf.read(BytesIO(result.data))
        self.assertEqual((len(samples), sr), (817, 8000))
        self.assertFalse(samples.any())
        self.assertEqual(self.client.get("/download/audio.wav").status_code, 404)

    def test_invalid_input(self):
        self.assertEqual(self.client.post("/api/upload").status_code, 400)
        self.assertEqual(self.post(b"not audio").status_code, 415)
        self.assertEqual(self.post(b"").status_code, 415)
        self.assertEqual(self.post(encode(np.zeros(500), 44100)).status_code, 422)
        self.assertEqual(self.post(encode(np.zeros((8000, 3)), 8000)).status_code, 422)
        too_large = self.client.post("/api/upload", data=b"a" * 4_100_001,
                                     content_type="multipart/form-data; boundary=test")
        self.assertEqual(too_large.status_code, 413)
        small_flac = encode(np.zeros((1_000_000, 2)), 44100, "FLAC")
        self.assertEqual(self.post(small_flac).status_code, 413)
        self.assertEqual(self.post(b"unused", headers={"Sec-Fetch-Site": "cross-site"}).status_code, 403)


if __name__ == "__main__":
    unittest.main()
