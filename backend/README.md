# Audio processing service

The [deployed service](https://audio-processing-website.vercel.app/api/upload) is a Flask application. Both `backend/app.py` and the [Vercel function](../frontend/api/upload.py) load the [same application factory](../frontend/audio_service/__init__.py). The implementation lives inside the Vercel project root so that local and hosted requests use the same filter.

## HTTP contract

| Request | Result |
| --- | --- |
| `GET /api/upload` | JSON status, output format and maximum sample count |
| `POST /api/upload` | One multipart field named `file`. The response body is a 16-bit PCM WAV attachment. |
| `POST /upload` | Compatibility path to the same upload handler |

Call the local server with a short test recording.

```powershell
curl.exe --fail --form "file=@sample.wav" http://127.0.0.1:5050/api/upload --output sample-denoised.wav
```

A successful response is the file itself. There is no second request by filename. API clients should check the status and content type before saving the response. The app sets `Cache-Control: private, no-store`. It accepts multipart requests up to 4,100,000 bytes, with a maximum of 1,960,000 decoded samples across both channels or 90 seconds per request, whichever comes first.

Direct requests support mono or stereo WAV, FLAC, MP3, Ogg and AIFF at 8 to 96 kHz. The browser handles longer files by sending PCM WAV sections. Invalid forms return 400, oversized requests return 413, unreadable formats return 415, and unsupported channels, rates or invalid samples return 422. Cross-site browser submissions return 403.

## Filter

[The spectral filter](../frontend/audio_service/dsp.py) processes channels independently. It uses overlapping Hann windows and estimates the noise power from the lower fifth of the frame powers at each frequency. A local median keeps isolated tones from being mistaken for broadband noise. Time and frequency smoothing reduce rapid changes in gain. Weighted overlap-add restores the waveform with the input length and sampling rate.

The scripts under `models/` are historical training experiments with separate dependencies. The deployed function uses Flask, NumPy and SoundFile. It loads no model weights and does no training during an upload.

See the [test instructions](../README.md#verify-a-change) and [browser client](../frontend/README.md) for full recording limits and the download flow.
