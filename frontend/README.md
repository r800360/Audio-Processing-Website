# React client

The public [Audio Cleaning App](https://audio-processing-website.vercel.app/) uses native file selection, Web Audio decoding and two audio players. [Local setup](../README.md#run-locally) uses the proxy in `package.json`. The deployed client uses the relative path `/api/upload`.

## Recording lifecycle

- Selecting a file creates a local preview. Only **Upload and denoise** sends audio to the server.
- `src/audio.js` decodes one mono or stereo file between 50 ms and five minutes, up to 32 MiB. The standard WAV header supplies the sample rate when it is between 8 and 96 kHz. Other inputs are decoded at 44.1 kHz.
- Each request carries at most 1,000,000 core samples across all channels, with up to 180 ms of extra context at either edge. Each section covers at most 75 seconds before padding. This keeps both directions below the [Vercel function payload limits](https://vercel.com/docs/functions/limitations).
- A network interruption or temporary gateway failure triggers one retry of the current section during the upload. Cancelling stops the job.
- The client verifies the returned PCM format, sample rate, channels and frame count. It discards extra context, blends the 50 ms before each join, and writes one WAV header for the combined file.
- The download uses a temporary browser URL. **Change file** releases the previews. **Cancel** stops the current request and prevents further sections from being sent.

## Release checks

Run `npm test -- --watchAll=false --runInBand` and `npm run build` from this directory. With the API available, try replacing one recording with another and choosing an invalid file. A failed request should show an error and leave no stale download.

The Vercel project root is this directory. Keep `api/upload.py`, `audio_service/`, `.python-version` and `requirements.txt` together so each deployment contains the matching Python code. See the [service notes](../backend/README.md) for the request and response formats.
