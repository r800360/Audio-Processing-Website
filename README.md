# Audio Cleaning App

[Clean a recording](https://audio-processing-website.vercel.app/) · [Python service](backend/README.md) · [Browser client](frontend/README.md)

Reduce steady background noise, compare the original and filtered recordings, and download a 16-bit WAV. A React interface and a Python Flask function run together on Vercel.

## Use the app

1. Choose or drop a recording. Preview it before sending anything.
2. Select **Upload and denoise**. Longer recordings show progress by section.
3. Play **Original** and **Denoised** to hear the difference.
4. Choose **Download denoised WAV** and save the file before reloading the page.

Use a mono or stereo recording up to five minutes and 32 MiB. WAV and MP3 are good starting points. Other formats depend on the browser's audio decoder. The filter works best on steady hiss. It can soften very quiet details, and it cannot separate overlapping speakers or repair clipping.

## Audio path

The browser sends one section at a time to `POST /api/upload` on the same site. Only decoded audio samples are sent, under the generic name `section.wav`. The source filename, tags and cover art stay in the browser. The service processes each request in memory and returns a WAV directly. The application has no upload directory, public download URLs or recording database.

The filter uses a short-time Fourier transform to estimate background power in each frequency band. A soft gain reduces noise while preserving prominent tones. The inverse transform reconstructs each channel with the original frame count. The browser crossfades overlapping boundaries and combines the sections into a single download.

## Run locally

Use Python 3.13 and Node.js 24. From the repository root, run the following in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m backend.app
```

In a second terminal, start React.

```powershell
cd frontend
npm ci
npm start
```

Open [localhost on port 3000](http://localhost:3000/). The development server proxies API requests to Flask on port 5050.

## Verify a change

From the root, run the Python tests, React tests and optimized build.

```powershell
.\.venv\Scripts\python -m unittest discover -s tests -v
cd frontend
npm test -- --watchAll=false --runInBand
npm run build
```

The Python tests generate deterministic test tones with added noise. They check error reduction against a clean reference, signal level, channels, sample rate, frame count, compressed input and invalid uploads. The browser tests cover file selection, delayed upload, validation and download state.

For a release, check the [service status](https://audio-processing-website.vercel.app/api/upload), then try a short WAV, an MP3 and a stereo file large enough to need two sections. Verify playback and open the saved WAV in another player. A successful page load alone does not exercise the audio service.

## Deployment

Vercel builds `main` using the Create React App preset, the `frontend` project root and Node.js 24. The Python runtime reads `frontend/.python-version` and `frontend/requirements.txt`. The same Flask app serves local tests and the live API. No external audio host, storage credentials or scheduled tasks are required.
