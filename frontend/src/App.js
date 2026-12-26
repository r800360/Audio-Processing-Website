import React from "react";
import "./App.css";
import AudioUploader from "./components/AudioUploader";

function App() {
  return (
    <main>
      <header>
        <span className="mark" aria-hidden="true">
          <svg width="30" height="30" viewBox="0 0 30 30" fill="none">
            <path d="M3 13v4m6-9v14m6-19v24m6-17v10m6-7v4" stroke="currentColor" strokeWidth="3" strokeLinecap="round" />
          </svg>
        </span>
        <h1>Audio Cleaning App</h1>
      </header>
      <p className="intro">Reduce steady background hiss and download a cleaner WAV.</p>
      <AudioUploader />
      <details>
        <summary>How does it work?</summary>
        <p>Your browser decodes the recording and sends short sections to this site's Python service.
          The filter estimates the background noise in each frequency band and turns down the quieter parts of that band.</p>
        <p>The server returns the filtered audio directly. The app keeps no library of recordings.
          Your browser joins the sections and prepares a 16-bit WAV. Download it before closing or reloading this tab.</p>
        <p>Best for steady noise such as a fan or microphone hiss. It cannot separate overlapping voices or repair clipping.</p>
      </details>
    </main>
  );
}

export default App;
