import React, { useEffect, useRef, useState } from "react";
import AudioPlayer from "./AudioPlayer";
import { cleanFile, MAX_BYTES } from "../audio";

function useFileURL(blob) {
  const [resource, setResource] = useState(null);
  useEffect(() => {
    if (!blob) { setResource(null); return; }
    const url = URL.createObjectURL(blob);
    setResource({ blob, url });
    return () => URL.revokeObjectURL(url);
  }, [blob]);
  return resource && resource.blob === blob ? resource.url : null;
}

export default function AudioUploader() {
  const [file, setFile] = useState(null);
  const [output, setOutput] = useState(null);
  const [error, setError] = useState("");
  const [progress, setProgress] = useState("");
  const [drag, setDrag] = useState(false);
  const active = useRef(null);
  const original = useFileURL(file);
  const cleaned = useFileURL(output?.blob);
  const busy = Boolean(progress);

  useEffect(() => () => active.current?.abort(), []);

  function clear() {
    active.current?.abort();
    active.current = null;
    setFile(null);
    setOutput(null);
    setProgress("");
    setError("");
  }

  function choose(files) {
    setDrag(false);
    if (busy || !files.length) return;
    clear();
    if (files.length !== 1) return setError("Please choose one recording at a time.");
    const next = files[0];
    if (!next.size || next.size > MAX_BYTES) return setError("Choose a nonempty file up to 32 MB.");
    setFile(next);
  }

  async function upload() {
    if (!file || active.current) return;
    const task = new AbortController();
    active.current = task;
    setError("");
    setProgress("Reading audio…");
    const timeout = setTimeout(() => task.abort(), 180000);
    try {
      const result = await cleanFile(file, task.signal, (index, count) =>
        setProgress(count === 1 ? "Uploading and denoising…" : "Denoising section " + index + " of " + count + "…")
      );
      if (!task.signal.aborted) setOutput(result);
      else if (active.current === task) setError("Processing timed out. Try a shorter clip.");
    } catch (err) {
      if (active.current !== task) return;
      setError(task.signal.aborted ? "Processing timed out. Try a shorter clip." :
        err instanceof TypeError ? "Could not reach the audio service. Check your connection and try again." : err.message);
    } finally {
      clearTimeout(timeout);
      if (active.current === task) {
        active.current = null;
        setProgress("");
      }
    }
  }

  const name = file?.name.replace(/\.[^.]*$/, "") || "recording";
  return (
    <section aria-label="Audio cleaner">
      {!file ? (
        <label className={"drop" + (drag ? " drag" : "")}
          onDragOver={e => { e.preventDefault(); setDrag(true); }}
          onDragLeave={() => setDrag(false)}
          onDrop={e => { e.preventDefault(); choose(e.dataTransfer.files); }}>
          <input type="file" accept="audio/*,.wav,.mp3,.m4a,.ogg,.flac,.aac,.aif,.aiff"
            aria-label="Choose audio file" onChange={e => { choose(e.target.files); e.target.value = ""; }} />
          <svg width="33" height="33" viewBox="0 0 32 32" fill="none" aria-hidden="true">
            <path d="M16 21V4m0 0-7 7m7-7 7 7M5 19v6a3 3 0 0 0 3 3h16a3 3 0 0 0 3-3v-6" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/>
          </svg>
          <strong>Drop a recording here</strong>
          <span className="formats">WAV, MP3 or other browser-supported audio</span>
          <span className="button">Choose audio file</span>
        </label>
      ) : (
        <>
          <div className="file">
            <strong dir="auto">{file.name}</strong>
            <button type="button" className="quiet" onClick={clear}>{busy ? "Cancel" : "Change file"}</button>
          </div>
          {original && <AudioPlayer label="Original" url={original}
            info={(file.size / 1048576).toFixed(2) + " MB"} />}
          {output && cleaned && <AudioPlayer label="Denoised" url={cleaned}
            info={output.duration.toFixed(2) + " s · " + output.rate / 1000 + " kHz · " + (output.channels === 2 ? "Stereo" : "Mono")} />}
          <div className="status" role="status">{progress || (output ? "Your WAV is ready." : "")}</div>
          {cleaned ?
            <a className="button primary" download={name + "-denoised.wav"} href={cleaned}>Download denoised WAV</a> :
            <button type="button" className="button primary" onClick={upload} disabled={busy || Boolean(output)}>
              {busy ? "Processing…" : "Upload and denoise"}
            </button>}
        </>
      )}
      {error && <p className="error" role="alert">{error}</p>}
      <p className="hint">{file ? "Processing takes place on the server. The app does not save your recording." :
        "One file · Up to 32 MB and 5 minutes · Mono or stereo"}</p>
    </section>
  );
}
