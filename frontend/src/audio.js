// Uncompressed audio is bounded in both directions, independent of source codec.
export const MAX_BYTES = 32 * 1024 * 1024;
const MAX_SECONDS = 300;
const SECTION_SAMPLES = 1_000_000;

function writeText(view, offset, text) {
  for (let i = 0; i < text.length; ++i) view.setUint8(offset + i, text.charCodeAt(i));
}

export function wavHeader(rate, channels, frames) {
  const v = new DataView(new ArrayBuffer(44));
  const bytes = frames * channels * 2;
  writeText(v, 0, "RIFF");
  v.setUint32(4, 36 + bytes, true);
  writeText(v, 8, "WAVEfmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, channels, true);
  v.setUint32(24, rate, true);
  v.setUint32(28, rate * channels * 2, true);
  v.setUint16(32, channels * 2, true);
  v.setUint16(34, 16, true);
  writeText(v, 36, "data");
  v.setUint32(40, bytes, true);
  return v.buffer;
}

function sourceRate(buffer) {
  // Keep the sample rate of standard WAV inputs. Web Audio converts other
  // codecs to a common rate before PCM upload.
  if (buffer.byteLength >= 44) {
    const view = new DataView(buffer);
    if (view.getUint32(0) === 0x52494646 && view.getUint32(12) === 0x666d7420) {
      const rate = view.getUint32(24, true);
      if (rate >= 8000 && rate <= 96000) return rate;
    }
  }
  return 44100;
}

async function decode(file) {
  if (file.size === 0 || file.size > MAX_BYTES) {
    throw new Error("Choose a nonempty file up to 32 MB.");
  }
  const bytes = await file.arrayBuffer();
  let audio;
  try {
    audio = await new OfflineAudioContext(1, 1, sourceRate(bytes)).decodeAudioData(bytes);
  } catch {
    throw new Error("This file could not be decoded. Try a WAV or MP3 recording.");
  }
  if (audio.duration < 0.05 || audio.duration > MAX_SECONDS || audio.numberOfChannels > 2) {
    throw new Error("Choose a mono or stereo recording between 50 ms and 5 minutes.");
  }
  return audio;
}

function encodeSection(audio, start, end) {
  const { numberOfChannels: channels, sampleRate: rate } = audio;
  const samples = new DataView(new ArrayBuffer((end - start) * channels * 2));
  for (let c = 0; c < channels; ++c) {
    const input = audio.getChannelData(c);
    for (let i = start; i < end; ++i) {
      const value = Math.max(-32768, Math.min(32767, Math.round(input[i] * 32768)));
      samples.setInt16(2 * ((i - start) * channels + c), value, true);
    }
  }
  return new Blob([wavHeader(rate, channels, end - start), samples], { type: "audio/wav" });
}

async function sendSection(file, signal) {
  const form = new FormData();
  form.append("file", file, "section.wav");
  // A section has no server-side state. A single retry after an interrupted
  // transfer can recover the section without repeating a long recording.
  let response;
  for (let attempt = 0; attempt < 2; attempt++) {
    if (signal.aborted) throw new DOMException("Cancelled", "AbortError");
    try {
      response = await fetch("/api/upload", {
        method: "POST", body: form, signal, cache: "no-store", redirect: "error",
      });
      if (![502, 503, 504].includes(response.status) || attempt) break;
    } catch (error) {
      if (attempt || signal.aborted || !(error instanceof TypeError)) throw error;
    }
    await new Promise(resolve => setTimeout(resolve, 500));
  }
  if (!response.ok) {
    const info = await response.json().catch(() => ({}));
    throw new Error(info.error || "The audio service could not process this section. Please try again.");
  }
  if (!response.headers.get("content-type")?.startsWith("audio/wav")) {
    throw new Error("The audio service returned an unexpected response. Please try again.");
  }
  return response.arrayBuffer();
}

function readSection(data, channels, rate, frames) {
  // The Python service emits a canonical 16-bit PCM WAV with a 44-byte header.
  const v = new DataView(data);
  if (data.byteLength !== 44 + frames * channels * 2 ||
      v.getUint32(0) !== 0x52494646 || v.getUint32(8) !== 0x57415645 ||
      v.getUint16(20, true) !== 1 || v.getUint16(22, true) !== channels ||
      v.getUint32(24, true) !== rate || v.getUint16(34, true) !== 16 ||
      v.getUint32(36) !== 0x64617461 || v.getUint32(40, true) !== data.byteLength - 44) {
    throw new Error("The returned audio was incomplete. Please try again.");
  }
  return new Int16Array(data, 44);
}

export async function cleanFile(file, signal, report) {
  const audio = await decode(file);
  const { numberOfChannels: channels, sampleRate: rate, length } = audio;
  const section = Math.min(Math.floor(SECTION_SAMPLES / channels), rate * 75);
  const count = Math.ceil(length / section);
  const pad = Math.round(rate * 0.18);
  const fade = Math.round(rate * 0.05);
  const out = new Int16Array(length * channels);
  for (let start = 0; start < length; start += section) {
    if (signal.aborted) throw new DOMException("Cancelled", "AbortError");
    const end = Math.min(start + section, length);
    const left = Math.max(0, start - pad);
    const right = Math.min(end + pad, length);
    report(1 + start / section, count);
    const data = await sendSection(encodeSection(audio, left, right), signal);
    const pcm = readSection(data, channels, rate, right - left);
    // Discard outer context and blend the last 50 ms of the previous section
    // to keep a change in noise estimate from producing a click.
    if (start > 0) {
      for (let i = start - fade; i < start; ++i) {
        const mix = (i - start + fade) / fade;
        for (let c = 0; c < channels; ++c) {
          const index = i * channels + c;
          out[index] = Math.round((1 - mix) * out[index] + mix * pcm[(i - left) * channels + c]);
        }
      }
    }
    out.set(pcm.subarray((start - left) * channels, (end - left) * channels), start * channels);
  }
  return {
    blob: new Blob([wavHeader(rate, channels, length), out], { type: "audio/wav" }),
    duration: length / rate, rate, channels,
  };
}
