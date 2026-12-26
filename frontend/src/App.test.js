import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import App from "./App";
import { cleanFile, wavHeader } from "./audio";

beforeEach(() => {
  URL.createObjectURL = jest.fn(() => "blob:test-recording");
  URL.revokeObjectURL = jest.fn();
});

test("selecting or removing a recording does not upload it", () => {
  const fetch = jest.spyOn(global, "fetch").mockImplementation(() => { throw new Error(); });
  render(<App />);
  const input = screen.getByLabelText("Choose audio file");
  const f = new File(["audio"], "sample.wav", { type: "audio/wav" });
  fireEvent.change(input, { target: { files: [f] } });
  expect(screen.getByRole("button", { name: "Upload and denoise" })).toBeEnabled();
  fireEvent.click(screen.getByText("Change file"));
  expect(screen.getByLabelText("Choose audio file")).toBeInTheDocument();
  expect(fetch).not.toHaveBeenCalled();
  expect(URL.revokeObjectURL).toHaveBeenCalled();
  fetch.mockRestore();
});

test("empty input gives a visible error and can be replaced", () => {
  render(<App />);
  fireEvent.change(screen.getByLabelText("Choose audio file"),
    { target: { files: [new File([], "empty.wav")] } });
  expect(screen.getByRole("alert")).toHaveTextContent("nonempty");
  expect(screen.getByLabelText("Choose audio file")).toBeEnabled();
});

test("the upload uses the same origin and a valid WAV becomes a download", async () => {
  const rate = 16000;
  const frames = rate * 2;
  const wave = new ArrayBuffer(44 + frames * 2);
  new Uint8Array(wave).set(new Uint8Array(wavHeader(rate, 1, frames)));
  const file = new File(["sample"], "private.wav");
  file.arrayBuffer = async () => wave;
  const oldContext = global.OfflineAudioContext;
  global.OfflineAudioContext = class {
    async decodeAudioData() {
      return { sampleRate: rate, numberOfChannels: 1, duration: 2, length: frames,
        getChannelData: () => new Float32Array(frames) };
    }
  };
  const fetch = jest.spyOn(global, "fetch").mockResolvedValue({
    ok: true, headers: { get: () => "audio/wav" }, arrayBuffer: async () => wave,
  });
  try {
    render(<App />);
    fireEvent.change(screen.getByLabelText("Choose audio file"), { target: { files: [file] } });
    fireEvent.click(screen.getByText("Upload and denoise"));
    await waitFor(() => expect(screen.getByRole("link")).toHaveAttribute("download", "private-denoised.wav"));
    const [endpoint, call] = fetch.mock.calls[0];
    expect(endpoint).toBe("/api/upload");
    expect(call.method).toBe("POST");
    expect(call.body.get("file").name).toBe("section.wav");
    expect(screen.getByLabelText("Denoised")).toBeInTheDocument();
    fetch.mockResolvedValue({ ok: true, headers: { get: () => "text/html" } });
    await expect(cleanFile(file, new AbortController().signal, jest.fn())).rejects.toThrow("unexpected response");
  } finally {
    fetch.mockRestore();
    global.OfflineAudioContext = oldContext;
  }
});

test("an interrupted section retries once and stereo sections keep their frame count", async () => {
  const rate = 48000;
  const frames = rate * 12;
  const file = { size: 10000, arrayBuffer: async () => wavHeader(rate, 2, frames) };
  const context = global.OfflineAudioContext;
  global.OfflineAudioContext = class {
    async decodeAudioData() {
      return { sampleRate: rate, numberOfChannels: 2, duration: 12, length: frames,
        getChannelData: () => new Float32Array(frames) };
    }
  };
  function echo(url, options) {
    const size = options.body.get("file").size;
    expect(size).toBeLessThan(2300000);
    const audio = new ArrayBuffer(size);
    new Uint8Array(audio).set(new Uint8Array(wavHeader(rate, 2, (size - 44) / 4)));
    return { ok: true, status: 200, headers: { get: () => "audio/wav" }, arrayBuffer: async () => audio };
  }
  const fetch = jest.spyOn(global, "fetch")
    .mockRejectedValueOnce(new TypeError("Interrupted"))
    .mockImplementation(echo);
  try {
    const report = jest.fn();
    const result = await cleanFile(file, new AbortController().signal, report);
    expect(report.mock.calls).toEqual([[1, 2], [2, 2]]);
    expect(fetch).toHaveBeenCalledTimes(3);
    expect(result.blob.size).toBe(44 + frames * 4);
    expect(result.duration).toBe(12);
    expect(result.channels).toBe(2);
  } finally {
    fetch.mockRestore();
    global.OfflineAudioContext = context;
  }
});
