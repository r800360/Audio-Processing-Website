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
