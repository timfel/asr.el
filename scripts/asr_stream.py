#!/usr/bin/env python3
"""Streaming dictation worker: commands on stdin, transcripts on stdout.

The process is started by Emacs as an async process. It owns the microphone
only between START and STOP. Debug output goes to stderr.

Line protocol (a command word plus one JSON value where there is a payload):

  stdin
    START   open the microphone and start dictating
    STOP    settle the audio still buffered, emit the last FINAL, close the mic
    QUIT    exit the process

  stdout
    READY                 models loaded, microphone still closed
    PARTIAL <json-text>   whole text of the utterance being spoken right now:
                          it *replaces* the previous PARTIAL, because a
                          streaming model revises the last words it produced
                          as more audio arrives
    FINAL <json-text>     one utterance, settled at a pause; append it and
                          drop the live PARTIAL it replaces.  A session
                          produces several of these and keeps recording.
    ERR <json-text>       the microphone refused, or a bad command

Engine: sherpa-onnx streaming transducer (NVIDIA Nemotron ASR Streaming 0.6B
int8, or a streaming Zipformer). It is natively causal: one encoder call per
audio chunk with carried state, so cost per second of speech stays constant
however long the session runs, and it punctuates/capitalizes by itself.

Qwen3-ASR is not used here: its streaming API
(``Qwen3ASRModel.init_streaming_state`` / ``streaming_transcribe``) raises
unless the vLLM backend is loaded, i.e. CUDA, and its ONNX-CPU ports are
offline models that want a finished utterance.

Install in a uv venv:

  uv venv --python 3.12 .venv && uv pip install sherpa-onnx sounddevice numpy

and unpack one of the sherpa-onnx streaming model directories (tokens.txt,
encoder.int8.onnx, decoder.int8.onnx, joiner.int8.onnx) into --model-dir.
"""

import argparse
import json
import os
import queue
import sys
import threading

import numpy as np

RATE = 16000
DEFAULT_MODEL_DIR = os.path.expanduser(
    "~/.emacs.d/.cache/funasr/models/"
    "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11")


def emit(kind, payload=None):
    """Write one protocol line to stdout; payload, if any, is one JSON value."""
    sys.stdout.write(kind if payload is None else "%s %s" % (kind, json.dumps(payload)))
    sys.stdout.write("\n")
    sys.stdout.flush()


def log(msg):
    print(msg, file=sys.stderr, flush=True)


class Asr:
    """sherpa-onnx streaming recognizer plus the one stream we dictate into."""

    def __init__(self, model_dir, language, feature_dim, num_threads,
                 stop_silence):
        import sherpa_onnx

        def path(name):
            p = os.path.join(model_dir, name)
            if not os.path.exists(p):
                sys.exit("no %s in %s: unpack a sherpa-onnx streaming model there"
                         % (name, model_dir))
            return p

        log("loading %s ..." % model_dir)
        self.rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=path("tokens.txt"),
            encoder=path("encoder.int8.onnx"),
            decoder=path("decoder.int8.onnx"),
            joiner=path("joiner.int8.onnx"),
            num_threads=num_threads,
            sample_rate=RATE,
            feature_dim=feature_dim,
            blank_penalty=1.0,
            enable_endpoint_detection=True,
            rule1_min_trailing_silence=stop_silence + 1.2,
            rule2_min_trailing_silence=stop_silence,
            rule3_min_utterance_length=200)
        self.language = language
        self.reset()
        log("ready (language=%s)" % (language or "auto"))

    def reset(self):
        """Start (or restart, after an endpoint) the current utterance."""
        self.stream = self.rec.create_stream()
        if self.language and self.stream.has_option("language"):
            self.stream.set_option("language", self.language)
        elif self.language:
            log("this model has no per-stream language option")
        self.prev = ""

    def feed(self, block):
        """Push one int16 mono block in; return PARTIAL/FINAL messages to send."""
        self.stream.accept_waveform(RATE, block.astype(np.float32) / 32768.0)
        while self.rec.is_ready(self.stream):
            self.rec.decode_stream(self.stream)
        out = []
        text = self.rec.get_result(self.stream)
        if text and text != self.prev:
            self.prev = text
            out.append(("PARTIAL", text))
        if self.rec.is_endpoint(self.stream):
            if text:
                out.append(("FINAL", text))
            self.reset()
        return out

    def finish(self):
        """Drain the tail: the last partial chunk must reach the encoder."""
        self.stream.input_finished()
        while self.rec.is_ready(self.stream):
            self.rec.decode_stream(self.stream)
        text = self.rec.get_result(self.stream)
        self.reset()
        return text


class Mic:
    """sounddevice callback -> queue -> decode loop, so decoding never blocks it."""

    def __init__(self, asr, device):
        self.asr = asr
        self.device = device
        self.blocks = None
        self.thread = None

    def start(self):
        import sounddevice as sd

        self.blocks = queue.Queue()
        self.stop = threading.Event()

        def callback(indata, _frames, _when, status):
            if status:
                log("audio: %s" % status)
            self.blocks.put(indata[:, 0].copy())

        self.stream = sd.InputStream(samplerate=RATE, channels=1, dtype="int16",
                                     blocksize=int(RATE * 0.1), device=self.device,
                                     callback=callback)

        def loop():
            self.stream.start()
            while not self.stop.is_set():
                try:
                    block = self.blocks.get(timeout=0.1)
                except queue.Empty:
                    continue
                for kind, text in self.asr.feed(block):
                    emit(kind, text)

        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()

    def stop_and_flush(self):
        if self.thread is None:
            return
        self.stop.set()
        self.thread.join()
        self.stream.stop()
        self.stream.close()
        self.thread = None
        emit("FINAL", self.asr.finish())
        log("stopped")


def read_wav(path):
    """Read a mono wav as int16 at 16 kHz, the way the microphone delivers it."""
    import wave

    with wave.open(path) as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            sys.exit("self-check wants a mono 16 bit wav, %s is not" % path)
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16)
        sr = w.getframerate()
    if sr != RATE:
        # shortcut: linear interpolation, enough for a self-check; upgrade when
        # the self-check has to match a resampler's quality
        pos = np.linspace(0, len(x) - 1, int(len(x) * RATE / sr)).astype(np.int64)
        x = x[pos]
    return x


def replay_wav(asr, path):
    """Self-check: feed a wav through the same path the microphone uses."""
    audio = read_wav(path)
    asr.reset()
    for i in range(0, len(audio), int(RATE * 0.1)):  # 100 ms slices
        for kind, text in asr.feed(audio[i:i + int(RATE * 0.1)]):
            emit(kind, text)
    emit("FINAL", asr.finish())
    log("wav done")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default=os.environ.get("ASR_MODEL_DIR", DEFAULT_MODEL_DIR))
    ap.add_argument("--language", default=os.environ.get("ASR_LANGUAGE", ""),
                    help="e.g. en or de-DE; empty detects automatically")
    ap.add_argument("--feature-dim", type=int, default=128,
                    help="128 for Nemotron, 80 for streaming Zipformer models")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--stop-silence", type=float, default=1.5,
                    help="seconds of silence that finish an utterance; too short "
                         "cuts inside a sentence and costs accuracy")
    ap.add_argument("--device", default=None, help="sounddevice input device index")
    ap.add_argument("--wav", help="self-check: transcribe this 16 kHz mono wav and exit")
    args = ap.parse_args()

    asr = Asr(args.model_dir, args.language, args.feature_dim,
              args.threads or min(4, os.cpu_count() or 2), args.stop_silence)

    if args.wav:
        replay_wav(asr, args.wav)
        return

    emit("READY")
    mic = Mic(asr, args.device)
    started = False
    for line in sys.stdin:
        cmd = line.strip().upper()
        if cmd == "START" and not started:
            started = True
            asr.reset()
            try:
                mic.start()
            except Exception as exc:  # a busy or missing microphone must not kill us
                started = False
                emit("ERR", "microphone: %s" % exc)
        elif cmd == "STOP" and started:
            started = False
            mic.stop_and_flush()
        elif cmd == "QUIT":
            break
    if started:
        mic.stop_and_flush()


if __name__ == "__main__":
    main()
