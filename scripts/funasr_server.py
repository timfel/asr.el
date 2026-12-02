#!/usr/bin/env python3
"""Resident Fun-ASR-Nano transcription server for whisper.el (fun-asr backend).

The process owns the microphone: it listens for the openwakeword wake word
while idle, and during a session records, splits speech at silences with
silero-vad and transcribes every finished segment with Fun-ASR-Nano as it
goes, so text streams into Emacs sentence by sentence.

Line protocol over TCP (text payloads are JSON strings):

  client -> server
    PING                      -> "PONG ..."
    WAKE ON | WAKE OFF        enable/disable wake word detection
    START [stop_after] [timeout]  begin a session (takes the mic)
    STOP                      end session, emit remaining audio as FINAL
    TRANSCRIBE <path>         transcribe a wav file, reply FINAL on that line
    WAKEWORDS                 reply "WAKEWORDS name name ..."
    QUIT                      shut the server down

On startup (once the models are loaded) the server binds the first free TCP
port on --host and announces it on stdout as "PORT <n>", which is how the
Emacs client finds it.

  server -> client (broadcast to every connected client)
    READY model=<name>        sent on connect, after models are loaded
    WAKE <name> <score>
    PARTIAL <json-text>       transcription so far during a session
    FINAL <json-text>         end of session/segment stream
    ERR <message>
"""

import argparse
import json
import os
import socketserver
import sys
import threading
import time

import numpy as np

RATE = 16000
DEBUG = bool(os.environ.get("FUNASR_DEBUG"))  # prints top wake scores, 1/s
# paraformer-en + ct-punc decode near real time on CPU; set FUNASR_MODEL
# to FunAudioLLM/Fun-ASR-Nano-2512 for the bigger model on a GPU box.
DEFAULT_MODEL = "funasr/paraformer-en"
PUNC_MODEL = "funasr/ct-punc"
WAKE_CANCEL_SECONDS = 5  # unclaimed wake word goes back to sleep


class Vad:
    """silero-vad end pointer: knows when speech has ended.

    Deliberately not funasr's fsmn-vad: it missed clean 1.7s pauses in
    testing (both offline and streaming) and has no configurable
    end-of-speech window, while stop-on-silence needs one."""

    def __init__(self, silence_seconds):
        import torch
        from silero_vad import VADIterator, load_silero_vad
        try:
            model = load_silero_vad(onnx=True)
        except Exception:
            model = load_silero_vad()
        self._torch = torch
        self._vad = VADIterator(model, sampling_rate=RATE,
                                min_silence_duration_ms=int(silence_seconds * 1000))
        self._buf = np.zeros(0, np.float32)
        self.started = False

    def feed(self, int16_block):
        """Feed one recorded block; return True if speech just ended."""
        self._buf = np.concatenate(
            [self._buf, int16_block.astype(np.float32) / 32768.0])
        ended = False
        while self._buf.size >= 512:
            chunk, self._buf = self._buf[:512].copy(), self._buf[512:]
            event = self._vad(self._torch.from_numpy(chunk))
            if event:
                if "start" in event:
                    self.started = True
                elif "end" in event:
                    ended = True
        return ended


def oww_model(name):
    import glob
    import inspect
    import openwakeword
    from openwakeword.model import Model

    files = []
    for models_dir in [os.path.join(os.path.dirname(openwakeword.__file__), "resources", "models"),
                       os.path.expanduser("~/.local/share/openwakeword/models")]:
        files += sorted(glob.glob(os.path.join(models_dir, "%s_v*" % name)))
    if not files:
        sys.exit("No wake word model %r; run `funasr-list-wakewords'" % name)
    params = inspect.signature(Model.__init__).parameters
    if "wakeword_model_paths" in params:  # openwakeword <= 0.4
        return Model(wakeword_model_paths=files)
    return Model(wakeup_models=[name])


class Engine:
    """Microphone state machine: idle (wake word) / pending / recording."""

    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()  # serializes Fun-ASR decoding
        self.clients = []             # [(send_lock, socket)]
        self.state = "idle"
        self.wake_enabled = False  # clients opt in with "WAKE ON"
        self.wake_time = 0.0
        self.blocks = []
        self.vad = None
        self.deadline = None
        self.stop_after = args.stop_after
        self.texts = []               # finished segment texts of the session

        self._load_asr()
        self._load_oww()

    # ---- models ----------------------------------------------------------

    def _load_asr(self):
        from funasr import AutoModel
        device = "cpu"
        try:  # prefer the GPU when there is one
            import torch
            if torch.cuda.is_available():
                device = "cuda"
        except Exception:
            pass
        print("loading %s + %s (%s)..." % (self.args.model, PUNC_MODEL, device),
              file=sys.stderr, flush=True)
        self.asr = AutoModel(model=self.args.model, hub="hf", device=device,
                             disable_update=True, punc_model=PUNC_MODEL)

    def _load_oww(self):
        self.oww = oww_model(self.args.wake_model)
        self.oww_names = [k for k in self.oww.models
                          if k.split("_v")[0] == self.args.wake_model]

    # ---- decode ----------------------------------------------------------

    def decode(self, int16_mono):
        with self.lock:
            if int16_mono.size < RATE // 8:
                return ""
            audio = int16_mono.astype(np.float32) / 32768.0
            result = self.asr.generate(input=audio, disable_pbar=True)
            return " ".join(r.get("text", "").strip() for r in result).strip()

    def decode_file(self, path):
        with self.lock:
            result = self.asr.generate(input=path, disable_pbar=True)
            return " ".join(r.get("text", "").strip() for r in result).strip()

    # ---- broadcast -------------------------------------------------------

    def broadcast(self, line):
        for send_lock, sock in list(self.clients):
            with send_lock:
                try:
                    sock.sendall((line + "\n").encode("utf-8"))
                except OSError:
                    self.clients.remove((send_lock, sock))

    # ---- mic callback ----------------------------------------------------

    def on_blocks(self, int16_block):
        if self.state == "recording":
            self.blocks.append(int16_block.copy())
            if self.vad.feed(int16_block):
                segment = np.concatenate(self.blocks)
                self.blocks = []
                threading.Thread(target=self._decode_segment,
                                 args=(segment,), daemon=True).start()
            if self.deadline and time.monotonic() > self.deadline:
                self.finish()
        elif self.state == "pending":
            # wake word heard; wait for a client to claim the session
            if time.monotonic() > self.deadline:
                self.state = "idle"
        elif self.wake_enabled:
            scores = self.oww.predict(int16_block)
            if DEBUG and time.monotonic() > getattr(self, "_next_dbg", 0):
                self._next_dbg = time.monotonic() + 1
                word, score = max(scores.items(), key=lambda kv: kv[1], default=("-", 0.0))
                print("DBG %.2f %s" % (score, word), file=sys.stderr, flush=True)
            for word, score in scores.items():
                if word in self.oww_names and score >= self.args.wake_threshold:
                    self.oww.reset()
                    self.state = "pending"
                    self.deadline = time.monotonic() + WAKE_CANCEL_SECONDS
                    self.wake_time = time.monotonic()
                    self.broadcast("WAKE %s %.2f" % (word, score))

    def _decode_segment(self, segment):
        text = self.decode(segment)
        if text:
            self.texts.append(text)
        if self.state == "recording":
            self.broadcast("PARTIAL " + json.dumps(" ".join(self.texts)))

    # ---- session control -------------------------------------------------

    def start(self, stop_after, timeout):
        if self.state == "recording":
            self.broadcast("ERR a session is already running")
            return
        self.stop_after = stop_after
        self.vad = Vad(stop_after) if stop_after else None
        self.blocks = []
        self.texts = []
        self.deadline = time.monotonic() + timeout if timeout else None
        self.state = "recording"

    def finish(self):
        if self.state != "recording":
            return
        self.state = "idle"
        pending = np.concatenate(self.blocks) if self.blocks else np.zeros(0, np.int16)
        self.blocks = []

        def work():
            if pending.size:
                text = self.decode(pending)
                if text:
                    self.texts.append(text)
            self.broadcast("FINAL " + json.dumps(" ".join(self.texts)))
        threading.Thread(target=work, daemon=True).start()

    # ---- run -------------------------------------------------------------

    def run(self):
        import sounddevice as sd

        def callback(indata, _frames, _when, _status):
            self.on_blocks(indata[:, 0].copy())

        self.stream = sd.InputStream(samplerate=RATE, channels=1, dtype="int16",
                                     blocksize=1280, callback=callback)
        self.stream.start()


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        send_lock = threading.Lock()
        entry = (send_lock, self.request)
        self.server.engine.clients.append(entry)
        try:
            try:
                self.wfile.write(("READY model=%s wake=%s\n" % (
                    self.server.engine.args.model,
                    self.server.engine.args.wake_model)).encode())
                self.wfile.flush()
                for line in self.rfile:
                    self.dispatch(line.decode("utf-8", "replace").strip())
            finally:
                self.server.engine.clients.remove(entry)
        except OSError:
            pass

    def dispatch(self, line):
        engine = self.server.engine
        parts = line.split()
        if not parts:
            return
        cmd = parts[0].upper()
        try:
            if cmd == "PING":
                self.wfile.write(("PONG %s %s\n" % (engine.state, time.time())).encode())
                self.wfile.flush()
            elif cmd == "WAKE" and len(parts) > 1:
                engine.wake_enabled = parts[1].upper() == "ON"
            elif cmd == "START":
                engine.start(float(parts[1]) if len(parts) > 1 else engine.stop_after,
                             float(parts[2]) if len(parts) > 2 else 0)
            elif cmd == "STOP":
                engine.finish()
            elif cmd == "WAKEWORDS":
                import glob
                names = set()
                for models_dir in [os.path.join(os.path.dirname(
                            __import__("openwakeword").__file__), "resources", "models"),
                        os.path.expanduser("~/.local/share/openwakeword/models")]:
                    for path in glob.glob(os.path.join(models_dir, "*_v*")):
                        name = os.path.basename(path).split("_v")[0]
                        if name not in {"silero", "melspectrogram", "embedding"}:
                            names.add(name)
                self.wfile.write(("WAKEWORDS " + " ".join(sorted(names)) + "\n").encode())
                self.wfile.flush()
            elif cmd == "QUIT":
                threading.Thread(target=self.server.shutdown, daemon=True).start()
            elif cmd == "TRANSCRIBE" and len(parts) > 1:
                path = line[len("TRANSCRIBE"):].strip().strip('"')
                threading.Thread(target=self.transcribe, args=(path,), daemon=True).start()
            else:
                engine.broadcast("ERR unknown command: %s" % line)
        except (ValueError, IndexError) as exc:
            engine.broadcast("ERR bad %s: %s" % (line, exc))

    def transcribe(self, path):
        engine = self.server.engine
        try:
            text = engine.decode_file(path)
            self.wfile.write(("FINAL " + json.dumps(text) + "\n").encode())
        except Exception as exc:  # keep the server alive for sessions
            self.wfile.write(("ERR %s\n" % exc).encode())
        self.wfile.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("FUNASR_MODEL", DEFAULT_MODEL))
    parser.add_argument("--wake-model", default=os.environ.get("FUNASR_WAKEWORD", "hey_jarvis"))
    parser.add_argument("--wake-threshold", type=float, default=0.5)
    parser.add_argument("--stop-after", type=float, default=1.0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0, help="0 picks a free port")
    args = parser.parse_args()

    engine = Engine(args)
    try:
        engine.run()  # open the microphone; wake word and sessions share it
    except Exception as exc:
        sys.exit("can't open microphone: %s" % exc)

    socketserver.ThreadingTCPServer.allow_reuse_address = True
    server = socketserver.ThreadingTCPServer((args.host, args.port), Handler)
    server.engine = engine
    print("PORT %d" % server.server_address[1], flush=True)
    print("listening on %s:%d" % (args.host, server.server_address[1]), file=sys.stderr, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
