#!/usr/bin/env python3
"""faster-whisper backend for whisper.el.

Subcommands used by whisper.el (see the `whisper-backend' option):

  record OUT.wav [--stop-after S] [--timeout N]
      Record microphone to a 16kHz mono wav file.  With --stop-after,
      silero-vad stops the recording once that many seconds of silence
      follow speech.
  transcribe IN.wav --model M --language L [--translate]
      Transcribe with faster-whisper, print text to stdout.
  wakeword MODEL [--threshold T]
      Print "WAKE <word> <score>" lines when openwakeword hears MODEL.
  wakeword-models
      List wake word models available in this environment.
"""

import argparse
import os
import signal
import sys
import threading
import time
import wave

import numpy as np

RATE = 16000

# whisper.cpp model names mapped to their CTranslate2 conversions on
# Hugging Face; a repo id containing '/' is passed through untouched.
CT2_MODELS = {
    "tiny": "guillaumekln/faster-whisper-tiny",
    "tiny.en": "guillaumekln/faster-whisper-tiny.en",
    "base": "guillaumekln/faster-whisper-base",
    "base.en": "guillaumekln/faster-whisper-base.en",
    "small": "guillaumekln/faster-whisper-small",
    "small.en": "guillaumekln/faster-whisper-small.en",
    "medium": "guillaumekln/faster-whisper-medium",
    "medium.en": "guillaumekln/faster-whisper-medium.en",
    "large": "guillaumekln/faster-whisper-large-v2",
    "large-v1": "guillaumekln/faster-whisper-large-v2",
    "large-v2": "guillaumekln/faster-whisper-large-v2",
    "large-v3": "Systran/faster-whisper-large-v3",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}


def resolve_model(name):
    if name in CT2_MODELS:
        return CT2_MODELS[name]
    if "/" in name:
        return name
    sys.exit("Model %r not known to the faster-whisper backend; use one of: %s "
             "(or a Hugging Face repo id containing '/')"
             % (name, ", ".join(sorted(CT2_MODELS))))


class Vad:
    """silero-vad end pointer: knows when speech has ended."""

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


def cmd_record(args):
    import sounddevice as sd

    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())

    vad = Vad(args.stop_after) if args.stop_after else None
    blocks = []
    start = time.monotonic()
    deadline = start + (args.timeout if args.timeout else float("inf"))
    # shortcut: without a spoken word the session dies after this many
    # seconds; upgrade to a configurable option if that ever bites
    quiet_deadline = start + 30

    def callback(indata, _frames, _time, _status):
        if stop.is_set():
            return
        block = indata[:, 0].copy()
        blocks.append(block)
        if vad:
            if vad.feed(block):
                stop.set()
            elif not vad.started and time.monotonic() > quiet_deadline:
                stop.set()
        if time.monotonic() > deadline:
            stop.set()

    try:
        with sd.InputStream(samplerate=RATE, channels=1, dtype="int16",
                            callback=callback):
            while not stop.is_set():
                time.sleep(0.05)
    except Exception as exc:
        sys.exit("can't open microphone: %s" % exc)

    audio = np.concatenate(blocks) if blocks else np.zeros(0, np.int16)
    if audio.size < RATE // 4:  # too short chokes faster-whisper; pad silence
        audio = np.concatenate([audio, np.zeros(RATE // 4 - audio.size, np.int16)])
    with wave.open(args.output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(audio.tobytes())
    os.chmod(args.output, 0o600)


def cmd_transcribe(args):
    from faster_whisper import WhisperModel

    model_id = resolve_model(args.model)
    try:
        model = WhisperModel(model_id, device="cuda", compute_type="float16")
    except Exception:
        model = WhisperModel(model_id, device="cpu", compute_type="int8")
    segments, _info = model.transcribe(
        args.input,
        task="translate" if args.translate else "transcribe",
        language=None if args.language == "auto" else args.language)
    print(" ".join(s.text.strip() for s in segments if s.text.strip()), flush=True)


def oww_model(name):
    import glob
    import inspect
    import openwakeword
    from openwakeword.model import Model

    files = []
    for models_dir in oww_model_dirs(openwakeword):
        files += sorted(glob.glob(os.path.join(models_dir, "%s_v*" % name)))
    if not files:
        sys.exit("No wake word model %r; see `whisper-wakeword-list-models'" % name)

    params = inspect.signature(Model.__init__).parameters
    if "wakeword_model_paths" in params:  # openwakeword <= 0.4
        return Model(wakeword_model_paths=files)
    return Model(wakeup_models=[name])


def oww_model_dirs(openwakeword):
    return [os.path.join(os.path.dirname(openwakeword.__file__), "resources", "models"),
            os.path.expanduser("~/.local/share/openwakeword/models")]


def cmd_wakeword(args):
    import sounddevice as sd

    oww = oww_model(args.model)
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())

    def callback(indata, _frames, _time, _status):
        for word, score in oww.predict(indata[:, 0].copy()).items():
            if score >= args.threshold:
                oww.reset()
                print("WAKE %s %.2f" % (word, score), flush=True)

    try:
        # openwakeword wants 1280 int16 samples (80ms) at 16kHz per predict
        with sd.InputStream(samplerate=RATE, channels=1, dtype="int16",
                            blocksize=1280, callback=callback):
            print("READY", flush=True)
            while not stop.is_set():
                time.sleep(0.1)
    except Exception as exc:
        sys.exit("can't open microphone: %s" % exc)


def cmd_wakeword_models(_args):
    import glob
    import openwakeword

    names = set()
    shared = {"silero", "melspectrogram", "embedding"}  # feature models, not wake words
    for models_dir in oww_model_dirs(openwakeword):
        for path in glob.glob(os.path.join(models_dir, "*_v*")):
            name = os.path.basename(path).split("_v")[0]
            if name not in shared:
                names.add(name)
    print("\n".join(sorted(names)))


def main():
    parser = argparse.ArgumentParser(prog=__name__, description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    record = sub.add_parser("record", help="record microphone to wav")
    record.add_argument("output")
    record.add_argument("--stop-after", type=float,
                        help="seconds of silence that end the recording (silero-vad)")
    record.add_argument("--timeout", type=float,
                        help="hard limit on the recording length")
    record.set_defaults(func=cmd_record)

    transcribe = sub.add_parser("transcribe", help="transcribe wav with faster-whisper")
    transcribe.add_argument("input")
    transcribe.add_argument("--model", required=True)
    transcribe.add_argument("--language", default="auto")
    transcribe.add_argument("--translate", action="store_true")
    transcribe.set_defaults(func=cmd_transcribe)

    wakeword = sub.add_parser("wakeword", help="listen for a wake word on stdout")
    wakeword.add_argument("model")
    wakeword.add_argument("--threshold", type=float, default=0.5)
    wakeword.set_defaults(func=cmd_wakeword)

    models = sub.add_parser("wakeword-models", help="list available wake word models")
    models.set_defaults(func=cmd_wakeword_models)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
