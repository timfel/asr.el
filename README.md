# funasr.el

Speak, and Emacs types. `funasr-run` starts a dictation session in the
selected buffer: words appear while you are still talking, the model corrects
itself as it listens, and a pause settles the sentence — punctuated and
capitalized. Call it again to stop.

Runs fully offline on the CPU: [NVIDIA Nemotron ASR Streaming
0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) (a
cache-aware FastConformer-RNNT), int8 ONNX, 40 language locales, ~560 ms of
latency and about a quarter of a second of compute per second of speech on a
laptop CPU.

*** Setup

#+begin_src elisp
(use-package funasr
  :vc (:url "https://github.com/timfel/funasr.el" :branch "master")
  :bind ("<f12>" . funasr-run))
#+end_src

The first =funasr-run= offers to install the Python side: the uv installer is
fetched into =funasr-install-directory= (default
=~/.emacs.d/.cache/funasr/=) and used to create an isolated virtualenv (its own
Python 3.12, no PyTorch: =sherpa-onnx=, =sounddevice=, =numpy=, ~100 MB) and to
unpack the model (~650 MB) below it. Nothing outside that directory is touched;
deleting it is a complete uninstall. The uv bootstrap is verified on POSIX
shells; Windows is untested.

*** Usage

- =funasr-run= — start dictating into this buffer; call again to stop. The
  microphone belongs to the worker only between those two calls, and the worker
  exits with the session, so no orphan can keep recording.
- Shadowed text is provisional: it is what the model believes *so far*, and the
  last words may change. =funasr-after-insert-hook= runs after each settled
  sentence.
- Mode line: ⌛ = the worker is loading the model, 🎤 = recording.
- In vterm/term/eat buffers the settled text is sent to the terminal instead of
  inserted (there is no way to correct a partial in a terminal, so no partials
  are shown).

*** Options

- =funasr-language= — force the language (="en"=, ="de-DE"=); empty detects it
- =funasr-model-directory= — where =tokens.txt= and the ONNX files live
- =funasr-args= — extra worker arguments, e.g. =(list "--threads" "2")=,
  ="--device" "3"= (which microphone), or ="--stop-silence" "2.0"= (the pause
  that settles a sentence; cutting inside a sentence costs accuracy)
- =funasr-install-directory= — where uv, the virtualenv and the model live
- =funasr-before-transcription-hook= — runs before a session starts (by default
  refuses read-only buffers); errors abort the session
- =funasr-after-insert-hook= — runs after a settled sentence is inserted

*** Design notes

- The worker (=scripts/asr_stream.py=) is an ordinary child process, not a
  socket server: Emacs sends =START=/=STOP=/=QUIT= on its stdin, and the worker
  answers =READY=, =PARTIAL= and =FINAL= lines on stdout (payloads are JSON),
  with debug output on stderr into =*funasr*=. One process, no port to fight
  over, and it cannot outlive Emacs.
- =PARTIAL= carries the *whole* text of the sentence in progress, so the Elisp
  side replaces the live region instead of appending. Corrections stop at
  =FINAL=, which is append-only — that is what the model's no-rewriting contract
  looks like on this side of the pipe.
- Nemotron, and not Qwen3-ASR: =qwen-asr= only streams through its vLLM backend
  (i.e. CUDA), and its ONNX-CPU ports are offline models that want a finished
  utterance. A model trained to stream beats one bolted onto streaming, and it
  needs no separate punctuation model either.
- Tests: =emacs -batch -L . -l funasr-test.el -f ert-run-tests-batch-and-exit=,
  and =scripts/asr_stream.py --wav FILE= replays a wav through the worker itself.
