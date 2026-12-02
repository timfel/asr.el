# funasr.el

Speak, and Emacs types. `funasr-wakeword-mode` keeps listening for a wake
word (openwakeword); when you say it, the package records your speech,
segments it at pauses (silero-vad), transcribes every sentence with
Alibaba's [[https://github.com/modelscope/FunASR][FunASR]] [[https://huggingface.co/funasr/paraformer-en][paraformer-en]] model plus punctuation restoration (ct-punc),
and streams the text into your buffer as you talk.

Runs fully offline: a resident Python server keeps the models loaded
(startup cost only once), owns the microphone, and talks to Emacs over a
local socket on an auto-picked port.

*** Setup

#+begin_src elisp
(use-package funasr
  :vc (:url "https://github.com/timfel/funasr.el" :branch "master")
  :bind ("<f12>" . funasr-run)
  :config
  (funasr-wakeword-mode 1))
#+end_src

The first =funasr-wakeword-mode= (or =funasr-run=) offers to install the
Python side automatically: the uv installer is fetched into
=funasr-install-directory= (default =~/.emacs.d/.cache/funasr/=) and used
to create an isolated virtualenv (its own Python 3.12, torch CPU wheels)
with =funasr silero-vad openwakeword sounddevice numpy=. The first server
start additionally downloads ~1GB of model weights from Hugging Face (to
the same directory). Nothing outside =funasr-install-directory= is
touched; deleting it is a complete uninstall.

The uv bootstrap is verified on POSIX shells; Windows is untested.

*** Usage

- =funasr-wakeword-mode=: say the wake word (default =hey_jarvis=, see
  =funasr-wakeword-model= and =funasr-list-wakewords=) and start
  dictating into the selected buffer. The session ends when you stop
  talking (=funasr-stop-on-silence= seconds) — no key press involved.
- =funasr-run=: manual dictation; call again to stop early.
- Partial text appears as you speak (each finished sentence lands while
  you continue); the final text is punctuated.
- In vterm/term/eat buffers the text is sent to the terminal instead of
  inserted.

~ ⌛ = server loading, ~ 👂 = listening for wake word,
~ 🎤 = recording (transcribing as you speak).

*** Options

- =funasr-wakeword-model= — wake word (alexa, hey_jarvis, hey_marvin,
  hey_mycroft, timer, weather; changing restarts the server)
- =funasr-wakeword-threshold= — detection score 0..1 (default 0.5)
- =funasr-stop-on-silence= — seconds of silence that end a session
  (default 1.0; nil = stop manually with =funasr-run=)
- =funasr-install-directory= — where uv, the venv and the model caches live
- =funasr-before-transcription-hook= — runs before a session starts (by
  default refuses read-only buffers); errors abort the session
- =funasr-after-insert-hook= — runs after text is inserted

Set =FUNASR_MODEL= in the server environment to swap in another FunASR
checkpoint (e.g. =FunAudioLLM/Fun-ASR-Nano-2512= on a GPU box).

*** Design notes

- paraformer-en is offline, not a streaming checkpoint; sentence-level
  streaming (VAD segmentation + per-segment decode at ~0.03×RT on CPU) is
  the honest approximation — true frame-level partials would need a
  streaming Paraformer model.
- silero-vad is used for the end-pointer, not fsmn-vad: fsmn-vad missed
  clean 1.7s silences in testing and has no configurable end-of-speech
  window.
- The protocol (text lines: =START/STOP/TRANSCRIBE/WAKEWORDS/QUIT= in,
  =READY/WAKE/PARTIAL/FINAL/ERR= out) is documented in
  =scripts/funasr_server.py= if you want to script the server yourself.
