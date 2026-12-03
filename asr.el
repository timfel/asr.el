;;; asr.el --- Streaming speech input for Emacs using Nemotron ASR -*- lexical-binding: t; -*-

;; Copyright (C) 2026 Tim Felgentreff

;; Author: Tim Felgentreff <tim@felty.org>
;; URL: https://github.com/timfel/asr.el
;; Version: 0.2.2
;; Package-Requires: ((emacs "27.1"))

;; This file is NOT part of GNU Emacs.

;; This program is free software; you can redistribute it and/or modify
;; it under the terms of the GNU General Public License as published by
;; the Free Software Foundation, either version 3 of the License, or (at
;; your option) any later version.

;;; Commentary:

;; Speak, and Emacs types: `asr-run' starts a dictation session, words
;; land in the current buffer while you are still talking, and a pause
;; settles them into a punctuated sentence.  Call it again to stop.

;; Transcription is done by NVIDIA Nemotron ASR Streaming 0.6B (a
;; cache-aware FastConformer-RNNT) running int8 ONNX on the CPU through
;; sherpa-onnx.  It is a genuinely streaming model — one encoder pass per
;; 560ms of audio, and it never recomputes what it already heard — and it
;; punctuates and capitalizes by itself.

;; The Python worker (scripts/asr_stream.py) is an ordinary asynchronous
;; child process: Emacs tells it when to record over stdin, the worker
;; streams transcript lines back on stdout, and its debug output goes to
;; *asr*.  It holds the microphone only during a session and dies with
;; Emacs, so no orphan can keep recording, but it stays resident between
;; sessions so the model stays loaded: `asr-shutdown' lets it go.  The
;; first run offers to install
;; itself with uv into `asr-install-directory' (virtualenv plus ~650MB
;; model); nothing outside that directory is touched, and deleting it is a
;; complete uninstall.

;; Partials are corrections, not appendices: the last words of a partial can
;; be rewritten as more audio arrives, so the shadowed text you see while
;; talking is provisional and is replaced by the settled sentence at the
;; pause.  `asr-after-insert-hook' runs after each settled sentence.

;;; Code:

(require 'cl-lib)
(require 'json)

(defgroup asr nil
  "Streaming speech input using Nemotron ASR Streaming."
  :group 'external)

(defconst asr--model-name
  "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11"
  "sherpa-onnx export of nvidia/nemotron-3.5-asr-streaming-0.6b, 560ms chunks.

Swap in another streaming export to change model or latency; a streaming
Zipformer also needs \"--feature-dim\" \"80\" in `asr-args'.")

(defconst asr-install-directory
  (file-name-as-directory (locate-user-emacs-file ".cache/asr"))
  "Root of everything asr installs, with trailing slash.

Holds uv, the Python virtualenv and the models; deleting it is a complete
uninstall.")

(defconst asr-model-directory
  (expand-file-name (concat "models/" asr--model-name) asr-install-directory)
  "Directory holding tokens.txt and the encoder/decoder/joiner ONNX files.")

(defcustom asr-language ""
  "Spoken language, e.g. \"en\" or \"de-DE\"; empty string detects it automatically."
  :type 'string
  :group 'asr)

(defcustom asr-args nil
  "Extra command line arguments for the Python worker.

Useful ones: \"--threads\" \"2\", \"--stop-silence\" \"1.5\" (seconds of
silence that settle a sentence), \"--device\" \"3\" (sounddevice input
device index)."
  :type '(repeat string)
  :group 'asr)

(defcustom asr-stop-on-silence 4.0
  "Seconds of silence that end a dictation session on their own.

Sentences settle sooner than that, by the worker's --stop-silence (see
`asr-args'); this is the *finished talking* timeout, after which the
session closes by itself.  Set to nil to stop only by calling `asr-run'
again."
  :type '(choice (const :tag "Stop manually" nil) number)
  :group 'asr)

(defcustom asr-before-transcription-hook (list #'asr--check-buffer-read-only-p)
  "Hook run before a dictation session starts.

Runs in the buffer the text would be inserted into; errors abort the
session."
  :type 'hook
  :group 'asr)

(defcustom asr-after-insert-hook nil
  "Hook run after a settled sentence has been inserted."
  :type 'hook
  :group 'asr)

;;; Internals

(defvar asr--process nil
  "The Python worker, live only while the models are loaded.")
(defvar asr--session nil
  "Buffer being dictated into, or nil while no session is running.")
(defvar asr--pending nil
  "Non-nil while waiting for the worker's READY before recording.")
(defvar asr--idle-timer nil
  "Counts down `asr-stop-on-silence'; every bit of speech restarts it.")
(defvar asr--compilation-buffer nil)
(defvar asr--marker (make-marker)
  "Where the session's text starts and where the next sentence goes.")
(defvar asr--live-end (make-marker)
  "End of the provisional text of the sentence in progress.")
(defvar asr--live-text ""
  "Provisional text as displayed, kept so it can be committed verbatim.")
(defvar asr--terminal-p nil
  "Non-nil for terminal buffers, where in-place corrections are impossible.")
(defvar asr--modeline-text "")

(defun asr--venv-python ()
  "Python interpreter inside the package virtualenv."
  (expand-file-name
   (if (eq system-type 'windows-nt) "venv/Scripts/python.exe" "venv/bin/python")
   asr-install-directory))

(defun asr--script ()
  "Path of the bundled Python worker."
  (expand-file-name "scripts/asr_stream.py"
                    (file-name-directory (locate-library "asr"))))

(defun asr--installed-p ()
  "Whether the virtualenv and the unpacked model are there."
  (and (file-exists-p (asr--venv-python))
       (file-directory-p asr-model-directory)))

;;; Environment install (via uv, entirely inside `asr-install-directory')

(defun asr--install-command ()
  "Shell command bootstrapping uv, the venv, the Python deps and the model.

shortcut: verified on POSIX shells only; Windows users are on their own."
  (let* ((cache asr-install-directory)
         (models (expand-file-name "models" cache))
         (uv-dir (expand-file-name "uv" cache))
         (uv (expand-file-name "uv" uv-dir))
         (venv (directory-file-name (expand-file-name "venv" cache)))
         (py (asr--venv-python))
         (url (format "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/%s.tar.bz2"
                      asr--model-name)))
    (format (concat "mkdir -p '%s' && "
                    "curl -LsSf https://astral.sh/uv/install.sh "
                    "| env UV_INSTALL_DIR='%s' INSTALLER_NO_MODIFY_PATH=1 sh && "
                    "'%s' venv --python '3.12' '%s' && "
                    "'%s' pip install --python '%s' sherpa-onnx sounddevice numpy && "
                    "mkdir -p '%s' && cd '%s' && "
                    "test -d '%s' || (curl -fL '%s' -o model.tar.bz2 "
                    "&& tar xf model.tar.bz2 && rm model.tar.bz2)")
            cache uv-dir uv venv uv py models models
            asr--model-name url)))

(defun asr--check-install-and-run (buffer status)
  "Ensure the virtualenv and model exist before running.

BUFFER and STATUS are the compilation-finish-functions arguments; STATUS is
the made up \"asr-start\" on the initial call."
  (catch 'early-return
    (unless (string-equal "asr-start" status)
      (unless (eq buffer asr--compilation-buffer)
        (throw 'early-return nil))
      (remove-hook 'compilation-finish-functions #'asr--check-install-and-run)
      (when (string-equal "finished\n" status)
        (kill-buffer asr--compilation-buffer)))

    (cond
     ((string-equal "interrupt\n" status)
      (when (file-directory-p (expand-file-name "venv" asr-install-directory))
        (delete-directory (expand-file-name "venv" asr-install-directory) t)
        (message "asr install interrupted, removed partial virtualenv"))
      (throw 'early-return nil))

     ((string-prefix-p "exited abnormally with code" status)
      (display-buffer asr--compilation-buffer)
      (throw 'early-return nil))

     ((not (file-exists-p (asr--venv-python)))
      (if (yes-or-no-p
           (format "asr's Python environment isn't installed, set it up at %s (uses uv, downloads Python and ~650MB of models)? "
                   asr-install-directory))
          (let ((compilation-buffer-name-function (lambda (_) "*asr-compilation*")))
            (setq asr--compilation-buffer (get-buffer-create "*asr-compilation*"))
            (add-hook 'compilation-finish-functions #'asr--check-install-and-run)
            (compile (asr--install-command))
            (throw 'early-return nil))
        (error "Needs the asr Python environment")))

     (t
      (asr--start-session)))))

;;; The worker process

(defun asr--kill-stale-worker ()
  "Kill a worker left over from an earlier session, silently.

The sentinel of a process deleted this way still fires, so forget about the
process first: its sentinel must not tear down the session we are starting."
  (let ((stale asr--process))
    (setq asr--process nil)
    (when (and stale (process-live-p stale))
      (delete-process stale))))

(defun asr--ensure-process ()
  "Start the Python worker, which reports READY once the model is loaded."
  (unless (asr--installed-p)
    (error "Needs the asr Python environment; run `asr-run' to install it"))
  (if (and asr--process (process-live-p asr--process))
      ;; the worker keeps the model loaded between sessions, see `asr-shutdown'
      (asr--begin-recording asr--process)
    (setq asr--pending t)
    (message "asr: loading model (see *asr*)")
    (with-current-buffer (get-buffer-create "*asr*") (erase-buffer))
    (asr--kill-stale-worker)
    (setq asr--process
            (make-process
             :name "asr-worker"
             :command (append
                       (list (asr--venv-python) (asr--script)
                             "--model-dir" asr-model-directory
                             "--language" asr-language)
                       asr-args)
             :noquery t
             :filter #'asr--worker-filter
             :stderr (make-pipe-process :name "asr-worker-stderr"
                                        :buffer (get-buffer-create "*asr*")
                                        :noquery t)
             :sentinel #'asr--worker-sentinel))))

(defun asr--worker-sentinel (process event)
  "The worker PROCESS ended with EVENT: commit the provisional text and reset."
  (when (memq (process-status process) '(exit signal))
    (when (eq process asr--process)
      (when (and asr--session (marker-buffer asr--marker))
        (with-current-buffer (marker-buffer asr--marker)
          (when (and (not asr--terminal-p) (not (string-empty-p asr--live-text)))
            (asr--remove-live)
            (save-excursion
              (with-silent-modifications
                (goto-char asr--marker)
                (asr--insert-separator)
                (insert asr--live-text))))))
      (setq asr--process nil)
      (message "asr: worker stopped unexpectedly (%s), see *asr*"
               (string-trim event))
      (asr--end-session))))

;;; Live insertion

(defun asr--check-buffer-read-only-p ()
  "Error out if the current buffer is read-only."
  (when buffer-read-only
    (error "Buffer is read-only, can't insert voice text here")))

(defun asr--insert-text (text)
  "Insert settled transcribed TEXT into the current buffer, terminal-safely."
  (cond
   ((and (eq major-mode 'vterm-mode) (fboundp 'vterm-send-string)) (vterm-send-string text))
   ((and (eq major-mode 'term-mode) (fboundp 'term-send-raw-string)) (term-send-raw-string text))
   ((and (eq major-mode 'eat-mode) (fboundp 'eat-term-send-string) (boundp 'eat-terminal) eat-terminal)
    (eat-term-send-string eat-terminal text))
   (t (insert text))))

(defun asr--remove-live ()
  "Delete the provisional text; the marker pair must go together."
  (when (and (marker-buffer asr--marker) (marker-buffer asr--live-end))
    (with-current-buffer (marker-buffer asr--marker)
      (with-silent-modifications
        (delete-region asr--marker asr--live-end))))
  (set-marker asr--live-end nil)
  (setq asr--live-text ""))

(defun asr--insert-separator ()
  "Separate the sentence from whatever precedes it, if it needs one."
  (when (and (> (point) (point-min))
             (not (memq (char-before) '(?\s ?\n ?\t))))
    (insert " ")))

(defun asr--end-of-dictated-text ()
  "Leave the marker after the text just inserted, pointing at the next one.

The insertion type keeps the marker in front of text he types there himself,
so that the next sentence lands after his typing, not in the middle of it.
Point ends up after the inserted text as well, so typing continues there."
  (set-marker asr--marker (point))
  (set-marker-insertion-type asr--marker t))

(defun asr--live-update (text)
  "Show TEXT as the provisional text of the sentence in progress.

Replaces the previous provisional text: a streaming model corrects the last
words it produced while it keeps listening."
  (when (and asr--session (not asr--terminal-p) (marker-buffer asr--marker))
    (asr--activity)
    (with-current-buffer (marker-buffer asr--marker)
      (asr--remove-live)
      ;; while provisional text hangs off the marker it has to stay behind it,
      ;; otherwise there is nothing left to replace on the next update
      (set-marker-insertion-type asr--marker nil)
      (with-silent-modifications
        (goto-char asr--marker)
        (asr--insert-separator)
        (insert (propertize text 'face 'shadow))
        (set-marker asr--live-end (point))
        (setq asr--live-text text)))))

(defun asr--commit (text)
  "Replace the provisional text with the settled sentence TEXT.

Point ends up after TEXT, as with the provisional text, so typing continues
where dictation left off."
  (when (and (marker-buffer asr--marker) (not (string-empty-p (string-trim text))))
    (asr--activity)
    (with-current-buffer (marker-buffer asr--marker)
      (asr--remove-live)
      (goto-char asr--marker)
      (asr--insert-separator)
      (asr--insert-text text)
      (asr--end-of-dictated-text)
      (run-hooks 'asr-after-insert-hook)))
  (asr--remove-live)
  (unless asr--session
    (set-marker asr--marker nil))) ; that was the tail of an already stopped session

;;; Session

(defun asr--activity ()
  "Restart the auto-stop countdown, since something was just transcribed."
  (when asr--idle-timer (cancel-timer asr--idle-timer))
  (setq asr--idle-timer
        (and asr--session asr-stop-on-silence
             (run-with-timer asr-stop-on-silence nil #'asr--idle-stop))))

(defun asr--begin-recording (process)
  "Tell the worker PROCESS to open the microphone and start dictating."
  (asr--modeline-update)
  (message "asr: 🎤 go ahead")
  (asr--activity)
  (process-send-string process "START\n"))

(defun asr--idle-stop ()
  "Stop recording because the pause got long enough to count as finished."
  (setq asr--idle-timer nil)
  (when asr--session
    (asr--stop-session)
    (message "asr: stopped after %s seconds of silence" asr-stop-on-silence)))

(defun asr--end-session ()
  "Drop the session's markers and refresh the mode line."
  (when asr--idle-timer
    (cancel-timer asr--idle-timer)
    (setq asr--idle-timer nil))
  (asr--remove-live)
  (set-marker asr--marker nil)
  (setq asr--session nil
        asr--pending nil
        asr--terminal-p nil)
  (asr--modeline-update))

(defun asr--stop-session ()
  "Tell the worker to stop recording; it keeps the model loaded for next time."
  (when asr--process (process-send-string asr--process "STOP\n"))
  (setq asr--session nil)
  (asr--remove-live)          ; the FINAL for the tail lands after this
  (asr--modeline-update))

;;; Line protocol: a command word, plus one JSON value where there is a payload

(defun asr--each-line (process string callback)
  "Run CALLBACK on each complete line of process output STRING.

Keeps any partial tail line on the process until it completes."
  (let* ((partial (concat (or (process-get process 'partial) "") string))
         (lines (split-string partial "\n" t)))
    (if (string-suffix-p "\n" partial)
        (setq partial "")
      (setq partial (or (car (last lines)) ""))
      (setq lines (butlast lines)))
    (process-put process 'partial partial)
    (dolist (line lines)
      (funcall callback line))))

(defun asr--worker-filter (process output)
  "Handle protocol OUTPUT of the worker PROCESS."
  (asr--each-line
   process output
   (lambda (line)
     (condition-case nil
         (cond
          ((string-match "\\`READY" line)
           (when asr--pending
             (setq asr--pending nil)
             (asr--begin-recording process)))
          ((string-match "\\`PARTIAL " line)
           (asr--live-update (json-read-from-string (substring line 8))))
          ((string-match "\\`FINAL " line)
           (asr--commit (json-read-from-string (substring line 6))))
          ((string-match "\\`ERR " line)
           (message "asr: %s" (json-read-from-string (substring line 4)))))
       (error (message "asr: bad line %S" line))))))

;;; Mode line

(defun asr--modeline-update ()
  "Keep the mode line entry (and its registration) in sync."
  (let ((entry '(:eval asr--modeline-text)))
    (setq asr--modeline-text
          (cond (asr--pending (propertize " ⌛" 'face 'shadow))
                (asr--session (propertize " 🎤" 'face 'font-lock-warning-face))
                (t "")))
    (if asr--process
        (cl-pushnew entry global-mode-string :test #'equal)
      (setq global-mode-string (remove entry global-mode-string)))
    (force-mode-line-update t)))

;;; Entry point

;;;###autoload
(defun asr-run ()
  "Start a dictation session, streaming transcription into this buffer.

Words appear while you speak them and are corrected as the model changes its
mind, settling into punctuated sentences at your pauses; point stays after
the text, so typing continues where dictation left off.  Call it again to
stop, or just stop talking for `asr-stop-on-silence' seconds.  The worker
holds the microphone only during a session but stays resident with the model
loaded in between, so repeat sessions start immediately; see
`asr-shutdown'.  When the Python environment isn't installed yet, offers
to install it first."
  (interactive)
  (cond
   ((and asr--session (process-live-p asr--process))
    (asr--stop-session)
    (message "asr: stopped"))
   ((and (buffer-live-p asr--compilation-buffer)
         (process-live-p (get-buffer-process asr--compilation-buffer)))
    (interrupt-process (get-buffer-process asr--compilation-buffer)))
   (t
    (run-hooks 'asr-before-transcription-hook)
    (setq asr--session (current-buffer)
          asr--terminal-p (memq major-mode '(vterm-mode term-mode eat-mode)))
    (asr--end-of-dictated-text)
    (set-marker asr--live-end nil)
    (setq asr--live-text "")
    (condition-case err
        (if (asr--installed-p)
            (asr--start-session)
          (asr--check-install-and-run nil "asr-start"))
      (error
       (asr--end-session)
       (signal (car err) (cdr err)))))))

(defun asr--start-session ()
  "Start the worker so it reports READY and we can begin recording."
  (asr--ensure-process)
  (asr--modeline-update))

;;;###autoload
(defun asr-shutdown ()
  "Release the microphone and let the worker go.

It sits on roughly a gigabyte of memory while it keeps the model loaded; the
next `asr-run' after this one takes a moment to reload it.  A worker that
is never shut down politely dies with Emacs, and closes the microphone as it
goes."
  (interactive)
  (when asr--session (asr--stop-session))
  (if (and asr--process (process-live-p asr--process))
      (progn (process-send-string asr--process "QUIT\n")
             (message "asr: worker shut down"))
    (message "asr: nothing to shut down")))

(provide 'asr)
;;; asr.el ends here
