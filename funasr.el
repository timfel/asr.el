;;; funasr.el --- Streaming speech input for Emacs using Nemotron ASR -*- lexical-binding: t; -*-

;; Copyright (C) 2026 Tim Felgentreff

;; Author: Tim Felgentreff <tim@felty.org>
;; URL: https://github.com/timfel/funasr.el
;; Version: 0.2.2
;; Package-Requires: ((emacs "27.1"))

;; This file is NOT part of GNU Emacs.

;; This program is free software; you can redistribute it and/or modify
;; it under the terms of the GNU General Public License as published by
;; the Free Software Foundation, either version 3 of the License, or (at
;; your option) any later version.

;;; Commentary:

;; Speak, and Emacs types: `funasr-run' starts a dictation session, words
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
;; *funasr*.  It holds the microphone only during a session and dies with
;; Emacs, so no orphan can keep recording, but it stays resident between
;; sessions so the model stays loaded: `funasr-shutdown' lets it go.  The
;; first run offers to install
;; itself with uv into `funasr-install-directory' (virtualenv plus ~650MB
;; model); nothing outside that directory is touched, and deleting it is a
;; complete uninstall.

;; Partials are corrections, not appendices: the last words of a partial can
;; be rewritten as more audio arrives, so the shadowed text you see while
;; talking is provisional and is replaced by the settled sentence at the
;; pause.  `funasr-after-insert-hook' runs after each settled sentence.

;;; Code:

(require 'cl-lib)
(require 'json)

(defgroup funasr nil
  "Streaming speech input using Nemotron ASR Streaming."
  :group 'external)

(defconst funasr--model-name
  "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11"
  "sherpa-onnx export of nvidia/nemotron-3.5-asr-streaming-0.6b, 560ms chunks.

Swap in another streaming export to change model or latency; a streaming
Zipformer also needs \"--feature-dim\" \"80\" in `funasr-args'.")

(defconst funasr-install-directory
  (file-name-as-directory (locate-user-emacs-file ".cache/funasr"))
  "Root of everything funasr installs, with trailing slash.

Holds uv, the Python virtualenv and the models; deleting it is a complete
uninstall.")

(defconst funasr-model-directory
  (expand-file-name (concat "models/" funasr--model-name) funasr-install-directory)
  "Directory holding tokens.txt and the encoder/decoder/joiner ONNX files.")

(defcustom funasr-language ""
  "Spoken language, e.g. \"en\" or \"de-DE\"; empty string detects it automatically."
  :type 'string
  :group 'funasr)

(defcustom funasr-args nil
  "Extra command line arguments for the Python worker.

Useful ones: \"--threads\" \"2\", \"--stop-silence\" \"1.5\" (seconds of
silence that settle a sentence), \"--device\" \"3\" (sounddevice input
device index)."
  :type '(repeat string)
  :group 'funasr)

(defcustom funasr-stop-on-silence 4.0
  "Seconds of silence that end a dictation session on their own.

Sentences settle sooner than that, by the worker's --stop-silence (see
`funasr-args'); this is the *finished talking* timeout, after which the
session closes by itself.  Set to nil to stop only by calling `funasr-run'
again."
  :type '(choice (const :tag "Stop manually" nil) number)
  :group 'funasr)

(defcustom funasr-before-transcription-hook (list #'funasr--check-buffer-read-only-p)
  "Hook run before a dictation session starts.

Runs in the buffer the text would be inserted into; errors abort the
session."
  :type 'hook
  :group 'funasr)

(defcustom funasr-after-insert-hook nil
  "Hook run after a settled sentence has been inserted."
  :type 'hook
  :group 'funasr)

;;; Internals

(defvar funasr--process nil
  "The Python worker, live only while the models are loaded.")
(defvar funasr--session nil
  "Buffer being dictated into, or nil while no session is running.")
(defvar funasr--pending nil
  "Non-nil while waiting for the worker's READY before recording.")
(defvar funasr--idle-timer nil
  "Counts down `funasr-stop-on-silence'; every bit of speech restarts it.")
(defvar funasr--compilation-buffer nil)
(defvar funasr--marker (make-marker)
  "Where the session's text starts and where the next sentence goes.")
(defvar funasr--live-end (make-marker)
  "End of the provisional text of the sentence in progress.")
(defvar funasr--live-text ""
  "Provisional text as displayed, kept so it can be committed verbatim.")
(defvar funasr--terminal-p nil
  "Non-nil for terminal buffers, where in-place corrections are impossible.")
(defvar funasr--modeline-text "")

(defun funasr--venv-python ()
  "Python interpreter inside the package virtualenv."
  (expand-file-name
   (if (eq system-type 'windows-nt) "venv/Scripts/python.exe" "venv/bin/python")
   funasr-install-directory))

(defun funasr--script ()
  "Path of the bundled Python worker."
  (expand-file-name "scripts/asr_stream.py"
                    (file-name-directory (locate-library "funasr"))))

(defun funasr--installed-p ()
  "Whether the virtualenv and the unpacked model are there."
  (and (file-exists-p (funasr--venv-python))
       (file-directory-p funasr-model-directory)))

;;; Environment install (via uv, entirely inside `funasr-install-directory')

(defun funasr--install-command ()
  "Shell command bootstrapping uv, the venv, the Python deps and the model.

shortcut: verified on POSIX shells only; Windows users are on their own."
  (let* ((cache funasr-install-directory)
         (models (expand-file-name "models" cache))
         (uv-dir (expand-file-name "uv" cache))
         (uv (expand-file-name "uv" uv-dir))
         (venv (directory-file-name (expand-file-name "venv" cache)))
         (py (funasr--venv-python))
         (url (format "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/%s.tar.bz2"
                      funasr--model-name)))
    (format (concat "mkdir -p '%s' && "
                    "curl -LsSf https://astral.sh/uv/install.sh "
                    "| env UV_INSTALL_DIR='%s' INSTALLER_NO_MODIFY_PATH=1 sh && "
                    "'%s' venv --python '3.12' '%s' && "
                    "'%s' pip install --python '%s' sherpa-onnx sounddevice numpy && "
                    "mkdir -p '%s' && cd '%s' && "
                    "test -d '%s' || (curl -fL '%s' -o model.tar.bz2 "
                    "&& tar xf model.tar.bz2 && rm model.tar.bz2)")
            cache uv-dir uv venv uv py models models
            funasr--model-name url)))

(defun funasr--check-install-and-run (buffer status)
  "Ensure the virtualenv and model exist before running.

BUFFER and STATUS are the compilation-finish-functions arguments; STATUS is
the made up \"funasr-start\" on the initial call."
  (catch 'early-return
    (unless (string-equal "funasr-start" status)
      (unless (eq buffer funasr--compilation-buffer)
        (throw 'early-return nil))
      (remove-hook 'compilation-finish-functions #'funasr--check-install-and-run)
      (when (string-equal "finished\n" status)
        (kill-buffer funasr--compilation-buffer)))

    (cond
     ((string-equal "interrupt\n" status)
      (when (file-directory-p (expand-file-name "venv" funasr-install-directory))
        (delete-directory (expand-file-name "venv" funasr-install-directory) t)
        (message "funasr install interrupted, removed partial virtualenv"))
      (throw 'early-return nil))

     ((string-prefix-p "exited abnormally with code" status)
      (display-buffer funasr--compilation-buffer)
      (throw 'early-return nil))

     ((not (file-exists-p (funasr--venv-python)))
      (if (yes-or-no-p
           (format "funasr's Python environment isn't installed, set it up at %s (uses uv, downloads Python and ~650MB of models)? "
                   funasr-install-directory))
          (let ((compilation-buffer-name-function (lambda (_) "*funasr-compilation*")))
            (setq funasr--compilation-buffer (get-buffer-create "*funasr-compilation*"))
            (add-hook 'compilation-finish-functions #'funasr--check-install-and-run)
            (compile (funasr--install-command))
            (throw 'early-return nil))
        (error "Needs the funasr Python environment")))

     (t
      (funasr--start-session)))))

;;; The worker process

(defun funasr--kill-stale-worker ()
  "Kill a worker left over from an earlier session, silently.

The sentinel of a process deleted this way still fires, so forget about the
process first: its sentinel must not tear down the session we are starting."
  (let ((stale funasr--process))
    (setq funasr--process nil)
    (when (and stale (process-live-p stale))
      (delete-process stale))))

(defun funasr--ensure-process ()
  "Start the Python worker, which reports READY once the model is loaded."
  (unless (funasr--installed-p)
    (error "Needs the funasr Python environment; run `funasr-run' to install it"))
  (if (and funasr--process (process-live-p funasr--process))
      ;; the worker keeps the model loaded between sessions, see `funasr-shutdown'
      (funasr--begin-recording funasr--process)
    (setq funasr--pending t)
    (message "funasr: loading model (see *funasr*)")
    (with-current-buffer (get-buffer-create "*funasr*") (erase-buffer))
    (funasr--kill-stale-worker)
    (setq funasr--process
            (make-process
             :name "funasr-worker"
             :command (append
                       (list (funasr--venv-python) (funasr--script)
                             "--model-dir" funasr-model-directory
                             "--language" funasr-language)
                       funasr-args)
             :noquery t
             :filter #'funasr--worker-filter
             :stderr (make-pipe-process :name "funasr-worker-stderr"
                                        :buffer (get-buffer-create "*funasr*")
                                        :noquery t)
             :sentinel #'funasr--worker-sentinel))))

(defun funasr--worker-sentinel (process event)
  "The worker PROCESS ended with EVENT: commit the provisional text and reset."
  (when (memq (process-status process) '(exit signal))
    (when (eq process funasr--process)
      (when (and funasr--session (marker-buffer funasr--marker))
        (with-current-buffer (marker-buffer funasr--marker)
          (when (and (not funasr--terminal-p) (not (string-empty-p funasr--live-text)))
            (funasr--remove-live)
            (save-excursion
              (with-silent-modifications
                (goto-char funasr--marker)
                (funasr--insert-separator)
                (insert funasr--live-text))))))
      (setq funasr--process nil)
      (message "funasr: worker stopped unexpectedly (%s), see *funasr*"
               (string-trim event))
      (funasr--end-session))))

;;; Live insertion

(defun funasr--check-buffer-read-only-p ()
  "Error out if the current buffer is read-only."
  (when buffer-read-only
    (error "Buffer is read-only, can't insert voice text here")))

(defun funasr--insert-text (text)
  "Insert settled transcribed TEXT into the current buffer, terminal-safely."
  (cond
   ((and (eq major-mode 'vterm-mode) (fboundp 'vterm-send-string)) (vterm-send-string text))
   ((and (eq major-mode 'term-mode) (fboundp 'term-send-raw-string)) (term-send-raw-string text))
   ((and (eq major-mode 'eat-mode) (fboundp 'eat-term-send-string) (boundp 'eat-terminal) eat-terminal)
    (eat-term-send-string eat-terminal text))
   (t (insert text))))

(defun funasr--remove-live ()
  "Delete the provisional text; the marker pair must go together."
  (when (and (marker-buffer funasr--marker) (marker-buffer funasr--live-end))
    (with-current-buffer (marker-buffer funasr--marker)
      (with-silent-modifications
        (delete-region funasr--marker funasr--live-end))))
  (set-marker funasr--live-end nil)
  (setq funasr--live-text ""))

(defun funasr--insert-separator ()
  "Separate the sentence from whatever precedes it, if it needs one."
  (when (and (> (point) (point-min))
             (not (memq (char-before) '(?\s ?\n ?\t))))
    (insert " ")))

(defun funasr--end-of-dictated-text ()
  "Leave the marker after the text just inserted, pointing at the next one.

The insertion type keeps the marker in front of text he types there himself,
so that the next sentence lands after his typing, not in the middle of it.
Point ends up after the inserted text as well, so typing continues there."
  (set-marker funasr--marker (point))
  (set-marker-insertion-type funasr--marker t))

(defun funasr--live-update (text)
  "Show TEXT as the provisional text of the sentence in progress.

Replaces the previous provisional text: a streaming model corrects the last
words it produced while it keeps listening."
  (when (and funasr--session (not funasr--terminal-p) (marker-buffer funasr--marker))
    (funasr--activity)
    (with-current-buffer (marker-buffer funasr--marker)
      (funasr--remove-live)
      ;; while provisional text hangs off the marker it has to stay behind it,
      ;; otherwise there is nothing left to replace on the next update
      (set-marker-insertion-type funasr--marker nil)
      (with-silent-modifications
        (goto-char funasr--marker)
        (funasr--insert-separator)
        (insert (propertize text 'face 'shadow))
        (set-marker funasr--live-end (point))
        (setq funasr--live-text text)))))

(defun funasr--commit (text)
  "Replace the provisional text with the settled sentence TEXT.

Point ends up after TEXT, as with the provisional text, so typing continues
where dictation left off."
  (when (and (marker-buffer funasr--marker) (not (string-empty-p (string-trim text))))
    (funasr--activity)
    (with-current-buffer (marker-buffer funasr--marker)
      (funasr--remove-live)
      (goto-char funasr--marker)
      (funasr--insert-separator)
      (funasr--insert-text text)
      (funasr--end-of-dictated-text)
      (run-hooks 'funasr-after-insert-hook)))
  (funasr--remove-live)
  (unless funasr--session
    (set-marker funasr--marker nil))) ; that was the tail of an already stopped session

;;; Session

(defun funasr--activity ()
  "Restart the auto-stop countdown, since something was just transcribed."
  (when funasr--idle-timer (cancel-timer funasr--idle-timer))
  (setq funasr--idle-timer
        (and funasr--session funasr-stop-on-silence
             (run-with-timer funasr-stop-on-silence nil #'funasr--idle-stop))))

(defun funasr--begin-recording (process)
  "Tell the worker PROCESS to open the microphone and start dictating."
  (funasr--modeline-update)
  (message "funasr: 🎤 go ahead")
  (funasr--activity)
  (process-send-string process "START\n"))

(defun funasr--idle-stop ()
  "Stop recording because the pause got long enough to count as finished."
  (setq funasr--idle-timer nil)
  (when funasr--session
    (funasr--stop-session)
    (message "funasr: stopped after %s seconds of silence" funasr-stop-on-silence)))

(defun funasr--end-session ()
  "Drop the session's markers and refresh the mode line."
  (when funasr--idle-timer
    (cancel-timer funasr--idle-timer)
    (setq funasr--idle-timer nil))
  (funasr--remove-live)
  (set-marker funasr--marker nil)
  (setq funasr--session nil
        funasr--pending nil
        funasr--terminal-p nil)
  (funasr--modeline-update))

(defun funasr--stop-session ()
  "Tell the worker to stop recording; it keeps the model loaded for next time."
  (when funasr--process (process-send-string funasr--process "STOP\n"))
  (setq funasr--session nil)
  (funasr--remove-live)          ; the FINAL for the tail lands after this
  (funasr--modeline-update))

;;; Line protocol: a command word, plus one JSON value where there is a payload

(defun funasr--each-line (process string callback)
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

(defun funasr--worker-filter (process output)
  "Handle protocol OUTPUT of the worker PROCESS."
  (funasr--each-line
   process output
   (lambda (line)
     (condition-case nil
         (cond
          ((string-match "\\`READY" line)
           (when funasr--pending
             (setq funasr--pending nil)
             (funasr--begin-recording process)))
          ((string-match "\\`PARTIAL " line)
           (funasr--live-update (json-read-from-string (substring line 8))))
          ((string-match "\\`FINAL " line)
           (funasr--commit (json-read-from-string (substring line 6))))
          ((string-match "\\`ERR " line)
           (message "funasr: %s" (json-read-from-string (substring line 4)))))
       (error (message "funasr: bad line %S" line))))))

;;; Mode line

(defun funasr--modeline-update ()
  "Keep the mode line entry (and its registration) in sync."
  (let ((entry '(:eval funasr--modeline-text)))
    (setq funasr--modeline-text
          (cond (funasr--pending (propertize " ⌛" 'face 'shadow))
                (funasr--session (propertize " 🎤" 'face 'font-lock-warning-face))
                (t "")))
    (if funasr--process
        (cl-pushnew entry global-mode-string :test #'equal)
      (setq global-mode-string (remove entry global-mode-string)))
    (force-mode-line-update t)))

;;; Entry point

;;;###autoload
(defun funasr-run ()
  "Start a dictation session, streaming transcription into this buffer.

Words appear while you speak them and are corrected as the model changes its
mind, settling into punctuated sentences at your pauses; point stays after
the text, so typing continues where dictation left off.  Call it again to
stop, or just stop talking for `funasr-stop-on-silence' seconds.  The worker
holds the microphone only during a session but stays resident with the model
loaded in between, so repeat sessions start immediately; see
`funasr-shutdown'.  When the Python environment isn't installed yet, offers
to install it first."
  (interactive)
  (cond
   ((and funasr--session (process-live-p funasr--process))
    (funasr--stop-session)
    (message "funasr: stopped"))
   ((and (buffer-live-p funasr--compilation-buffer)
         (process-live-p (get-buffer-process funasr--compilation-buffer)))
    (interrupt-process (get-buffer-process funasr--compilation-buffer)))
   (t
    (run-hooks 'funasr-before-transcription-hook)
    (setq funasr--session (current-buffer)
          funasr--terminal-p (memq major-mode '(vterm-mode term-mode eat-mode)))
    (funasr--end-of-dictated-text)
    (set-marker funasr--live-end nil)
    (setq funasr--live-text "")
    (condition-case err
        (if (funasr--installed-p)
            (funasr--start-session)
          (funasr--check-install-and-run nil "funasr-start"))
      (error
       (funasr--end-session)
       (signal (car err) (cdr err)))))))

(defun funasr--start-session ()
  "Start the worker so it reports READY and we can begin recording."
  (funasr--ensure-process)
  (funasr--modeline-update))

;;;###autoload
(defun funasr-shutdown ()
  "Release the microphone and let the worker go.

It sits on roughly a gigabyte of memory while it keeps the model loaded; the
next `funasr-run' after this one takes a moment to reload it.  A worker that
is never shut down politely dies with Emacs, and closes the microphone as it
goes."
  (interactive)
  (when funasr--session (funasr--stop-session))
  (if (and funasr--process (process-live-p funasr--process))
      (progn (process-send-string funasr--process "QUIT\n")
             (message "funasr: worker shut down"))
    (message "funasr: nothing to shut down")))

(provide 'funasr)
;;; funasr.el ends here
