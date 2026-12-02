;;; funasr.el --- Streaming speech input for Emacs using Fun-ASR-Nano -*- lexical-binding: t; -*-

;; Copyright (C) 2026 Tim Felgentreff

;; Author: Tim Felgentreff <tim@felty.org>
;; URL: https://github.com/timfel/funasr.el
;; Version: 0.1.0
;; Package-Requires: ((emacs "27.1"))

;; This file is NOT part of GNU Emacs.

;; This program is free software; you can redistribute it and/or modify
;; it under the terms of the GNU General Public License as published by
;; the Free Software Foundation, either version 3 of the License, or (at
;; your option) any later version.

;;; Commentary:

;; Say a wake word and speak: your words are transcribed by the
;; Fun-ASR-Nano model (Alibaba DAMO's FunASR toolkit) and streamed into
;; the buffer as you talk, sentence by sentence.

;; `funasr-wakeword-mode' listens (openwakeword) for a wake word
;; continuously; `funasr-run' starts a dictation session by hand instead.
;; A session ends when you stop talking (`funasr-stop-on-silence') or when
;; you call `funasr-run' again.  If the wake word is unreliable, skip the
;; mode entirely and bind `funasr-run' to a key, e.g.
;; (global-set-key (kbd "<f12>") #'funasr-run).

;; The heavy lifting happens in a resident Python server
;; (scripts/funasr_server.py) that owns the microphone, keeps the models
;; loaded (no per-use startup cost) and streams partial transcriptions
;; back over TCP on an auto-picked port.  The first time you use it, the
;; uv installer is fetched into `funasr-install-directory' and used to set
;; up an isolated virtualenv (its own Python, torch CPU wheels); nothing
;; outside that directory is touched.  First start of the server also
;; downloads the Fun-ASR-Nano weights (~2GB), see the *funasr-server*
;; buffer for progress.

;;; Code:

(require 'cl-lib)
(require 'json)

(defgroup funasr nil
  "Streaming speech input using Fun-ASR-Nano."
  :group 'external)

(defvar funasr--server-process nil)

(defun funasr--set-and-restart-server (symbol value)
  "Set SYMBOL to VALUE, restarting a running server that reads it at startup."
  (set-default symbol value)
  (when (process-live-p funasr--server-process)
    (message "funasr: restarting server for new %s" symbol)
    (delete-process funasr--server-process)))

(defcustom funasr-install-directory (locate-user-emacs-file ".cache/funasr/")
  "Directory holding uv, the Python virtualenv, models and caches."
  :type 'directory
  :group 'funasr)

(defconst funasr-server-host "127.0.0.1"
  "Host running the transcription server.

The server is always local: this package starts it itself on an
auto-picked free port.")

(defcustom funasr-wakeword-model "hey_jarvis"
  "Openwakeword model to listen for.

The environment ships: alexa, hey_jarvis, hey_marvin, hey_mycroft, timer,
weather (see `funasr-list-wakewords').  Changing this restarts a running
server."
  :type 'string
  :group 'funasr
  :set #'funasr--set-and-restart-server)

(defcustom funasr-wakeword-threshold 0.5
  "Detection score between 0 and 1 at which the wake word counts as heard.

Changing this restarts a running server."
  :type 'float
  :group 'funasr
  :set #'funasr--set-and-restart-server)

(defcustom funasr-stop-on-silence 1.0
  "Seconds of silence after speech that end a dictation session.

Set to nil to stop sessions manually (call `funasr-run' again); nil also
skips loading silero-vad."
  :type '(choice (const :tag "Stop manually" nil) number)
  :group 'funasr)

(defcustom funasr-before-transcription-hook (list #'funasr--check-buffer-read-only-p)
  "Hook run before a dictation session starts.

Runs in the buffer the text would be inserted into; errors abort the
session."
  :type 'hook
  :group 'funasr)

(defcustom funasr-after-insert-hook nil
  "Hook run after transcribed text has been inserted."
  :type 'hook
  :group 'funasr)

;;; Internals

(defconst funasr--timeout 300
  "Hard cap on a dictation session, in seconds.")

(defvar funasr--session nil)
(defvar funasr--listener nil)
(defvar funasr--port nil)
(defvar funasr--wanted-connections nil)
(defvar funasr--retry-timer nil)
(defvar funasr--compilation-buffer nil)
(defvar funasr--marker (make-marker))
(defvar funasr--live-end (make-marker))
(defvar funasr--live-text ""
  "Text currently shown as in-progress, kept in sync by `funasr--live-update'.")
(defvar funasr--modeline-text "")

(defun funasr--cache-dir ()
  "Root of everything funasr installs, with trailing slash."
  (file-name-as-directory (expand-file-name funasr-install-directory)))

(defun funasr--venv-python ()
  "Python interpreter inside the package virtualenv."
  (expand-file-name
   (if (eq system-type 'windows-nt) "venv/Scripts/python.exe" "venv/bin/python")
   (funasr--cache-dir)))

(defun funasr--script ()
  "Path of the bundled transcription server script."
  (expand-file-name "scripts/funasr_server.py"
                    (file-name-directory (locate-library "funasr"))))



;;; Environment install (via uv, entirely inside `funasr-install-directory')

(defun funasr--install-command ()
  "Shell command bootstrapping uv, the venv and the Python dependencies.
shortcut: verified on POSIX shells only; Windows users are on their own."
  (let* ((cache (funasr--cache-dir))
         (uv-dir (expand-file-name "uv" cache))
         (uv (expand-file-name "uv" uv-dir))
         (venv (directory-file-name (expand-file-name "venv" cache)))
         (py (funasr--venv-python))
         (pkgs "funasr silero-vad openwakeword sounddevice numpy"))
    (format (concat "mkdir -p '%s' && "
                    "curl -LsSf https://astral.sh/uv/install.sh "
                    "| env UV_INSTALL_DIR='%s' INSTALLER_NO_MODIFY_PATH=1 sh && "
                    "env UV_TORCH_BACKEND=cpu '%s' venv --python '3.12' '%s' && "
                    "env UV_TORCH_BACKEND=cpu '%s' pip install --python '%s' %s")
            cache uv-dir uv venv uv py pkgs)))

(defun funasr--check-install-and-run (buffer status)
  "Ensure the virtualenv exists before running.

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
      (when (file-directory-p (expand-file-name "venv" (funasr--cache-dir)))
        (delete-directory (expand-file-name "venv" (funasr--cache-dir)) t)
        (message "funasr install interrupted, removed partial virtualenv"))
      (throw 'early-return nil))

     ((string-prefix-p "exited abnormally with code" status)
      (display-buffer funasr--compilation-buffer)
      (throw 'early-return nil))

     ((not (file-exists-p (funasr--venv-python)))
      (if (yes-or-no-p
           (format "funasr's Python environment isn't installed, set it up at %s (uses uv, downloads Python and packages)? "
                   (funasr--cache-dir)))
          (let ((compilation-buffer-name-function (lambda (_) "*funasr-compilation*")))
            (setq funasr--compilation-buffer (get-buffer-create "*funasr-compilation*"))
            (add-hook 'compilation-finish-functions #'funasr--check-install-and-run)
            (compile (funasr--install-command))
            (throw 'early-return nil))
        (error "Needs the funasr Python environment")))

     (t
      (funasr--start-session)))))

;;; Server

(defun funasr--ensure-server ()
  "Make sure the transcription server is up."
  (when (and funasr--port (not (process-live-p funasr--server-process)))
    (message "funasr: server died, see *funasr-server*"))
  (unless (process-live-p funasr--server-process)
    (unless (file-exists-p (funasr--venv-python))
      (error "Needs the funasr Python environment; run `funasr-run' to install it"))
    (message "funasr: starting server (first run loads a ~2GB model, see *funasr-server*)")
    (setq funasr--port nil
          funasr--server-process
          (make-process
           :name "funasr-server"
           :command `("env"
                      ,(format "HF_HOME=%s" (expand-file-name "hf" (funasr--cache-dir)))
                      ,(funasr--venv-python) ,(funasr--script)
                      "--host" ,funasr-server-host
                      "--wake-model" ,funasr-wakeword-model
                      "--wake-threshold" ,(number-to-string funasr-wakeword-threshold)
                      "--stop-after" ,(number-to-string (or funasr-stop-on-silence 0)))
           :buffer "*funasr-server*"
           :stderr (make-pipe-process :name "funasr-server-stderr"
                                      :buffer (get-buffer-create "*funasr-server*")
                                      :noquery t)
           :filter #'funasr--server-filter
           :noquery t)))
  (funasr--modeline-update))

(defun funasr--server-filter (_process output)
  "Pick the port announced in server OUTPUT."
  (when (and (null funasr--port) (string-match "PORT \\([0-9]+\\)" output))
    (setq funasr--port (string-to-number (match-string 1 output)))
    (message "funasr: server ready on port %s" funasr--port)
    (dolist (kind funasr--wanted-connections)
      (unless (process-live-p (get-process (format "funasr-%s" kind)))
        (funasr--open kind)))))

(defun funasr--shutdown-server ()
  "Quit the server process; it owns the microphone, so don't leave it running."
  (when (process-live-p funasr--server-process)
    (when funasr--port
      (ignore-errors
        (let ((proc (open-network-stream "funasr-quit" nil funasr-server-host funasr--port)))
          (unwind-protect (process-send-string proc "QUIT\n")
            (delete-process proc)))))
    (delete-process funasr--server-process))
  (setq funasr--port nil)
  (funasr--modeline-update))

;; otherwise an orphaned server keeps the microphone after Emacs exits
(add-hook 'kill-emacs-hook
          (lambda ()
            (when (process-live-p funasr--server-process)
              (delete-process funasr--server-process))))

;;; Connections

(defun funasr--wanted-p (kind)
  "Whether a connection of KIND should (still) be open."
  (memq kind funasr--wanted-connections))

(defun funasr--connect (kind)
  "Remember we want a connection of KIND and try to open it now."
  (cl-pushnew kind funasr--wanted-connections :test #'eq)
  (funasr--open kind)
  (funasr--modeline-update))

(defun funasr--open (kind)
  "Open the network connection of KIND, retrying while the server starts."
  (when (and (funasr--wanted-p kind)
             (not (process-live-p (get-process (format "funasr-%s" kind)))))
    (condition-case nil
        (let ((proc
               (make-network-process
                :name (format "funasr-%s" kind)
                :host funasr-server-host
                :service (or funasr--port (error "server not up yet"))
                :noquery t
                :filter (pcase kind ('session #'funasr--session-filter) ('listener #'funasr--listener-filter))
                :sentinel
                (lambda (process _event)
                  (pcase (process-status process)
                    ('open
                     (process-send-string
                      process
                      (if (eq kind 'session)
                          (format "START %s %d\n" (or funasr-stop-on-silence 0) funasr--timeout)
                        "WAKE ON\n")))
                    ((or 'exit 'signal)
                     (pcase kind
                       ('session (funasr--session-lost process))
                       ('listener
                        (setq funasr--listener nil)
                        (when (funasr--wanted-p 'listener)
                          (run-with-timer 2 nil #'funasr--connect 'listener))))))))))
          (pcase kind
            ('session (setq funasr--session proc))
            ('listener (setq funasr--listener proc)))
          (funasr--modeline-update))
        ;; server not listening yet (still loading models): try again shortly
        (error
       (or (not (funasr--wanted-p kind))
           funasr--retry-timer
           (setq funasr--retry-timer
                 (run-with-timer 2 nil
                   (lambda ()
                     (setq funasr--retry-timer nil)
                     (dolist (k funasr--wanted-connections) (funasr--open k))))))))))

;;; Line protocol

(defun funasr--each-line (process string callback)
  "Run CALLBACK on each complete line of network STRING for PROCESS.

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

;;; Live insertion

(defun funasr--check-buffer-read-only-p ()
  "Error out if the current buffer is read-only."
  (when buffer-read-only
    (error "Buffer is read-only, can't insert voice text here")))

(defun funasr--insert-text (text)
  "Insert transcribed TEXT into the current buffer, terminal-safely."
  (cond
   ((and (eq major-mode 'vterm-mode) (fboundp 'vterm-send-string)) (vterm-send-string text))
   ((and (eq major-mode 'term-mode) (fboundp 'term-send-raw-string)) (term-send-raw-string text))
   ((and (eq major-mode 'eat-mode) (fboundp 'eat-term-send-string) (boundp 'eat-terminal) eat-terminal)
    (eat-term-send-string eat-terminal text))
   (t (insert text))))

(defun funasr--live-update (text)
  "Replace the session's in-progress text with TEXT."
  (setq funasr--live-text text)
  (when (marker-buffer funasr--marker)
    (with-current-buffer (marker-buffer funasr--marker)
      (with-silent-modifications
        (save-excursion
          (when (marker-buffer funasr--live-end)
            (delete-region funasr--marker funasr--live-end))
          (goto-char funasr--marker)
          (insert (propertize text 'face 'shadow))
          (set-marker funasr--live-end (point)))))))

(defun funasr--session-lost (process)
  "The session PROCESS died; settle for what we got."
  (when (eq process funasr--session)
    (setq funasr--session nil)
    (when (marker-buffer funasr--marker)
      (with-current-buffer (marker-buffer funasr--marker)
        (with-silent-modifications
          (when (marker-buffer funasr--live-end)
            (delete-region funasr--marker funasr--live-end)
            (goto-char funasr--marker)
            (insert funasr--live-text)
            (run-hooks 'funasr-after-insert-hook)))))
    ;; otherwise the server would record until the session timeout
    (when (and funasr--port (process-live-p funasr--server-process))
      (ignore-errors
        (let ((proc (open-network-stream "funasr-stop" nil funasr-server-host funasr--port)))
          (unwind-protect (process-send-string proc "STOP\n")
            (delete-process proc)))))
    (message "funasr: session connection lost")
    (setq funasr--wanted-connections (remq 'session funasr--wanted-connections))
    (funasr--clean-markers)
    (funasr--modeline-update)))

(defun funasr--clean-markers ()
  "Drop session markers."
  (set-marker funasr--marker nil)
  (set-marker funasr--live-end nil)
  (setq funasr--live-text ""))

(defun funasr--finish (text)
  "End the session, replacing the streamed text with the final TEXT."
  (when (and funasr--session (process-live-p funasr--session))
    (delete-process funasr--session))
  (setq funasr--session nil)
  (cond
   ((not (marker-buffer funasr--marker))
    (message "funasr: nowhere to insert")
    (setq funasr--wanted-connections (remq 'session funasr--wanted-connections)))
   ((string-empty-p (string-trim text))
    (with-current-buffer (marker-buffer funasr--marker)
      (with-silent-modifications
        (when (marker-buffer funasr--live-end)
          (delete-region funasr--marker funasr--live-end))))
    (message "funasr: no speech recognized"))
   (t
    (with-current-buffer (marker-buffer funasr--marker)
      (with-silent-modifications
        (when (marker-buffer funasr--live-end)
          (delete-region funasr--marker funasr--live-end)))
      (save-excursion
        (goto-char funasr--marker)
        (funasr--insert-text text))
      (run-hooks 'funasr-after-insert-hook))))
  (setq funasr--wanted-connections (remq 'session funasr--wanted-connections))
  (funasr--clean-markers)
  (funasr--modeline-update))

(defun funasr--session-filter (process string)
  "Handle server protocol STRING of the session PROCESS."
  (funasr--each-line
   process string
   (lambda (line)
     (cond
      ((string-match "\\`PARTIAL " line) (funasr--live-update (json-parse-string (substring line 8))))
      ((string-match "\\`FINAL " line) (funasr--finish (json-parse-string (substring line 6))))
      ((string-match "\\`ERR " line) (message "funasr: %s" (substring line 4)))))))

(defun funasr--listener-filter (process string)
  "Handle wake word lines in listener PROCESS output STRING."
  (when (eq process funasr--listener)
    (funasr--each-line
     process string
     (lambda (line)
       (when (and (string-match "\\`WAKE " line) (not (process-live-p funasr--session)))
         (message "funasr: heard %s" (substring line 5))
         (with-current-buffer (window-buffer (selected-window))
           (condition-case err
               (funasr-run)
             (error (message "funasr: %s" (error-message-string err)))
             (quit nil))))))))

;;; Mode line

(defun funasr--modeline-update ()
  "Keep the mode line entry (and its registration) in sync."
  (let ((entry '(:eval funasr--modeline-text)))
    (setq funasr--modeline-text
          (cond ((process-live-p funasr--session) (propertize " 🎤" 'face 'font-lock-warning-face))
                ((and funasr--listener (process-live-p funasr--listener)) " 👂")
                ;; hourglass only while loading; a loaded idle server shows nothing
                ((and (process-live-p funasr--server-process) (null funasr--port))
                 (propertize " ⌛" 'face 'shadow))
                (t "")))
    (if (or (process-live-p funasr--server-process) (process-live-p funasr--session))
        (cl-pushnew entry global-mode-string :test #'equal)
      (setq global-mode-string (remove entry global-mode-string)))
    (force-mode-line-update t)))

;;; Entry points

;;;###autoload
(defun funasr-run ()
  "Start a dictation session, streaming transcription into this buffer.

Calling it again while recording stops the session; whatever was said gets
transcribed and inserted when the server catches up.  When the Python
environment isn't installed yet, offers to install it first."
  (interactive)
  (cond
   ((process-live-p funasr--session)
    (process-send-string funasr--session "STOP\n")
    (message "funasr: stopping session"))
   ((and (buffer-live-p funasr--compilation-buffer)
         (process-live-p (get-buffer-process funasr--compilation-buffer)))
    (interrupt-process (get-buffer-process funasr--compilation-buffer)))
   (t
    (run-hooks 'funasr-before-transcription-hook)
    (set-marker funasr--marker (point-marker))
    (set-marker funasr--live-end nil)
    (setq funasr--live-text "")
    (if (file-exists-p (funasr--venv-python))
        (funasr--start-session)
      (funasr--check-install-and-run nil "funasr-start")))))

(defun funasr--start-session ()
  "Connect to the server and begin recording."
  (funasr--ensure-server)
  (when (and funasr--session (process-live-p funasr--session))
    (delete-process funasr--session))
  (setq funasr--session nil)
  (funasr--modeline-update)
  (funasr--connect 'session))

;;;###autoload
(define-minor-mode funasr-wakeword-mode
  "Minor mode: say a wake word to start dictating into the selected buffer.

Enabling it starts the resident transcription server (first run downloads
the model, see *funasr-server*) and asks it to watch for
`funasr-wakeword-model'.  Sessions end automatically when you stop
talking; see `funasr-stop-on-silence'."
  :lighter " Wake"
  :global t
  :group 'funasr
  (if funasr-wakeword-mode
      (progn
        (funasr--ensure-server)
        (funasr--connect 'listener))
    (setq funasr--wanted-connections (remq 'listener funasr--wanted-connections))
    (when (and funasr--listener (process-live-p funasr--listener))
      (process-send-string funasr--listener "WAKE OFF\n")
      (delete-process funasr--listener))
    (setq funasr--listener nil)
    (unless (or funasr--wanted-connections (process-live-p funasr--session))
      (funasr--shutdown-server))
    (funasr--modeline-update)))

;;;###autoload
(defun funasr-list-wakewords ()
  "Ask the server which wake word models are available."
  (interactive)
  (let ((buffer (get-buffer-create "*funasr-wakewords*")))
    (with-current-buffer buffer (erase-buffer))
    (condition-case nil
        (make-network-process
         :name "funasr-wakewords"
         :host funasr-server-host
         :service (or funasr--port (error "no port"))
         :noquery t
         :buffer buffer
         :filter (lambda (process string)
                   (when (string-match "^WAKEWORDS \\(.+\\)" string)
                     (delete-process process)
                     (with-current-buffer (process-buffer process)
                       (insert (string-replace " " "\n" (match-string 1 string)))
                       (display-buffer (current-buffer))))))
      (error (message "funasr: server not up; run `funasr-run' first")))))

(provide 'funasr)
;;; funasr.el ends here
