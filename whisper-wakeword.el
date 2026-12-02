;;; whisper-wakeword.el --- Wake word activation for whisper.el  -*- lexical-binding: t; -*-

;; Copyright (C) 2026 Imran Khan.

;; Author: Tim Felty <tim@felty.org>
;; URL: https://github.com/natrys/whisper.el
;; Version: 0.1.0
;; Package-Requires: ((emacs "27.1") (whisper "0.4.9"))

;; This file is NOT part of GNU Emacs.

;; This program is free software; you can redistribute it and/or modify
;; it under the terms of the GNU General Public License as published by
;; the Free Software Foundation, either version 3 of the License, or (at
;; your option) any later version.

;;; Commentary:

;; `whisper-wakeword-mode' is a global minor mode that keeps listening to the
;; microphone with openwakeword, and starts `whisper-run' whenever it hears
;; the wake word (e.g. "hey jarvis").  The recording then transcribes itself
;; with faster-whisper; it stops when you finish speaking (see
;; `whisper-faster-stop-on-silence'), so the whole flow from wake word to inserted
;; text needs no key press.
;;
;; Needs the faster-whisper environment of whisper.el, which `whisper-run'
;; installs (via uv, into `whisper-install-directory') the first time it is
;; run.  `whisper-wakeword-list-models' shows the wake words available.

;;; Code:

(require 'whisper)

(defgroup whisper-wakeword nil
  "Wake word activation for whisper.el."
  :group 'whisper)

(defcustom whisper-wakeword-model "hey_jarvis"
  "Name of the openwakeword wake word to listen for.

Pretrained ones include: alexa, hey_jarvis, hey_marvin, hey_mycroft, timer,
weather.  See `whisper-wakeword-list-models'."
  :type 'string
  :group 'whisper-wakeword)

(defcustom whisper-wakeword-threshold 0.5
  "Detection score between 0 and 1 at which the wake word counts as heard."
  :type 'float
  :group 'whisper-wakeword)

(defvar whisper-wakeword-mode nil) ; defined below, referenced by the listener

(defvar whisper-wakeword--process nil)
(defvar whisper-wakeword--partial "")
(defvar whisper-wakeword--timer nil)
(defvar whisper-wakeword--notify-installed nil)

(defun whisper-wakeword--whisper-busy-p ()
  "Whether whisper.el is recording, transcribing or installing."
  (or (whisper-recording-p)
      (whisper-transcribing-p)
      (and (buffer-live-p whisper--compilation-buffer)
           (process-live-p (get-buffer-process whisper--compilation-buffer)))))

(defun whisper-wakeword--stop (&optional _process _event)
  "Stop the listener so whisper.el gets the microphone.

Runs as process sentinel or from `whisper-before-transcription-hook'."
  (when (process-live-p whisper-wakeword--process)
    (delete-process whisper-wakeword--process))
  (setq whisper-wakeword--process nil))

(defun whisper-wakeword--filter (_process output)
  "Act on wake word OUTPUT lines from the Python listener."
  (let* ((chunks (split-string (concat whisper-wakeword--partial output) "\n" t))
         (lines (if (string-suffix-p "\n" output) chunks (butlast chunks))))
    (setq whisper-wakeword--partial
          (if (string-suffix-p "\n" output) "" (car (last chunks))))
    (dolist (line lines)
      (when (string-match "^WAKE \\(\\S-+\\) \\([0-9.]+\\)" line)
        (message "whisper-wakeword: heard %s (score %s)"
                 (match-string 1 line) (match-string 2 line))
        (whisper-wakeword--stop nil nil)
        (with-current-buffer (window-buffer (selected-window))
          (condition-case err
              (whisper-run)
            (error (message "whisper-wakeword: %s" (error-message-string err)))
            (quit nil)))))))

(defun whisper-wakeword--start-listener ()
  "Start the wake word listener unless busy, off, or env is missing."
  (when (and whisper-wakeword-mode
             (not (process-live-p whisper-wakeword--process))
             (not (whisper-wakeword--whisper-busy-p)))
    (if (not (file-exists-p (whisper-faster--venv-python)))
        (unless whisper-wakeword--notify-installed
          (setq whisper-wakeword--notify-installed t)
          (message "whisper-wakeword: run whisper-run once to install the faster-whisper environment"))
      (setq whisper-wakeword--partial ""
            whisper-wakeword--process
            (make-process
             :name "whisper-wakeword"
             :command (list (whisper-faster--venv-python) (whisper-faster--script)
                            "wakeword" whisper-wakeword-model
                            "--threshold" (number-to-string whisper-wakeword-threshold))
             :noquery t
             :filter #'whisper-wakeword--filter
             :stderr (get-buffer-create "*whisper-wakeword-stderr*")
             :sentinel #'whisper-wakeword--stop)))))

;;;###autoload
(define-minor-mode whisper-wakeword-mode
  "Minor mode: say a wake word to start `whisper-run'.

The listener (openwakeword) runs in the faster-whisper environment of
whisper.el; `whisper-run' sets it up the first time you run it.  When the
wake word is heard, recording starts in the currently selected buffer's
text (see `whisper-insert-text-at-point').  It ends when you stop talking;
see `whisper-faster-stop-on-silence'."
  :lighter " Wake"
  :global t
  :group 'whisper-wakeword
  (if whisper-wakeword-mode
      (progn
        (setq whisper-wakeword--notify-installed nil)
        (add-hook 'whisper-before-transcription-hook #'whisper-wakeword--stop)
        (whisper-wakeword--start-listener)
        ;; poll: restart the listener once whisper.el is idle again
        (setq whisper-wakeword--timer (run-with-timer 2 2 #'whisper-wakeword--start-listener)))
    (when whisper-wakeword--timer
      (cancel-timer whisper-wakeword--timer)
      (setq whisper-wakeword--timer nil))
    (remove-hook 'whisper-before-transcription-hook #'whisper-wakeword--stop)
    (whisper-wakeword--stop nil nil)))

;;;###autoload
(defun whisper-wakeword-list-models ()
  "Show the wake word models available in the faster-whisper environment."
  (interactive)
  (let ((buf (get-buffer-create "*whisper-wakeword-models*")))
    (with-current-buffer buf (erase-buffer))
    (make-process
     :name "whisper-wakeword-models"
     :command (list (whisper-faster--venv-python) (whisper-faster--script) "wakeword-models")
     :buffer buf
     :sentinel (lambda (_process event)
                 (when (string-equal "finished\n" event)
                   (with-current-buffer buf (goto-char (point-min)))
                   (display-buffer buf)))))
  (message "Loading wake word models..."))

(provide 'whisper-wakeword)
;;; whisper-wakeword.el ends here
