;;; asr-test.el --- tests for asr.el  -*- lexical-binding: t; -*-

;;; Commentary:

;; Run with
;;   emacs -batch -L . -l asr-test.el -f ert-run-tests-batch-and-exit

;;; Code:

(require 'ert)
(require 'cl-lib)
(require 'asr)

(defmacro asr-test--session (&rest body)
  "Run BODY as if dictating into a fresh buffer, starting at its beginning."
  (declare (indent 0))
  `(with-temp-buffer
     (let ((asr--session (current-buffer))
           (asr--process nil)
           (asr--terminal-p nil)
           (asr--pending nil)
           (asr--idle-timer nil)
           (asr--live-text ""))
       (set-marker asr--marker (point))
       (set-marker asr--live-end nil)
       ,@body)))

(defmacro asr-test--sent (&rest body)
  "Run BODY with `process-send-string' collected into SENT instead."
  (declare (indent 0))
  `(let ((sent nil))
     (cl-letf (((symbol-function 'process-send-string)
                (lambda (_proc string) (push string sent))))
       ,@body)
     (nreverse sent)))

(ert-deftest asr-partial-replaces-and-final-commits ()
  "The provisional sentence is replaced, the settled one is kept."
  (asr-test--session
   (asr--live-update "hello wor")
   (should (equal (buffer-string) "hello wor"))
   (asr--live-update "hello world")     ; the model corrects itself
   (should (equal (buffer-string) "hello world"))
   (asr--commit "hello world.")
   (should (equal (buffer-string) "hello world."))
   (asr--live-update "and then")
   (should (equal (buffer-string) "hello world. and then"))
   (asr--commit "and then what?")
   (should (equal (buffer-string) "hello world. and then what?"))))

(ert-deftest asr-point-stays-after-the-dictated-text ()
  "Typing continues where dictation left off: at the end."
  (asr-test--session
   (should (= (point) (point-max)))
   (asr--live-update "hello wor")
   (should (= (point) (point-max)))
   (asr--commit "hello world.")
   (should (= (point) (point-max)))
   (insert " -- me")                       ; the user keeps typing by hand
   (should (= (point) (point-max)))
   (asr--live-update "next sentence")
   (asr--commit "next sentence")
   (should (= (point) (point-max)))
   (should (equal (buffer-string) "hello world. -- me next sentence"))))

(ert-deftest asr-running-out-of-pause-stops-the-recording ()
  "When the silence timer fires the session closes and the mic is released."
  (asr-test--session
   (let ((asr--process 'fake-process)      ; stop-session wants to talk to it
         (asr--idle-timer (run-with-timer 10000 nil #'ignore)))
     (let ((sent (asr-test--sent (asr--idle-stop) "sent")))
       (should-not asr--idle-timer)
       (should-not asr--session)
       (should (equal '("STOP\n") sent))))))

(ert-deftest asr-a-pause-timeout-arms-the-idle-timer-and-nil-does-not ()
  "`asr-stop-on-silence' decides whether the countdown runs at all."
  (let ((asr-stop-on-silence 60.0))
    (asr-test--session
     (unwind-protect
         (progn (asr--activity) (should (timerp asr--idle-timer)))
       (when asr--idle-timer (cancel-timer asr--idle-timer))
       (setq asr--idle-timer nil))))
  (let ((asr-stop-on-silence nil))
    (asr-test--session
     (asr--activity)
     (should-not asr--idle-timer)
     (should asr--session))))

(ert-deftest asr-protocol-survives-split-and-joined-chunks ()
  "Process output is reassembled into protocol lines however it arrives."
  (asr-test--session
   (let ((proc (start-process "asr-test" nil "sleep" "10")))
     (unwind-protect
         (progn
           ;; a partial split over two chunks, and a whole FINAL behind it
           (dolist (chunk '("PARTIAL \"correc" "t\"\nFINAL \"corrected.\"\n"))
             (asr--worker-filter proc chunk))
           (should (equal (buffer-string) "corrected."))
           ;; a line still in transit must not be acted on
           (asr--worker-filter proc "FINAL \"next ")
           (should (equal (buffer-string) "corrected."))
           (asr--worker-filter proc "one\"\n")
           (should (equal (buffer-string) "corrected. next one")))
       (delete-process proc)))))

(ert-deftest asr-killing-a-stale-worker-keeps-the-session ()
  "A leftover worker must not cancel the session started on top of it."
  (asr-test--session
   (let ((stale (start-process "asr-stale" nil "sleep" "10")))
     (set-process-sentinel stale (function asr--worker-sentinel))
     (setq asr--process stale)
     (asr--kill-stale-worker)
     (accept-process-output nil 0.3)         ; let its sentinel run
     (should (null asr--process))
     (should asr--session)
     (should (marker-buffer asr--marker)))))

(provide 'asr-test)
;;; asr-test.el ends here
