;;; funasr-test.el --- tests for funasr.el  -*- lexical-binding: t; -*-

;;; Commentary:

;; Run with
;;   emacs -batch -L . -l funasr-test.el -f ert-run-tests-batch-and-exit

;;; Code:

(require 'ert)
(require 'cl-lib)
(require 'funasr)

(defmacro funasr-test--session (&rest body)
  "Run BODY as if dictating into a fresh buffer, starting at its beginning."
  (declare (indent 0))
  `(with-temp-buffer
     (let ((funasr--session (current-buffer))
           (funasr--process nil)
           (funasr--terminal-p nil)
           (funasr--pending nil)
           (funasr--idle-timer nil)
           (funasr--live-text ""))
       (set-marker funasr--marker (point))
       (set-marker funasr--live-end nil)
       ,@body)))

(defmacro funasr-test--sent (&rest body)
  "Run BODY with `process-send-string' collected into SENT instead."
  (declare (indent 0))
  `(let ((sent nil))
     (cl-letf (((symbol-function 'process-send-string)
                (lambda (_proc string) (push string sent))))
       ,@body)
     (nreverse sent)))

(ert-deftest funasr-partial-replaces-and-final-commits ()
  "The provisional sentence is replaced, the settled one is kept."
  (funasr-test--session
   (funasr--live-update "hello wor")
   (should (equal (buffer-string) "hello wor"))
   (funasr--live-update "hello world")     ; the model corrects itself
   (should (equal (buffer-string) "hello world"))
   (funasr--commit "hello world.")
   (should (equal (buffer-string) "hello world."))
   (funasr--live-update "and then")
   (should (equal (buffer-string) "hello world. and then"))
   (funasr--commit "and then what?")
   (should (equal (buffer-string) "hello world. and then what?"))))

(ert-deftest funasr-point-stays-after-the-dictated-text ()
  "Typing continues where dictation left off: at the end."
  (funasr-test--session
   (should (= (point) (point-max)))
   (funasr--live-update "hello wor")
   (should (= (point) (point-max)))
   (funasr--commit "hello world.")
   (should (= (point) (point-max)))
   (insert " -- me")                       ; the user keeps typing by hand
   (should (= (point) (point-max)))
   (funasr--live-update "next sentence")
   (funasr--commit "next sentence")
   (should (= (point) (point-max)))
   (should (equal (buffer-string) "hello world. -- me next sentence"))))

(ert-deftest funasr-running-out-of-pause-stops-the-recording ()
  "When the silence timer fires the session closes and the mic is released."
  (funasr-test--session
   (let ((funasr--process 'fake-process)      ; stop-session wants to talk to it
         (funasr--idle-timer (run-with-timer 10000 nil #'ignore)))
     (let ((sent (funasr-test--sent (funasr--idle-stop) "sent")))
       (should-not funasr--idle-timer)
       (should-not funasr--session)
       (should (equal '("STOP\n") sent))))))

(ert-deftest funasr-a-pause-timeout-arms-the-idle-timer-and-nil-does-not ()
  "`funasr-stop-on-silence' decides whether the countdown runs at all."
  (let ((funasr-stop-on-silence 60.0))
    (funasr-test--session
     (unwind-protect
         (progn (funasr--activity) (should (timerp funasr--idle-timer)))
       (when funasr--idle-timer (cancel-timer funasr--idle-timer))
       (setq funasr--idle-timer nil))))
  (let ((funasr-stop-on-silence nil))
    (funasr-test--session
     (funasr--activity)
     (should-not funasr--idle-timer)
     (should funasr--session))))

(ert-deftest funasr-protocol-survives-split-and-joined-chunks ()
  "Process output is reassembled into protocol lines however it arrives."
  (funasr-test--session
   (let ((proc (start-process "funasr-test" nil "sleep" "10")))
     (unwind-protect
         (progn
           ;; a partial split over two chunks, and a whole FINAL behind it
           (dolist (chunk '("PARTIAL \"correc" "t\"\nFINAL \"corrected.\"\n"))
             (funasr--worker-filter proc chunk))
           (should (equal (buffer-string) "corrected."))
           ;; a line still in transit must not be acted on
           (funasr--worker-filter proc "FINAL \"next ")
           (should (equal (buffer-string) "corrected."))
           (funasr--worker-filter proc "one\"\n")
           (should (equal (buffer-string) "corrected. next one")))
       (delete-process proc)))))

(ert-deftest funasr-killing-a-stale-worker-keeps-the-session ()
  "A leftover worker must not cancel the session started on top of it."
  (funasr-test--session
   (let ((stale (start-process "funasr-stale" nil "sleep" "10")))
     (set-process-sentinel stale (function funasr--worker-sentinel))
     (setq funasr--process stale)
     (funasr--kill-stale-worker)
     (accept-process-output nil 0.3)         ; let its sentinel run
     (should (null funasr--process))
     (should funasr--session)
     (should (marker-buffer funasr--marker)))))

(provide 'funasr-test)
;;; funasr-test.el ends here
