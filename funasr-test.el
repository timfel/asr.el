;;; funasr-test.el --- tests for funasr.el  -*- lexical-binding: t; -*-

;;; Commentary:

;; Run with
;;   emacs -batch -L . -l funasr-test.el -f ert-run-tests-batch-and-exit

;;; Code:

(require 'ert)
(require 'funasr)

(defmacro funasr-test--session (&rest body)
  "Run BODY as if dictating into a fresh buffer, starting at its beginning."
  (declare (indent 0))
  `(with-temp-buffer
     (let ((funasr--session (current-buffer))
           (funasr--terminal-p nil)
           (funasr--pending nil)
           (funasr--live-text ""))
       (set-marker funasr--marker (point))
       (set-marker funasr--live-end nil)
       ,@body)))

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
  (let ((funasr--process nil)
        (funasr--stopping nil))
    (funasr-test--session
     (let ((stale (start-process "funasr-stale" nil "sleep" "10")))
       (set-process-sentinel stale (function funasr--worker-sentinel))
       (setq funasr--process stale)
       (funasr--kill-stale-worker)
       (accept-process-output nil 0.3)         ; let its sentinel run
       (should (null funasr--process))
       (should funasr--session)
       (should (marker-buffer funasr--marker))))))

(provide 'funasr-test)
;;; funasr-test.el ends here
