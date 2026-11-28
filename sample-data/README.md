# MC3 sample corpus

This is the sample corpus supplied in the AMD AI League Match 3 starter kit. It is included only for local parser/retrieval/benchmark checks. The graded corpus and questions are different. Never hardcode these sample answers.

On Linux/WSL, run `bash sample-data/setup.sh` once to recreate the empty `archive/` directory and make `vendor/internal_audit.txt` mode `000`. Windows does not enforce POSIX mode bits; test the unreadable-file behavior inside Linux with `--cap-drop DAC_OVERRIDE`.
