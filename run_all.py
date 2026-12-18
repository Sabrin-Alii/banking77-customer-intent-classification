"""Run the complete BANKING77 pipeline and save its full terminal output."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def run_step(script: str, output_handle) -> int:
    command = [sys.executable, str(ROOT / "src" / script)]
    print(f"\n{'=' * 72}\nRUNNING: python src/{script}\n{'=' * 72}", flush=True)
    output_handle.write(f"\n{'=' * 72}\nRUNNING: python src/{script}\n{'=' * 72}\n")
    output_handle.flush()
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
        output_handle.write(line)
    return process.wait()


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    output_path = RESULTS / "output.txt"
    print("BANKING77 NLP PROJECT — COMPLETE RUN")
    print("Full output will be saved to:", output_path.relative_to(ROOT))
    with output_path.open("w", encoding="utf-8") as output:
        output.write("BANKING77 NLP PROJECT — COMPLETE RUN\n")
        output.write("Dataset: PolyAI BANKING77 | 13,083 online banking queries | 77 intent classes\n")
        output.write("Source: https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data\n")
        for script in ["data_processing.py", "train.py"]:
            status = run_step(script, output)
            if status != 0:
                output.write(f"\nSTOPPED: {script} exited with code {status}.\n")
                print(f"\nStopped because {script} returned exit code {status}.")
                print("Read results/output.txt for details.")
                return status
        output.write("\nALL PROJECT STEPS COMPLETED SUCCESSFULLY.\n")
    print("\nAll steps completed. Full output saved to results/output.txt")
    print("To test a new message, use: python src/predict.py \"your message here\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
