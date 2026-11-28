from pathlib import Path
import subprocess
import sys


def test_entrypoint_supports_the_evaluator_direct_script_invocation():
    project_root = Path(__file__).resolve().parents[1]
    entrypoint = project_root / "app" / "app.py"
    result = subprocess.run(
        [sys.executable, str(entrypoint), "--help"],
        cwd=project_root,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0
    assert "--index" in result.stdout
    assert "--query-id" in result.stdout
