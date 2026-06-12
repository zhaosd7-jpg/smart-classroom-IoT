from __future__ import annotations

import subprocess
import sys


def test_frontend_app_runs_without_frontend_package_import_error():
    result = subprocess.run(
        [sys.executable, "frontend/app.py"],
        cwd=".",
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert "No module named 'frontend'" not in result.stderr
