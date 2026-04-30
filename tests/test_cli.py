import subprocess
import sys


def test_run_experiment_help_executes():
    result = subprocess.run(
        [sys.executable, "scripts/run_experiment.py", "--help"],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0
    assert "--max-events" in result.stdout
    assert "--data-path" in result.stdout


def test_run_optuna_search_help_executes():
    result = subprocess.run(
        [sys.executable, "scripts/run_optuna_search.py", "--help"],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0
    assert "--trials" in result.stdout
    assert "--data-path" in result.stdout
