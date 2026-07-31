"""Start both private agent APIs."""

from pathlib import Path
import subprocess
import sys


ROOT_DIR = Path(__file__).resolve().parents[1]


COMMANDS = [
    [sys.executable, "-m", "uvicorn", "app.agents.sales_agent.main:app", "--host", "127.0.0.1", "--port", "8011"],
    [sys.executable, "-m", "uvicorn", "app.agents.catalog_agent.main:app", "--host", "127.0.0.1", "--port", "8012"],
]


def main() -> None:
    env = dict(__import__("os").environ)
    env["PYTHONPATH"] = str(ROOT_DIR)
    processes = [subprocess.Popen(command, cwd=ROOT_DIR, env=env) for command in COMMANDS]
    try:
        for process in processes:
            process.wait()
    finally:
        for process in processes:
            process.terminate()


if __name__ == "__main__":
    main()
