import subprocess
import sys
from pathlib import Path


def main() -> None:
    root_dir = Path(__file__).resolve().parents[1]
    app_path = Path(__file__).resolve().parent / "ui" / "app.py"
    subprocess.run(
        args=[sys.executable, "-m", "streamlit", "run", str(app_path)],
        cwd=str(root_dir),
        check=True,
    )

if __name__ == "__main__":
    main()