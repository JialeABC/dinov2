
import sys
import subprocess
from pathlib import Path


# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():

    command = [
        sys.executable,
        "-m",
        "dinov2.train.train",
        "--build-prototype-bank",
    ]

    # Forward command-line arguments to train.py
    command.extend(sys.argv[1:])

    print("=" * 60)
    print("MPCSM: RGB Multi-Prototype Bank Construction")
    print("=" * 60)

    subprocess.run(
        command,
        cwd=str(PROJECT_ROOT),
        check=True,
    )


if __name__ == "__main__":
    main()