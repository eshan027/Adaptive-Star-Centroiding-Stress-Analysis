from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from startracker.pipeline import main


if __name__ == "__main__":
    main(["run"] + __import__("sys").argv[1:])
