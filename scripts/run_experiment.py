"""Run the BTC short-term prediction experiment from a source checkout."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from short_term_prediction.pipeline import main


if __name__ == "__main__":
    main()
