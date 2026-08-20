"""Assessment-named entry point for the complete project validation script."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.validate_project import main


if __name__ == "__main__":
    raise SystemExit(main())