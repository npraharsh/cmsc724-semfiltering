import sys
from pathlib import Path

# Make `import semfilter` and `import fakes` work when running `pytest`
# from the repository root.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
