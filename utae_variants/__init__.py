"""Image-only matched U-TAE architecture experiments."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream/Sen12Landslides"
if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))
