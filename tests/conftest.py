import sys
from pathlib import Path

# The app is a directory of modules run by uvicorn --app-dir, not a package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
