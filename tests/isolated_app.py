"""Temporary-runtime test entrypoint; never use it to run the real application."""

from pathlib import Path
import runpy
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import frontend_fixtures as fixtures

# Imported modules survive Streamlit reruns; initialize the fixture DB once.
if not hasattr(fixtures, "runtime_database"):
    fixtures.runtime_database = Path(tempfile.mkdtemp(prefix="verdict-ui-")) / "test.db"
    build_graph = fixtures.install_isolated_backend(fixtures.runtime_database)
    fixtures.seed_history(fixtures.runtime_database, build_graph)

runpy.run_path(str(fixtures.ROOT / "app.py"), run_name="__main__")
