"""Pytest path configuration so `pytest -v` imports project modules directly."""

import os
from pathlib import Path
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure Streamlit AppTest does not block on ~/.streamlit/credentials.toml in restricted environments.
_home_st = Path.home() / ".streamlit"
try:
    _home_st.mkdir(parents=True, exist_ok=True)
    _probe = _home_st / ".write_probe"
    _probe.write_text("ok", encoding="utf-8")
    _probe.unlink(missing_ok=True)
except OSError:
    _tmp_home = Path(tempfile.mkdtemp(prefix="st_pytest_"))
    (_tmp_home / ".streamlit").mkdir(parents=True, exist_ok=True)
    (_tmp_home / ".streamlit" / "credentials.toml").write_text('[general]\nemail = ""\n', encoding="utf-8")
    os.environ["USERPROFILE"] = str(_tmp_home)
    os.environ["HOME"] = str(_tmp_home)
    os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
