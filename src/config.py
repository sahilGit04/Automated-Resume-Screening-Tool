"""Read application settings from environment variables or Streamlit secrets."""

import os
import sys
from typing import Any

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def get_setting(name: str, default: Any = None) -> Any:
    """Return an environment setting, then a Streamlit secret, then default."""
    value = os.getenv(name)
    if value is not None and value != "":
        return value

    streamlit = sys.modules.get("streamlit")
    if streamlit is not None:
        try:
            return streamlit.secrets.get(name, default)
        except Exception:
            pass
    return default
