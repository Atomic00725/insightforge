"""InsightForge: a multi-agent data analyst built on the Claude API."""

from .config import Settings
from .orchestrator import analyze, analyze_baseline

__all__ = ["Settings", "analyze", "analyze_baseline"]
__version__ = "0.1.0"
