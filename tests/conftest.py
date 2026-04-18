"""Pytest configuration and fixtures."""

import sys
from pathlib import Path

# Add src directory to path so modules can be imported
sys.path.insert(0, str(Path(__file__).parent.parent))
