"""Eco-Curator: reproducible curation of wildlife photographs, and a test of what a classifier looks at."""
from .core import background_reliance, curate, make_masks

__version__ = "1.3.0"
__all__ = ["curate", "make_masks", "background_reliance"]
