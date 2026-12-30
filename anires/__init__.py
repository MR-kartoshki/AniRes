"""AniRes: fast hardware-specialized anime super-resolution."""

from .model import AniRes, AnimeSR
from .safetensors_io import load_safetensors, save_safetensors

__all__ = ["AniRes", "AnimeSR", "load_safetensors", "save_safetensors", "__version__"]
__version__ = "1.0.0"
