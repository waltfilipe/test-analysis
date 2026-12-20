"""voicesim — simulador de fala humana realista (TTS + respiração e sons de boca + ambiente)."""
from .engine import Config, Renderer, render_script, save
from .script import parse

__all__ = ["Config", "Renderer", "render_script", "save", "parse"]
__version__ = "0.1.0"
