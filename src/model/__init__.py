"""
src/model package
Re-exports AraEmoGPT from araemogpt.py so that `from src.model import AraEmoGPT`
works throughout the codebase, while keeping ablation_variants.py as a sibling
module in the same package (resolves the previous src/model.py vs src/model/
package name collision, which silently shadowed AraEmoGPT and broke every
evaluation/training script's import).
"""
from .araemogpt import AraEmoGPT

__all__ = ["AraEmoGPT"]
