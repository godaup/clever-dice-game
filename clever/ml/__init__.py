"""Learned agents: a policy/value network, imitation learning, PPO and network-guided search.

Optional: requires PyTorch (``pip install 'clever-dice-game[ml]'``). The rest of the package never
imports this module at load time (the registry names :class:`~clever.ml.agent.NeuralAgent` by
import path), so the core stays dependency-free.
"""

try:
    import torch  # noqa: F401
except ImportError as exc:  # pragma: no cover - depends on the environment
    raise ImportError("clever.ml needs PyTorch: pip install 'clever-dice-game[ml]'") from exc

from clever.ml.agent import NeuralAgent
from clever.ml.model import (
    VALUE_SCALE,
    PolicyValueNet,
    check_fit,
    load_checkpoint,
    new_model,
    pretrained_path,
    save_checkpoint,
)

__all__ = [
    'VALUE_SCALE',
    'NeuralAgent',
    'PolicyValueNet',
    'check_fit',
    'load_checkpoint',
    'new_model',
    'pretrained_path',
    'save_checkpoint',
]
