"""Training environments: Gym- and PettingZoo-style, with a fixed action space and legal-action masks.

See :mod:`clever.env.environment` (the environments and rewards), :mod:`clever.env.action_space`,
:mod:`clever.env.encoder` and :mod:`clever.env.vector`.
"""

from clever.env.action_space import ActionSpace
from clever.env.encoder import DEFAULT_ENCODER, ENCODERS, FlatEncoder, build_encoder
from clever.env.environment import REWARDS, CleverEnv, EnvObs, SingleAgentEnv, SoloEnv
from clever.env.vector import SingleAgentEnvFactory, SubprocVectorEnv, SyncVectorEnv

__all__ = [
    'DEFAULT_ENCODER',
    'ENCODERS',
    'REWARDS',
    'ActionSpace',
    'CleverEnv',
    'EnvObs',
    'FlatEncoder',
    'SingleAgentEnv',
    'SingleAgentEnvFactory',
    'SoloEnv',
    'SubprocVectorEnv',
    'SyncVectorEnv',
    'build_encoder',
]
