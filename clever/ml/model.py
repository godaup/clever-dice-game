"""The policy/value network and its checkpoints.

A checkpoint carries the network's shape and weights plus what it was trained for: the variant
(``sheet``), the encoder's name and the action space's layout (:meth:`ActionSpace.meta
<clever.env.ActionSpace.meta>`). :func:`check_fit` compares those with the variant as the engine
builds it now, so a network never plays a sheet whose fields or actions it does not know.

The value head predicts the rest of the env's ``dense`` return from the decision on, times
:data:`VALUE_SCALE`: the points still to come (solo), or how much the own score will still gain on
the opponents' mean (at a table).
"""

from __future__ import annotations

from importlib import resources
from typing import Any

import torch
from torch import nn

from clever.env import DEFAULT_ENCODER, ActionSpace, build_encoder
from clever.env.environment import DEFAULT_SHEET
from clever.sheets import load_sheet

CHECKPOINT_VERSION = 1
VALUE_SCALE = 0.01  # points -> value targets and rewards of order one
PRETRAINED = 'clever-v1.pt'


def pretrained_path(name: str = PRETRAINED) -> str:
    """The path of a checkpoint shipped in ``clever/ml/pretrained``."""
    return str(resources.files('clever.ml').joinpath('pretrained', name))


class PolicyValueNet(nn.Module):
    """An MLP with a masked policy head (one logit per action index) and a value head.

    The ``flat-v1`` features are scaled to about [0, 1] by the encoder, so the inputs need no
    standardisation.
    """

    def __init__(self, obs_size: int, n_actions: int, hidden: int = 512, layers: int = 3) -> None:
        super().__init__()
        self.config: dict[str, int] = {'obs_size': obs_size, 'n_actions': n_actions, 'hidden': hidden, 'layers': layers}
        trunk: list[nn.Module] = []
        width = obs_size
        for _ in range(layers):
            trunk += [nn.Linear(width, hidden), nn.ReLU()]
            width = hidden
        self.trunk = nn.Sequential(*trunk)
        self.policy = nn.Linear(width, n_actions)
        self.value = nn.Linear(width, 1)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(masked logits [B, n_actions], value [B])``; illegal actions get the lowest float."""
        h = self.trunk(obs)
        logits = self.policy(h)
        return logits.masked_fill(~mask, torch.finfo(logits.dtype).min), self.value(h).squeeze(-1)


def new_model(
    sheet: str = DEFAULT_SHEET, encoder: str = DEFAULT_ENCODER, hidden: int = 512, layers: int = 3
) -> PolicyValueNet:
    """A fresh network sized for a variant and an encoder."""
    variant = load_sheet(sheet)
    return PolicyValueNet(build_encoder(encoder, variant).size, ActionSpace(variant).n, hidden=hidden, layers=layers)


def variant_meta(sheet: str = DEFAULT_SHEET, encoder: str = DEFAULT_ENCODER) -> dict[str, Any]:
    """What a checkpoint records about the variant it was trained for."""
    return {'sheet': sheet, 'encoder': encoder, 'space': ActionSpace(load_sheet(sheet)).meta()}


def save_checkpoint(
    path: str, model: PolicyValueNet, sheet: str = DEFAULT_SHEET, encoder: str = DEFAULT_ENCODER, **meta: Any
) -> None:
    """Save the weights, the shape, the variant and any further metadata (training settings, results)."""
    torch.save(
        {
            'version': CHECKPOINT_VERSION,
            'config': model.config,
            'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
            'meta': {**meta, **variant_meta(sheet, encoder), 'value_scale': VALUE_SCALE},
        },
        path,
    )


def load_checkpoint(path: str) -> tuple[PolicyValueNet, dict[str, Any]]:
    """A network saved by :func:`save_checkpoint` (on the CPU, in eval mode) and its metadata."""
    data = torch.load(path, map_location='cpu', weights_only=True)
    if data.get('version') != CHECKPOINT_VERSION:
        raise ValueError(f'unsupported checkpoint version {data.get("version")!r} in {path}')
    model = PolicyValueNet(**data['config'])
    model.load_state_dict(data['state_dict'])
    model.eval()
    return model, dict(data['meta'])


def check_fit(model: PolicyValueNet, meta: dict[str, Any]) -> None:
    """Raise ``ValueError`` unless the network fits its variant's encoder and action space as built now."""
    sheet = load_sheet(meta['sheet'])
    space = ActionSpace(sheet)
    if meta.get('space') != space.meta():
        raise ValueError(f"the checkpoint's action space does not match the sheet {meta['sheet']!r} as it is now")
    size = build_encoder(meta['encoder'], sheet).size
    if model.config['obs_size'] != size or model.config['n_actions'] != space.n:
        raise ValueError('the network does not fit its encoder and action space')
