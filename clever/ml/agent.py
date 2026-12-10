"""``neural``: an :class:`~clever.agents.Agent` playing the policy of a trained network."""

from __future__ import annotations

import os
import random
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import torch

from clever.agents import Agent
from clever.engine import Action, Game, Observation
from clever.env import ActionSpace, FlatEncoder, build_encoder
from clever.ml.model import VALUE_SCALE, PolicyValueNet, check_fit, load_checkpoint, pretrained_path


@lru_cache(maxsize=32)
def _shared_checkpoint(path: str, device: str) -> tuple[PolicyValueNet, dict[str, Any]]:
    """One copy per checkpoint and device per process: agents only run inference, so they share it."""
    model, meta = load_checkpoint(path)
    check_fit(model, meta)
    return model.to(device).eval(), meta


class NeuralAgent(Agent):
    """Plays the most likely legal action of a trained network (or samples the policy).

    Build it from a checkpoint path (picklable, so it plays in benchmark worker processes; the
    default is the bundled network) or from an in-memory ``model`` with the variant it was trained
    for.

    Args:
        checkpoint: a file saved by :func:`~clever.ml.model.save_checkpoint`.
        model: an in-memory network instead (with ``meta`` from :func:`~clever.ml.model.variant_meta`).
        meta: the variant of ``model``; the default is the base game with ``flat-v1``.
        sample: sample from the policy instead of taking its most likely action.
        temperature: the sampling temperature.
        seed: seeds the sampling (re-seeded by :meth:`reset`).
        device: the torch device for inference.
    """

    name = 'neural'

    def __init__(
        self,
        checkpoint: str | None = None,
        *,
        model: PolicyValueNet | None = None,
        meta: dict[str, Any] | None = None,
        sample: bool = False,
        temperature: float = 1.0,
        seed: int | None = None,
        device: str = 'cpu',
    ) -> None:
        net: PolicyValueNet
        if model is None:
            path = os.path.abspath(checkpoint or pretrained_path())
            net, meta = _shared_checkpoint(path, device)
        else:
            from clever.ml.model import variant_meta

            meta = meta or variant_meta()
            check_fit(model, meta)
            net = model.to(device).eval()
        self.model: PolicyValueNet = net
        self.meta = meta
        self.device = torch.device(device)
        self.sample = sample
        self.temperature = temperature
        self.rng = random.Random(seed)
        self._space: ActionSpace | None = None
        self._encoder: FlatEncoder | None = None
        self._sheet_id: str | None = None

    def reset(self, seed: int | None = None) -> None:
        self.rng.seed(seed)

    def _prepare(self, obs: Observation | Game) -> tuple[ActionSpace, FlatEncoder]:
        sheet = obs.sheet
        if self._sheet_id != sheet.id:
            if sheet.id != self.meta['sheet']:
                raise ValueError(f"this network plays {self.meta['sheet']!r}, not {sheet.id!r}")
            self._space = ActionSpace(sheet)
            self._encoder = build_encoder(self.meta['encoder'], sheet)
            self._sheet_id = sheet.id
        assert self._space is not None and self._encoder is not None
        return self._space, self._encoder

    def act_batch(self, requests: Sequence[tuple[Game, int]]) -> list[Action]:
        """The most likely action of each ``(game, seat)`` deciding there, in one forward pass."""
        if not requests:
            return []
        space, encoder = self._prepare(requests[0][0])
        x = torch.tensor([encoder.encode(game, seat) for game, seat in requests], device=self.device)
        mask = torch.tensor([space.mask(game.legal[seat]) for game, seat in requests], device=self.device)
        with torch.inference_mode():
            logits, _ = self.model(x, mask)
        return [space.actions[i] for i in logits.argmax(dim=1).tolist()]

    def evaluate(self, obs: Observation) -> tuple[torch.Tensor, float]:
        """The masked policy logits (``[n_actions]``, on the CPU) and the value in points."""
        space, encoder = self._prepare(obs)
        x = torch.tensor([encoder.encode_observation(obs)], dtype=torch.float32, device=self.device)
        mask = torch.tensor([space.mask(obs.legal)], device=self.device)
        with torch.inference_mode():
            logits, value = self.model(x, mask)
        return logits[0].cpu(), float(value[0]) / VALUE_SCALE

    def policy(self, obs: Observation) -> list[tuple[Action, float]]:
        """The legal actions with their probabilities, most likely first."""
        space, _ = self._prepare(obs)
        logits, _ = self.evaluate(obs)
        indices = [space.index(action) for action in obs.legal]
        probs = torch.softmax(logits[indices], dim=0).tolist()
        return sorted(zip(obs.legal, probs, strict=True), key=lambda pair: -pair[1])

    def decide(self, observation: Observation) -> Action:
        obs = observation
        if len(obs.legal) == 1:
            return obs.legal[0]
        space, _ = self._prepare(obs)
        logits, _ = self.evaluate(obs)
        if not self.sample:
            return space.to_action(int(torch.argmax(logits)))
        indices = [space.index(action) for action in obs.legal]
        weights = torch.softmax(logits[indices] / self.temperature, dim=0).tolist()
        return obs.legal[self.rng.choices(range(len(indices)), weights=weights)[0]]
