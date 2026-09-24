"""Body-grounded perception and action (ADR-E23): isomorphism with the self as source domain.

Two associative memories with a FIXED update rule and no learned parameters:
  G_obj (B, P, K): for each observation plane p, what contact with it did to the body:
                   [delta energy, delta total damage, skin intensity, blocked]. K = 4.
  G_act (B, A, 2): for each action id, the displacement it produced.
Perception reads the grid re-encoded through G_obj (agent plane + K consequence channels), never
the raw type planes. The actor chooses an INTENT (a canonical displacement); the executed action id
is the one whose grounded displacement matches. Both tables re-ground from experience, so a recolored
world or relabeled actions become the same world after a few contacts / moves. The update magnitudes
(surprise about what things do) are exposed as two scalars for the mode module.
"""
from __future__ import annotations

import torch

from ..config import N_PLANES, N_ACTIONS

K_OBJ = 4
# canonical intents: stay, up, down, left, right  (row, col displacement)
INTENT_DISP = torch.tensor([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]], dtype=torch.float32)


class Grounding:
    def __init__(self, B: int, device, eta_obj: float = 0.3, eta_act: float = 0.3, enabled: bool = True):
        self.B, self.device, self.enabled = int(B), torch.device(device), bool(enabled)
        self.eta_obj, self.eta_act = float(eta_obj), float(eta_act)
        self.disp = INTENT_DISP.to(self.device)
        self.reset()

    def reset(self):
        self.G_obj = torch.zeros(self.B, N_PLANES, K_OBJ, device=self.device)            # unknown until touched
        self.G_act = self.disp.clone().unsqueeze(0).repeat(self.B, 1, 1)                  # identity prior
        self.err_obj = torch.zeros(self.B, device=self.device)
        self.err_act = torch.zeros(self.B, device=self.device)

    def state(self):
        return dict(G_obj=self.G_obj.clone(), G_act=self.G_act.clone())

    def load(self, st):
        self.G_obj = st["G_obj"].clone(); self.G_act = st["G_act"].clone()

    @property
    def in_channels(self) -> int:
        return 1 + K_OBJ if self.enabled else N_PLANES

    # ------------------------------------------------------------ perception input
    def encode(self, planes: torch.Tensor, G_obj: torch.Tensor | None = None) -> torch.Tensor:
        """planes (N,P,G,G) -> (N, 1+K, G, G): agent plane + consequence channels."""
        if not self.enabled:
            return planes
        G = self.G_obj if G_obj is None else G_obj
        cons = torch.einsum("npij,npk->nkij", planes[:, 1:], G[:, 1:])                    # exclude the agent plane
        return torch.cat([planes[:, :1], cons], 1)

    # ------------------------------------------------------------ intent -> action id
    def map_intent(self, intent: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return intent
        want = self.disp[intent]                                                            # (B,2)
        d2 = ((self.G_act - want.unsqueeze(1)) ** 2).sum(-1)                                 # (B,A)
        return d2.argmin(1)

    # ------------------------------------------------------------ learning from consequences
    @staticmethod
    def _pos(planes: torch.Tensor):
        flat = planes[:, 0].flatten(1).argmax(1); G = planes.shape[-1]
        return flat // G, flat % G

    @torch.no_grad()
    def update(self, prev_planes, prev_body, action_id, new_planes, new_body, valid: torch.Tensor):
        """valid (B,) bool: live transition within one life (not masked, not a rebirth/terminal)."""
        if not self.enabled:
            self.err_obj.zero_(); self.err_act.zero_(); return
        B, P, G, _ = prev_planes.shape
        pr, pc = self._pos(prev_planes); nr, nc = self._pos(new_planes)
        moved = valid & ((pr != nr) | (pc != nc))
        # ---- action grounding: observed displacement
        disp_obs = torch.stack([(nr - pr).float(), (nc - pc).float()], 1)                    # (B,2)
        believed = self.G_act[torch.arange(B, device=self.device), action_id]               # (B,2)
        tr = (pr.float() + believed[:, 0]).round().long().clamp(0, G - 1); tc = (pc.float() + believed[:, 1]).round().long().clamp(0, G - 1)
        # believed-target cell: blocked estimate from G_obj, healthy body -> a zero displacement is informative
        blocked_est = (prev_planes[torch.arange(B, device=self.device), 1:, tr, tc] * self.G_obj[:, 1:, 3]).sum(1)  # (B,)
        healthy = prev_body[:, 1:5].max(1).values < 0.3
        upd_act = moved | (valid & healthy & (blocked_est < 0.5))
        delta_a = torch.where(upd_act.unsqueeze(1), disp_obs - believed, torch.zeros_like(believed))
        self.err_act = delta_a.norm(dim=1)
        self.G_act[torch.arange(B, device=self.device), action_id] += self.eta_act * delta_a
        # ---- object grounding: what the target cell did to the body
        # target = where we ended up if we moved, else the believed target (bump / blocked / failed)
        tr2 = torch.where(moved, nr, tr); tc2 = torch.where(moved, nc, tc)
        present = prev_planes[torch.arange(B, device=self.device), :, tr2, tc2] > 0                 # (B,P)
        present[:, 0] = False
        de = new_body[:, 0] - prev_body[:, 0]
        dd = new_body[:, 1:5].sum(1) - prev_body[:, 1:5].sum(1)
        skin = new_body[:, 5:9].max(1).values
        outcome = torch.stack([de, dd, skin, (~moved).float()], 1)                            # (B,K)
        upd = present & valid.unsqueeze(1) & (present.any(1) | ~moved).unsqueeze(1)
        delta = torch.where(upd.unsqueeze(-1), outcome.unsqueeze(1) - self.G_obj, torch.zeros_like(self.G_obj))
        self.err_obj = delta.norm(dim=-1).sum(1)
        eta = self.eta_obj if torch.is_tensor(self.eta_obj) else float(self.eta_obj)
        self.G_obj += (eta.unsqueeze(-1) if torch.is_tensor(eta) else eta) * delta
