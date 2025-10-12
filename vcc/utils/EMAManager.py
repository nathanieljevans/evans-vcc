import copy
from typing import Callable, Dict, Iterator, Optional, Tuple

import torch
from torch import nn


class EMAManager:
    """
    Exponential Moving Average (EMA) manager for PyTorch models.

    Features:
      - Constant-decay EMA with optional warmup (skip updates for first N steps).
      - Parameter filtering (e.g., exclude biases/LayerNorm from EMA if desired).
      - Efficient in-place updates that do not require gradient tracking.
      - Safe swapping: temporarily apply EMA weights for eval/inference and restore.
      - Full state_dict() / load_state_dict() support for checkpoints.

    Typical usage:
    --------------
    model = ...
    ema = EMAManager(model, decay=0.9999, update_after_step=0)

    for step, batch in enumerate(loader, 1):
        loss = ...
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        ema.update(model)  # keep EMA in sync with current weights

    # Use EMA weights for eval / sampling:
    with ema.apply_to(model):
        model.eval()
        out = model(x)

    # Or permanently copy EMA weights into the model (rarely needed):
    # ema.copy_to(model)

    # Save / load:
    # ckpt = {"model": model.state_dict(), "ema": ema.state_dict()}
    # ema.load_state_dict(ckpt["ema"])
    """

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.9999,
        update_after_step: int = 0,
        param_filter: Optional[Callable[[str, nn.Parameter], bool]] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        """
        Args:
            model: The model whose parameters will be tracked by EMA.
            decay: EMA decay factor (beta). Close to 1.0 = slower, smoother updates.
            update_after_step: Skip updates for the first N steps (warmup).
            param_filter: Optional callable (name, param) -> bool.
                          Return True to include this param in EMA updates.
                          If None, all trainable params with requires_grad=True are included.
            device: Optional device to store EMA weights (e.g., torch.device("cpu") to save VRAM).
            dtype: Optional dtype for EMA weights (defaults to param.dtype).
        """
        if not (0.0 <= decay < 1.0):
            raise ValueError("decay must be in [0, 1).")

        self.decay = float(decay)
        self.update_after_step = int(update_after_step)
        self.param_filter = param_filter
        self._step: int = 0

        # Shadow EMA tensors by (module path -> tensor)
        self.shadow: Dict[str, torch.Tensor] = {}
        # Track shapes/dtypes to validate upon updates/load
        self.meta: Dict[str, Tuple[torch.Size, torch.dtype]] = {}

        # Initialize shadow weights
        with torch.no_grad():
            for name, p in self._iter_named_trainable_params(model):
                t = p.detach()
                ema_t = t.to(device=device or t.device, dtype=dtype or t.dtype).clone()
                self.shadow[name] = ema_t
                self.meta[name] = (t.shape, ema_t.dtype)

    # ---------------------------- Core helpers ---------------------------- #

    def _include_param(self, name: str, p: nn.Parameter) -> bool:
        if not p.requires_grad:
            return False
        if self.param_filter is None:
            return True
        return bool(self.param_filter(name, p))

    def _iter_named_trainable_params(
        self, model: nn.Module
    ) -> Iterator[Tuple[str, nn.Parameter]]:
        for name, p in model.named_parameters():
            if self._include_param(name, p):
                yield name, p

    # ---------------------------- Public API ----------------------------- #

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """
        Update EMA weights from current model parameters.
        Skips updates until `self._step >= update_after_step`.
        """
        self._step += 1
        if self._step <= self.update_after_step:
            return

        beta = self.decay
        one_minus_beta = 1.0 - beta

        for name, p in self._iter_named_trainable_params(model):
            if name not in self.shadow:
                # If model was modified (e.g., new param added), register it lazily.
                t = p.detach()
                self.shadow[name] = t.clone()
                self.meta[name] = (t.shape, t.dtype)
            else:
                s = self.shadow[name]
                if s.shape != p.shape:
                    raise ValueError(
                        f"Shape mismatch for param '{name}': EMA {s.shape} vs model {p.shape}"
                    )
                # Move param to EMA device/dtype for fused math if needed:
                if s.device != p.device or s.dtype != p.dtype:
                    p_tmp = p.detach().to(device=s.device, dtype=s.dtype)
                    s.mul_(beta).add_(p_tmp, alpha=one_minus_beta)
                else:
                    s.mul_(beta).add_(p.detach(), alpha=one_minus_beta)

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        """
        Permanently copy EMA weights into the given model's parameters.
        Use sparingly; prefer the context manager `apply_to(...)` for eval.
        """
        for name, p in self._iter_named_trainable_params(model):
            if name in self.shadow:
                s = self.shadow[name]
                if p.device != s.device or p.dtype != s.dtype:
                    p.data.copy_(s.to(device=p.device, dtype=p.dtype))
                else:
                    p.data.copy_(s)

    def state_dict(self) -> Dict[str, torch.Tensor]:
        """
        Get a checkpointable state dict of the EMA manager.
        """
        return {
            "_step": torch.tensor(self._step, dtype=torch.long),
            **{f"shadow::{k}": v for k, v in self.shadow.items()},
        }

    @torch.no_grad()
    def load_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        """
        Load EMA manager state (created by `state_dict()`).
        """
        step_tensor = state.get("_step", None)
        self._step = int(step_tensor.item()) if step_tensor is not None else 0

        # Load shadows that already exist; ignore unknown keys gracefully
        for k, v in state.items():
            if not k.startswith("shadow::"):
                continue
            name = k.split("shadow::", 1)[1]
            self.shadow[name] = v.clone()
            self.meta[name] = (v.shape, v.dtype)

    # -------------------------- Swapping context -------------------------- #

    class _ApplyContext:
        def __init__(self, ema: "EMAManager", model: nn.Module):
            self.ema = ema
            self.model = model
            self._backup: Dict[str, torch.Tensor] = {}

        def __enter__(self):
            # Save original params and replace with EMA weights.
            with torch.no_grad():
                for name, p in self.ema._iter_named_trainable_params(self.model):
                    self._backup[name] = p.detach().clone()
                    if name in self.ema.shadow:
                        s = self.ema.shadow[name]
                        if p.device != s.device or p.dtype != s.dtype:
                            p.data.copy_(s.to(device=p.device, dtype=p.dtype))
                        else:
                            p.data.copy_(s)
            return self.model

        def __exit__(self, exc_type, exc, tb):
            # Restore original params.
            with torch.no_grad():
                for name, p in self.ema._iter_named_trainable_params(self.model):
                    if name in self._backup:
                        p.data.copy_(self._backup[name])
            self._backup.clear()
            # Propagate exceptions, if any
            return False

    def apply_to(self, model: nn.Module) -> "_ApplyContext":
        """
        Context manager that temporarily applies EMA weights to `model`,
        and restores the original weights on exit.

        Example:
            with ema.apply_to(model):
                model.eval()
                do_eval(...)
        """
        return EMAManager._ApplyContext(self, model)


# ----------------------- Optional: a handy filter ------------------------ #

def exclude_bias_and_norm(name: str, p: nn.Parameter) -> bool:
    """
    Common filter: exclude bias terms and norm/scaling params from EMA.
    Adjust as needed for your architecture.
    """
    lname = name.lower()
    if lname.endswith(".bias"):
        return False
    # Covers BatchNorm, LayerNorm, GroupNorm and similar affine params
    if any(x in lname for x in ["norm", "bn", "ln", "gn", "affine_scale", "affine_bias"]):
        return False
    return True
