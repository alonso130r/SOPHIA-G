import math
from typing import List, Literal, Optional

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.optim.optimizer import Optimizer


def blockwise_hessian_update(
    hessian: Tensor,
    grad: Tensor,
    beta2: float,
    block_size: int = 6,
) -> None:
    """
    Update a diagonal-like Hessian buffer in a blockwise fashion.

    For 2D tensors, each non-overlapping block gets the EMA of the mean
    squared gradient inside that block, broadcast back over the block.
    For non-2D tensors, falls back to elementwise EMA of grad^2.
    """
    if grad.dim() != 2:
        hessian.mul_(beta2).addcmul_(grad, grad, value=(1.0 - beta2))
        return

    rows, cols = grad.shape
    if rows < block_size or cols < block_size:
        hessian.mul_(beta2).addcmul_(grad, grad, value=(1.0 - beta2))
        return

    pad_rows = (block_size - rows % block_size) % block_size
    pad_cols = (block_size - cols % block_size) % block_size

    if pad_rows != 0 or pad_cols != 0:
        grad_padded = F.pad(grad, (0, pad_cols, 0, pad_rows))
        hessian_padded = F.pad(hessian, (0, pad_cols, 0, pad_rows))
    else:
        grad_padded = grad
        hessian_padded = hessian

    grad_blocks = grad_padded.unfold(0, block_size, block_size).unfold(
        1, block_size, block_size
    )
    hessian_blocks = hessian_padded.unfold(0, block_size, block_size).unfold(
        1, block_size, block_size
    )

    block_grad_sq_mean = grad_blocks.square().mean(dim=(-2, -1), keepdim=True)
    hessian_blocks.mul_(beta2).add_(block_grad_sq_mean, alpha=(1.0 - beta2))

    if pad_rows != 0 or pad_cols != 0:
        hessian.copy_(hessian_padded[:rows, :cols])
    else:
        hessian.copy_(hessian_padded)


def adaptive_rho_update(
    group: dict,
    frac_sign_changes: float,
    target_sign_frac: float = 0.25,
    ema_decay: float = 0.9,
    update_strength: float = 0.1,
) -> None:
    """
    Smoothly adjust rho based on the observed fraction of gradient sign changes.
    """
    if "adaptive_rho_error_ema" not in group:
        group["adaptive_rho_error_ema"] = 0.0

    error = frac_sign_changes - target_sign_frac
    old_ema = group["adaptive_rho_error_ema"]
    new_ema = ema_decay * old_ema + (1.0 - ema_decay) * error
    group["adaptive_rho_error_ema"] = new_ema

    step_value = (error + new_ema) * update_strength
    new_rho = group["rho"] * math.exp(step_value)
    new_rho = max(new_rho, group["rho_lower_bound"])
    new_rho = min(new_rho, group["rho_upper_bound"])
    group["rho"] = new_rho


class BlendedSophiaG(Optimizer):
    """
    Sophia-style optimizer with:
      1. EMA first moment
      2. AdamW-style second moment on gradients
      3. Decoupled weight decay
      4. Sophia Hessian-based clipping ratio
      5. Optional blockwise Hessian approximation
      6. Blended update direction:
            blended_direction = alpha * exp_avg + (1 - alpha) * sign(exp_avg)

    Notes:
    - alpha = 0.0 gives a pure sign-style Sophia direction.
    - alpha = 1.0 gives a raw first-moment direction, still clipped by the Sophia ratio
      and still normalized by the Adam-style second moment.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.965, 0.99),  # (beta1, beta2_hessian)
        rho: float = 0.04,
        weight_decay: float = 1e-1,
        beta3: float = 0.999,  # second moment of gradients
        eps: float = 1e-8,
        alpha: float = 0.5,  # blend raw vs sign direction
        maximize: bool = False,
        capturable: bool = False,
        adaptive_rho: bool = False,
        rho_lower_bound: float = 1e-4,
        rho_upper_bound: float = 0.01,
        rho_sign_ema_decay: float = 0.9,
        rho_update_strength: float = 0.1,
        target_sign_frac: float = 0.25,
        hessian_mode: Literal["diagonal", "block"] = "diagonal",
        block_size: int = 6,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2: {betas[1]}")
        if rho < 0.0:
            raise ValueError(f"Invalid rho: {rho}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if not 0.0 <= beta3 < 1.0:
            raise ValueError(f"Invalid beta3: {beta3}")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if not 0.0 < rho_lower_bound < rho_upper_bound:
            raise ValueError(
                f"rho_lower_bound must be < rho_upper_bound, got {rho_lower_bound}, {rho_upper_bound}"
            )
        if hessian_mode not in ("diagonal", "block"):
            raise ValueError("hessian_mode must be either 'diagonal' or 'block'")
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")

        defaults = dict(
            lr=lr,
            betas=betas,
            rho=rho,
            weight_decay=weight_decay,
            beta3=beta3,
            eps=eps,
            alpha=alpha,
            maximize=maximize,
            capturable=capturable,
            adaptive_rho=adaptive_rho,
            rho_lower_bound=rho_lower_bound,
            rho_upper_bound=rho_upper_bound,
            rho_sign_ema_decay=rho_sign_ema_decay,
            rho_update_strength=rho_update_strength,
            target_sign_frac=target_sign_frac,
            adaptive_rho_error_ema=0.0,
            hessian_mode=hessian_mode,
            block_size=block_size,
        )
        super().__init__(params, defaults)

    def __setstate__(self, state):
        super().__setstate__(state)
        for group in self.param_groups:
            group.setdefault("maximize", False)
            group.setdefault("capturable", False)
            group.setdefault("adaptive_rho", False)
            group.setdefault("adaptive_rho_error_ema", 0.0)

        state_values = list(self.state.values())
        step_is_tensor = (
            len(state_values) > 0
            and isinstance(state_values[0], dict)
            and "step" in state_values[0]
            and torch.is_tensor(state_values[0]["step"])
        )
        if not step_is_tensor:
            for s in state_values:
                if isinstance(s, dict) and "step" in s:
                    s["step"] = torch.tensor(float(s["step"]), dtype=torch.float)

    def _init_state(self, p: Tensor, group: dict) -> None:
        state = self.state[p]
        if len(state) == 0:
            state["step"] = (
                torch.zeros((1,), dtype=torch.float, device=p.device)
                if group["capturable"]
                else torch.tensor(0.0)
            )
            state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            state["exp_avg_sq"] = torch.zeros_like(
                p, memory_format=torch.preserve_format
            )
            state["hessian"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            state["prev_grad_sign"] = torch.zeros_like(
                p, memory_format=torch.preserve_format
            )

        if "exp_avg" not in state:
            state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
        if "exp_avg_sq" not in state:
            state["exp_avg_sq"] = torch.zeros_like(
                p, memory_format=torch.preserve_format
            )
        if "hessian" not in state:
            state["hessian"] = torch.zeros_like(p, memory_format=torch.preserve_format)
        if "prev_grad_sign" not in state:
            state["prev_grad_sign"] = torch.zeros_like(
                p, memory_format=torch.preserve_format
            )

    @torch.no_grad()
    def update_hessian(self) -> None:
        """
        Update the Hessian approximation buffer.

        diagonal:
            h <- beta2 * h + (1 - beta2) * grad^2

        block:
            For 2D tensors, each block stores the block mean of grad^2 via EMA.
            For all other tensors, falls back to diagonal update.
        """
        for group in self.param_groups:
            _, beta2 = group["betas"]
            hessian_mode = group["hessian_mode"]
            block_size = group["block_size"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                self._init_state(p, group)
                state = self.state[p]
                hessian = state["hessian"]

                grad = p.grad if not group["maximize"] else -p.grad

                if hessian_mode == "block":
                    blockwise_hessian_update(hessian, grad, beta2, block_size)
                else:
                    hessian.mul_(beta2).addcmul_(grad, grad, value=(1.0 - beta2))

    @torch.no_grad()
    def step(self, closure: Optional[callable] = None, bs: int = 5120):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self.update_hessian()

        global_sign_change_count = 0
        global_num_elems = 0

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            beta3 = group["beta3"]
            rho = group["rho"]
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            eps = group["eps"]
            alpha = group["alpha"]
            maximize = group["maximize"]
            capturable = group["capturable"]

            params_with_grad: List[Tensor] = []
            grads: List[Tensor] = []
            exp_avgs: List[Tensor] = []
            exp_avg_sqs: List[Tensor] = []
            hessians: List[Tensor] = []
            state_steps: List[Tensor] = []

            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError(
                        "BlendedSophiaG does not support sparse gradients."
                    )

                self._init_state(p, group)
                state = self.state[p]

                grad = p.grad if not maximize else -p.grad

                old_sign = state["prev_grad_sign"]
                new_sign = grad.sign()
                sign_diff = old_sign != new_sign
                global_sign_change_count += sign_diff.sum().item()
                global_num_elems += grad.numel()
                state["prev_grad_sign"].copy_(new_sign)

                params_with_grad.append(p)
                grads.append(grad)
                exp_avgs.append(state["exp_avg"])
                exp_avg_sqs.append(state["exp_avg_sq"])
                hessians.append(state["hessian"])
                state_steps.append(state["step"])

            _single_tensor_blended_sophiag(
                params=params_with_grad,
                grads=grads,
                exp_avgs=exp_avgs,
                exp_avg_sqs=exp_avg_sqs,
                hessians=hessians,
                state_steps=state_steps,
                beta1=beta1,
                beta2=beta2,
                beta3=beta3,
                rho=rho,
                lr=lr,
                weight_decay=weight_decay,
                bs=bs,
                eps=eps,
                alpha=alpha,
                maximize=maximize,
                capturable=capturable,
            )

        frac_sign_changes = (
            float(global_sign_change_count) / float(global_num_elems)
            if global_num_elems > 0
            else 0.0
        )

        for group in self.param_groups:
            if group["adaptive_rho"]:
                adaptive_rho_update(
                    group=group,
                    frac_sign_changes=frac_sign_changes,
                    target_sign_frac=group["target_sign_frac"],
                    ema_decay=group["rho_sign_ema_decay"],
                    update_strength=group["rho_update_strength"],
                )

        return loss


def _single_tensor_blended_sophiag(
    params: List[Tensor],
    grads: List[Tensor],
    exp_avgs: List[Tensor],
    exp_avg_sqs: List[Tensor],
    hessians: List[Tensor],
    state_steps: List[Tensor],
    *,
    beta1: float,
    beta2: float,
    beta3: float,
    rho: float,
    lr: float,
    weight_decay: float,
    bs: int,
    eps: float,
    alpha: float,
    maximize: bool,
    capturable: bool,
) -> None:
    """
    Per-parameter update:

      m_t      = beta1 * m_{t-1} + (1 - beta1) * g_t
      v_t      = beta3 * v_{t-1} + (1 - beta3) * g_t^2
      denom    = sqrt(v_t) + eps
      adapt_lr = lr / denom

      d_raw    = m_t
      d_sign   = sign(m_t)
      d_blend  = alpha * d_raw + (1 - alpha) * d_sign

      ratio    = clamp( |d_blend| / (rho * bs * hessian + tiny), max=1 )

      update   = adapt_lr * sign(d_blend) * ratio

    Then apply:
      p <- p * (1 - lr * weight_decay) - update
    """
    for i, param in enumerate(params):
        grad = grads[i]
        exp_avg = exp_avgs[i]
        exp_avg_sq = exp_avg_sqs[i]
        hess = hessians[i]
        step_t = state_steps[i]

        step_t += 1

        if weight_decay != 0.0:
            param.mul_(1.0 - lr * weight_decay)

        exp_avg.mul_(beta1).add_(grad, alpha=(1.0 - beta1))
        exp_avg_sq.mul_(beta3).addcmul_(grad, grad, value=(1.0 - beta3))

        denom = exp_avg_sq.sqrt().add_(eps)
        adapt_lr = lr / denom

        raw_step = exp_avg
        sign_step = exp_avg.sign()
        blended_direction = alpha * raw_step + (1.0 - alpha) * sign_step

        ratio_denom = rho * bs * hess + 1e-15
        ratio = (blended_direction.abs() / ratio_denom).clamp_(max=1.0)

        update = adapt_lr * blended_direction.sign() * ratio

        if capturable:
            param.add_(update.neg())
        else:
            param.add_(-update)
