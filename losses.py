import torch


# ============================================================
# Basic losses
# ============================================================

def l1(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(output - target))


def energy(x: torch.Tensor) -> torch.Tensor:
    """
    Mean square energy
    x: (B, T)
    """
    return torch.mean(x ** 2)


# ============================================================
# Waveform losses
# ============================================================

def l1_wav(output_dict, target_dict):
    """
    Standard L1 waveform loss (backward compatible)
    """
    return l1(output_dict["segment"], target_dict["segment"])


def l1_wav_consistency(
    output_dict,
    target_dict,
    lambda_consistency: float = 0.1,
):
    """
    L1 waveform + mixture consistency

    Required keys:
      output_dict:
        - segment: routed prediction (B,T)
        - fg (optional): predicted foreground (B,T)
        - bg (optional): predicted background (B,T)

      target_dict:
        - segment: routed target (B,T)
        - mixture (optional): mixture waveform (B,T)
    """

    # main loss
    loss_main = l1(output_dict["segment"], target_dict["segment"])

    loss_consistency = 0.0

    # FG + BG ≈ mixture
    if (
        "fg" in output_dict
        and "bg" in output_dict
        and "mixture" in target_dict
    ):
        recon = output_dict["fg"] + output_dict["bg"]
        loss_consistency = l1(recon, target_dict["mixture"])

    return loss_main + lambda_consistency * loss_consistency


def l1_wav_energy(
    output_dict,
    target_dict,
    energy_weight: float = 0.03,
):
    """
    L1 waveform + energy preservation
    (useful esp. for background routing)
    """

    loss_main = l1(output_dict["segment"], target_dict["segment"])

    if "segment" not in output_dict or "segment" not in target_dict:
        return loss_main

    e_pred = energy(output_dict["segment"])
    e_tgt = energy(target_dict["segment"])

    loss_energy = torch.abs(e_pred - e_tgt)

    return loss_main + energy_weight * loss_energy


# ============================================================
# Loss selector
# ============================================================

def get_loss_function(loss_type: str):
    if loss_type == "l1_wav":
        return l1_wav

    elif loss_type == "l1_wav_consistency":
        return l1_wav_consistency

    elif loss_type == "l1_wav_energy":
        return l1_wav_energy

    else:
        raise NotImplementedError(f"Unknown loss_type: {loss_type}")
