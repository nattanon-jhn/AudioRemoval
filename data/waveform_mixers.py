import random
from typing import List, Optional, Dict, Any

import torch
import torch.nn as nn


class SegmentMixer(nn.Module):
    """
    Prompt-aware SegmentMixer

    Input:
      waveforms: Tensor (B, T) or (B, 1, T)
      captions:  List[str] | None

    Output (dict):
      mixture:      (B, T)
      fg:           (B, T)
      bg:           (B, T)
      caption_pos:  List[str]
      caption_neg:  List[str]   ("" means no neg)
      prompt_type:  List[str]
    """

    def __init__(
        self,
        max_mix_num: int,
        lower_db: int,
        higher_db: int,
        prompt_types=("positive", "negative", "contrastive"),
    ):
        super().__init__()
        self.max_mix_num = max_mix_num
        self.lower_db = lower_db
        self.higher_db = higher_db
        self.prompt_types = prompt_types

    @staticmethod
    def _ensure_bt(waveforms: torch.Tensor) -> torch.Tensor:
        # (B,1,T) -> (B,T)
        if waveforms.dim() == 3:
            return waveforms.squeeze(1)
        return waveforms

    @staticmethod
    def _ensure_captions(captions: Optional[List[Any]], B: int) -> List[str]:
        if captions is None:
            return ["unknown"] * B
        out = []
        for i in range(B):
            c = captions[i] if i < len(captions) else "unknown"
            if c is None:
                out.append("unknown")
            else:
                s = str(c).strip()
                out.append(s if len(s) > 0 else "unknown")
        # pad if shorter
        while len(out) < B:
            out.append("unknown")
        return out

    def __call__(self, waveforms: torch.Tensor, captions: Optional[List[Any]] = None) -> Dict[str, Any]:
        waveforms = self._ensure_bt(waveforms)  # (B,T)
        B, T = waveforms.shape

        captions = self._ensure_captions(captions, B)

        mixtures = []
        fg_segments = []
        bg_segments = []
        caption_pos_list: List[str] = []
        caption_neg_list: List[str] = []
        prompt_type_list: List[str] = []

        for n in range(B):
            fg = waveforms[n].clone()
            fg_caption = captions[n]

            # choose bg from other sample
            bg_idx = random.choice([i for i in range(B) if i != n])
            bg = waveforms[bg_idx].clone()
            bg_caption = captions[bg_idx]

            # loudness matching
            bg = dynamic_loudnorm(bg, fg, self.lower_db, self.higher_db)

            mixture = fg + bg

            # declipping
            max_val = torch.max(torch.abs(mixture))
            if max_val > 1:
                scale = 0.9 / max_val
                fg *= scale
                bg *= scale
                mixture *= scale

            # choose prompt type
            prompt_type = random.choice(self.prompt_types)

            if prompt_type == "positive":
                # extract fg
                caption_pos = fg_caption
                caption_neg = ""

            elif prompt_type == "negative":
                # remove fg => keep bg (router should select BG)
                caption_pos = fg_caption
                caption_neg = ""

            elif prompt_type == "contrastive":
                # keep fg, suppress bg
                caption_pos = fg_caption
                caption_neg = bg_caption

            else:
                raise ValueError(f"Unknown prompt_type: {prompt_type}")

            mixtures.append(mixture)
            fg_segments.append(fg)
            bg_segments.append(bg)

            caption_pos_list.append(caption_pos)
            caption_neg_list.append(caption_neg)
            prompt_type_list.append(prompt_type)

        return {
            "mixture": torch.stack(mixtures, dim=0),   # (B, T)
            "fg": torch.stack(fg_segments, dim=0),     # (B, T)
            "bg": torch.stack(bg_segments, dim=0),     # (B, T)
            "caption_pos": caption_pos_list,           # list[str]
            "caption_neg": caption_neg_list,           # list[str] ("" ok)
            "prompt_type": prompt_type_list,           # list[str]
        }


# ============================================================
# Loudness utils
# ============================================================
def get_energy(x: torch.Tensor) -> torch.Tensor:
    return torch.mean(x ** 2)


def rescale_to_match_energy(audio: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    ratio = (get_energy(audio) / max(get_energy(reference), 1e-8)) ** 0.5
    ratio = torch.clamp(ratio, 0.02, 50.0)
    return audio / ratio


def dynamic_loudnorm(
    audio: torch.Tensor,
    reference: torch.Tensor,
    lower_db: int = -10,
    higher_db: int = 10,
) -> torch.Tensor:
    audio = rescale_to_match_energy(audio, reference)
    delta_db = random.randint(lower_db, higher_db)
    gain = 10 ** (delta_db / 20.0)
    return gain * audio
