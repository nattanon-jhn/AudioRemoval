# models/audiosep.py
# ============================================================
# AudioSep-Neg (Step 1 ready)
# - Dual Query Fusion (pos/neg)
# - Prompt-aware routing (prompt_type)
# - Foreground / Background heads
# - Mixer adapter (legacy tuple OR prompt-aware dict)
# - Safe checkpoint loading (strict=False forced)
#
# ✅ STEP 1 behavior (as recommended):
#   - Freeze: ss_model (all), query_encoder (CLAP)
#   - Train : fusion + fg_head + bg_head
# ============================================================

from typing import Any, Dict
import random
import os

import lightning.pytorch as pl
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR
import soundfile as sf

from models.clap_encoder import CLAP_Encoder
from huggingface_hub import PyTorchModelHubMixin


# ============================================================
# Dual Query Fusion
# ============================================================
class DualQueryFusion(nn.Module):
    def __init__(self, emb_dim: int = 512, out_dim: int = 512):
        super().__init__()
        self.proj = nn.Linear(emb_dim * 2, out_dim)

    def forward(self, e_pos: torch.Tensor, e_neg: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([e_pos, e_neg], dim=-1))


# ============================================================
# FG / BG heads
# ============================================================
class WaveformHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, T)
        return self.conv(x)


# ============================================================
# AudioSep Lightning Module
# ============================================================
class AudioSep(pl.LightningModule, PyTorchModelHubMixin):
    """
    AudioSep-Neg (Step 1)

    ✔ Dual Query (pos / neg)
    ✔ Prompt-aware routing (prompt_type)
    ✔ FG / BG heads
    ✔ Compatible with:
        - legacy SegmentMixer -> (mixture, segment)
        - prompt-aware SegmentMixer -> dict

    Expected batch from DataModule:
      batch["audio_text"]["waveform"]: (B, 1, T)
      batch["audio_text"]["text"]    : list[str]   (caption per clip)

    Prompt-aware mixer output dict:
      {
        "mixture": (B,T),
        "fg": (B,T),
        "bg": (B,T),
        "caption_pos": list[str],
        "caption_neg": list[str|None],
        "prompt_type": list[str]  # positive/negative/negation/contrastive
      }
    """

    def __init__(
        self,
        ss_model: nn.Module,
        waveform_mixer,
        query_encoder: nn.Module = None,
        loss_function=None,
        optimizer_type: str = "AdamW",
        learning_rate: float = 1e-4,
        lr_lambda_func=None,
        use_text_ratio: float = 1.0,
        sample_rate: int = 32000,
        debug_save_dir: str = "debug_audio",
        dual_query_enabled: bool = True,
        enable_fg_bg_heads: bool = True,
        fusion_out_dim: int = 512,
        # ✅ Step 1: freeze backbone + CLAP
        freeze_backbone: bool = True,
        freeze_query_encoder: bool = True,
        # debug frequency
        debug_every_n_steps: int = 1000,
    ):
        super().__init__()

        if query_encoder is None:
            query_encoder = CLAP_Encoder().eval()

        self.ss_model = ss_model
        self.waveform_mixer = waveform_mixer
        self.query_encoder = query_encoder
        self.query_encoder_type = getattr(query_encoder, "encoder_type", "CLAP")

        self.loss_function = loss_function
        self.optimizer_type = optimizer_type
        self.learning_rate = learning_rate
        self.lr_lambda_func = lr_lambda_func
        self.use_text_ratio = use_text_ratio

        self.sample_rate = sample_rate
        self.debug_save_dir = debug_save_dir
        self.debug_every_n_steps = int(debug_every_n_steps)
        os.makedirs(self.debug_save_dir, exist_ok=True)

        # Dual query modules
        self.dual_query_enabled = dual_query_enabled
        self.fusion = DualQueryFusion(512, fusion_out_dim)

        # FG/BG heads
        self.enable_fg_bg_heads = enable_fg_bg_heads
        if self.enable_fg_bg_heads:
            self.fg_head = WaveformHead()
            self.bg_head = WaveformHead()
        else:
            self.fg_head = None
            self.bg_head = None

        # ✅ Step 1 freezing
        if freeze_backbone and self.ss_model is not None:
            for p in self.ss_model.parameters():
                p.requires_grad = False

        if freeze_query_encoder and self.query_encoder is not None:
            for p in self.query_encoder.parameters():
                p.requires_grad = False
            self.query_encoder.eval()

    # ============================================================
    # Text sanitation (IMPORTANT)
    # ============================================================
    def _sanitize_text(self, texts):
        """
        Ensure text input is compatible with CLAP tokenizer.
        Accepts:
          - str
          - list[str | None]
        Returns:
          - str or list[str]
        """
        if isinstance(texts, list):
            return [t if isinstance(t, str) and len(t.strip()) > 0 else "" for t in texts]
        if isinstance(texts, str):
            return texts
        return ""

    # ============================================================
    # Utilities: shape helpers
    # ============================================================
    @staticmethod
    def _ensure_bt(x: torch.Tensor) -> torch.Tensor:
        # (B, 1, T) -> (B, T)
        if x.dim() == 3:
            return x.squeeze(1)
        return x

    @staticmethod
    def _ensure_b1t(x: torch.Tensor) -> torch.Tensor:
        # (B, T) -> (B, 1, T)
        if x.dim() == 2:
            return x.unsqueeze(1)
        return x

    @staticmethod
    def _has_neg(x) -> bool:
        if x is None:
            return False
        if isinstance(x, str):
            return len(x.strip()) > 0
        if isinstance(x, list):
            # list[str|None]
            return any(isinstance(t, str) and len(t.strip()) > 0 for t in x)
        return True

    @staticmethod
    def _route_from_prompt_type(prompt_type, fallback_neg: bool) -> str:
        """
        prompt_type: "positive" | "negative" | "negation" | "contrastive" | None
        returns: "FG" or "BG"
        """
        if prompt_type is None:
            return "BG" if fallback_neg else "FG"

        pt = str(prompt_type).lower()
        if pt == "positive":
            return "FG"
        if pt in ["negative", "negation", "contrastive"]:
            return "BG"
        return "BG" if fallback_neg else "FG"

    # ============================================================
    # CLAP encoding
    # ============================================================
    def _encode(self, text, audio_bt: torch.Tensor) -> torch.Tensor:
        """
        audio_bt: (B, T)
        text: str or list[str]
        """
        if self.query_encoder_type != "CLAP":
            raise NotImplementedError(f"query_encoder_type={self.query_encoder_type}")

        return self.query_encoder.get_query_embed(
            modality="hybird",
            text=text,
            audio=audio_bt,
            use_text_ratio=self.use_text_ratio,
        )

    def _build_condition(self, text_pos, text_neg, audio_bt):
        text_pos = self._sanitize_text(text_pos)
        text_neg = self._sanitize_text(text_neg)

        e_pos = self._encode(text_pos, audio_bt)

        if self._has_neg(text_neg):
            e_neg = self._encode(text_neg, audio_bt)
        else:
            e_neg = torch.zeros_like(e_pos)

        e_mix = self.fusion(e_pos, e_neg) if self.dual_query_enabled else e_pos
        return e_mix, e_pos, e_neg

    # ============================================================
    # Mixer Adapter
    # ============================================================
    def _run_mixer(self, batch_audio_text: Dict[str, Any], audio_bt: torch.Tensor) -> Dict[str, Any]:
        """
        Returns dict:
          mixture: (B, T)
          fg:      (B, T)
          bg:      (B, T)
          caption_pos: list[str] or str
          caption_neg: list[str|None] or None
          prompt_type: list[str] or None
        """
        captions = batch_audio_text.get("text", None)
        captions = self._sanitize_text(captions)

        # Try prompt-aware mixer signature first
        try:
            out = self.waveform_mixer(waveforms=audio_bt, captions=captions)
        except TypeError:
            out = self.waveform_mixer(waveforms=audio_bt)

        if isinstance(out, dict):
            # normalize shapes
            out["mixture"] = self._ensure_bt(out["mixture"])
            out["fg"] = self._ensure_bt(out["fg"])
            out["bg"] = self._ensure_bt(out["bg"])

            # sanitize texts in dict (important!)
            out["caption_pos"] = self._sanitize_text(out.get("caption_pos", captions))
            out["caption_neg"] = self._sanitize_text(out.get("caption_neg", None))
            return out

        # Legacy mixer: returns (mixture, segment)
        mixtures, segments = out
        mixtures = self._ensure_bt(mixtures)
        fg = self._ensure_bt(segments)
        bg = mixtures - fg

        return {
            "mixture": mixtures,
            "fg": fg,
            "bg": bg,
            "caption_pos": captions,
            "caption_neg": None,
            "prompt_type": None,
        }

    # ============================================================
    # Training Step
    # ============================================================
    def training_step(self, batch_data_dict, batch_idx):
        random.seed(batch_idx)

        at = batch_data_dict["audio_text"]
        audio_bt = self._ensure_bt(at["waveform"])  # (B, T)

        mix = self._run_mixer(at, audio_bt)

        mixture = mix["mixture"]  # (B, T)
        fg_t = mix["fg"]          # (B, T)
        bg_t = mix["bg"]          # (B, T)

        text_pos = mix.get("caption_pos", None)
        text_neg = mix.get("caption_neg", None)
        prompt_type = mix.get("prompt_type", None)

        # Ensure text_pos is usable
        text_pos = self._sanitize_text(text_pos)
        text_neg = self._sanitize_text(text_neg)

        # CLAP condition (use fg_t as audio condition)
        e_mix, e_pos, e_neg = self._build_condition(text_pos, text_neg, fg_t)

        # Backbone expects (B,1,T)
        out = self.ss_model({
            "mixture": mixture.unsqueeze(1),
            "condition": e_mix,
        })
        base = out["waveform"] if isinstance(out, dict) else out
        base = self._ensure_b1t(base)  # (B,1,T)

        # Heads
        if self.enable_fg_bg_heads:
            y_fg = self.fg_head(base)  # (B,1,T)
            y_bg = self.bg_head(base)  # (B,1,T)
        else:
            y_fg = base
            y_bg = self._ensure_b1t(mixture) - y_fg

        # Routing
        fallback_neg = self._has_neg(text_neg)

        # prompt_type can be list[str] (per sample); choose first for logging
        pt0 = None
        if isinstance(prompt_type, list) and len(prompt_type) > 0:
            pt0 = prompt_type[0]
        elif isinstance(prompt_type, str):
            pt0 = prompt_type

        route = self._route_from_prompt_type(pt0, fallback_neg)

        if route == "BG":
            pred = y_bg
            target = self._ensure_b1t(bg_t)
        else:
            pred = y_fg
            target = self._ensure_b1t(fg_t)

        pred_bt = pred.squeeze(1)       # (B,T)
        target_bt = target.squeeze(1)   # (B,T)

        # Debug wav & routing info
        if self.debug_every_n_steps > 0 and (self.global_step % self.debug_every_n_steps == 0) and self.global_step > 0:
            step = self.global_step
            sf.write(
                os.path.join(self.debug_save_dir, f"step{step}_mixture.wav"),
                mixture[0].detach().cpu().numpy(),
                self.sample_rate,
            )
            sf.write(
                os.path.join(self.debug_save_dir, f"step{step}_pred.wav"),
                pred_bt[0].detach().cpu().numpy(),
                self.sample_rate,
            )
            sf.write(
                os.path.join(self.debug_save_dir, f"step{step}_target.wav"),
                target_bt[0].detach().cpu().numpy(),
                self.sample_rate,
            )
            with open(os.path.join(self.debug_save_dir, f"step{step}_route.txt"), "w", encoding="utf-8") as f:
                f.write(f"route={route}\n")
                f.write(f"prompt_type={pt0}\n")
                f.write(f"text_pos={text_pos}\n")
                f.write(f"text_neg={text_neg}\n")

        # Loss (legacy API expects output_dict['segment'])
        output_dict = {
            "segment": pred_bt,
            "fg": y_fg.squeeze(1),
            "bg": y_bg.squeeze(1),
        }
        target_dict = {
            "segment": target_bt,
            "mixture": mixture,
        }

        if self.loss_function is None:
            raise RuntimeError("loss_function is None. Provide loss_function=get_loss_function(...) in train.py")

        loss = self.loss_function(output_dict, target_dict)
        self.log("train_loss", loss, prog_bar=True, on_step=True)
        self.log("route_is_bg", float(route == "BG"), prog_bar=False, on_step=True)

        return loss

    # ============================================================
    # Optimizer (✅ Step 1: train ONLY fusion + heads)
    # ============================================================
    def configure_optimizers(self):
        params = []
        # ✅ train fusion
        if self.fusion is not None:
            params += [p for p in self.fusion.parameters() if p.requires_grad]

        # ✅ train heads
        if self.enable_fg_bg_heads and self.fg_head is not None and self.bg_head is not None:
            params += [p for p in self.fg_head.parameters() if p.requires_grad]
            params += [p for p in self.bg_head.parameters() if p.requires_grad]

        if len(params) == 0:
            raise RuntimeError("No trainable parameters. Check freeze flags / requires_grad.")

        optimizer = optim.AdamW(params, lr=self.learning_rate)
        scheduler = LambdaLR(optimizer, self.lr_lambda_func) if self.lr_lambda_func is not None else None

        if scheduler is None:
            return {"optimizer": optimizer}

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }

    # ============================================================
    # ✅ CRITICAL: Force non-strict checkpoint loading
    # ============================================================
    def load_state_dict(self, state_dict, strict: bool = True):
        """
        Lightning may pass strict=True when restoring from ckpt_path.
        We FORCE strict=False so that:
          - missing keys (new fusion / fg_head / bg_head) are allowed
          - unexpected keys (e.g., HF buffers like position_ids) are ignored
        """
        return super().load_state_dict(state_dict, strict=False)


# Keep compatibility if your code imports get_model_class from models.audiosep
def get_model_class(model_type: str):
    if model_type == "ResUNet30":
        from models.resunet import ResUNet30
        return ResUNet30
    if model_type == "ResUNet30s":
        # If your repo has ResUNet30s, import it; otherwise raise a clear error.
        try:
            from models.resunet import ResUNet30s
            return ResUNet30s
        except Exception as e:
            raise NotImplementedError("Model type ResUNet30s requested but not found in models.resunet") from e
    raise NotImplementedError(f"Unknown model_type: {model_type}")
