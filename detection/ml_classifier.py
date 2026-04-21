"""
PromptGuard ML Classifier.

Wraps a Hugging Face `AutoModelForSequenceClassification` that outputs two
classes — a "safe" class and an "injection" class. The specific model used
is configured by `ML_MODEL_PATH`, which accepts either:

    * a local directory containing `config.json` + `tokenizer_config.json`
      (e.g. `./injection-classifier`), or
    * a Hugging Face Hub model ID
      (e.g. `protectai/deberta-v3-base-prompt-injection-v2`), which will be
      downloaded and cached on first startup.

Label indices are resolved dynamically from `model.config.id2label` — no
code path assumes "injection is class 1". This lets us swap between
DistilBERT, DeBERTa-v3, ModernBERT, etc. without changing scoring logic.
"""

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

logger = logging.getLogger(__name__)


# Label aliases used to identify which output head is the "injection" class,
# regardless of which model is loaded. Matched case-insensitively.
_INJECTION_ALIASES = {
    "injection", "jailbreak", "malicious", "unsafe",
    "label_1", "1", "prompt_injection", "attack",
}
_SAFE_ALIASES = {
    "safe", "benign", "legitimate", "label_0", "0", "ok", "clean",
}


class MLClassifier:
    """
    Binary prompt-injection classifier.

    Runs locally — no external API calls. Inference time depends on the
    loaded model (~15ms for DistilBERT, ~30ms for DeBERTa-v3-base on CPU).
    """

    def __init__(self, model_path: str = "./injection-classifier") -> None:
        self.model_path_str = str(model_path)
        self.model_path = Path(model_path)
        self.model: Optional[AutoModelForSequenceClassification] = None
        self.tokenizer: Optional[AutoTokenizer] = None
        self.device: Optional[torch.device] = None
        self.available: bool = False
        self.load_time_ms: float = 0.0
        self.model_name: str = "unknown"  # human-readable name for logs / UI
        self.injection_idx: int = 1       # resolved from id2label at load time
        self.safe_idx: int = 0
        self.executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="promptguard_ml",
        )

    async def initialize(self) -> None:
        """Load model at startup — non-blocking."""
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(self.executor, self._load_model)

    # ── helpers ────────────────────────────────────────────────────────────
    def _is_local_dir(self) -> bool:
        """True if the configured path points at an on-disk checkpoint dir."""
        return self.model_path.is_dir()

    def _resolve_label_indices(self) -> None:
        """Read `model.config.id2label` and pick the injection / safe heads.

        Raises nothing — falls back to (safe=0, injection=1) if the mapping
        isn't recognisable. Logs a warning so we see it in dev.
        """
        id2label = getattr(self.model.config, "id2label", None) or {}
        # Normalise to {int_index: lowercased_label}
        norm = {int(k): str(v).lower() for k, v in id2label.items()}
        injection_idx = None
        safe_idx = None
        for idx, label in norm.items():
            if label in _INJECTION_ALIASES or "inject" in label or "jail" in label:
                injection_idx = idx
            elif label in _SAFE_ALIASES or "safe" in label or "benign" in label:
                safe_idx = idx
        if injection_idx is None or safe_idx is None:
            logger.warning(
                "Could not resolve INJECTION/SAFE heads from id2label=%s — "
                "falling back to conventional (safe=0, injection=1)",
                id2label,
            )
            self.safe_idx = 0
            self.injection_idx = 1
        else:
            self.safe_idx = safe_idx
            self.injection_idx = injection_idx
            logger.info(
                "Resolved label heads: safe=idx%d(%s), injection=idx%d(%s)",
                self.safe_idx, norm.get(self.safe_idx, "?"),
                self.injection_idx, norm.get(self.injection_idx, "?"),
            )

    # ── loading ────────────────────────────────────────────────────────────
    def _load_model(self) -> None:
        """Blocking model load — runs in thread pool once at startup.

        Accepts either a local checkpoint directory or a Hugging Face Hub ID.
        """
        start = time.time()
        try:
            if self._is_local_dir():
                required_files = ["config.json", "tokenizer_config.json"]
                missing = [
                    f for f in required_files
                    if not (self.model_path / f).exists()
                ]
                if missing:
                    logger.warning(
                        "Classifier dir %s is missing files %s — ML stage disabled.",
                        self.model_path, missing,
                    )
                    self.available = False
                    return
                source = str(self.model_path)
                source_kind = "local directory"
            else:
                # Treat as Hugging Face model ID. Hub download happens inside
                # from_pretrained(). On first startup this may take 30-90s
                # to fetch ~400MB; subsequent loads use the local cache.
                source = self.model_path_str
                source_kind = "Hugging Face Hub id"

            logger.info("Loading classifier (%s): %s", source_kind, source)

            self.tokenizer = AutoTokenizer.from_pretrained(source)
            self.model = AutoModelForSequenceClassification.from_pretrained(source)

            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu",
            )
            self.model.to(self.device)
            self.model.eval()

            self._resolve_label_indices()
            self._warmup()

            self.load_time_ms = (time.time() - start) * 1000
            self.available = True
            self.model_name = source

            logger.info(
                "Classifier ready — model=%s device=%s load_time=%.0fms",
                self.model_name, self.device, self.load_time_ms,
            )

        except Exception as e:
            logger.error(
                "Failed to load classifier: %s. ML stage disabled — falling back to regex-only.",
                e,
                exc_info=True,
            )
            self.available = False

    def _prep_inputs(self, text: str) -> dict[str, torch.Tensor]:
        """Tokenise + filter to the set of kwargs this model's forward accepts.

        DistilBERT's forward does NOT accept `token_type_ids`; DeBERTa-v3's
        does. Instead of hard-coding either way, we introspect the model's
        forward signature and only pass tensors that it actually expects.
        """
        enc = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        forward = self.model.forward
        accepted = getattr(forward, "__wrapped__", forward).__code__.co_varnames
        inputs = {
            k: v.to(self.device)
            for k, v in enc.items()
            if k in accepted
        }
        return inputs

    def _warmup(self) -> None:
        """Run one dummy inference to warm up the model."""
        try:
            inputs = self._prep_inputs("test prompt")
            with torch.no_grad():
                self.model(**inputs)
        except Exception as e:
            logger.debug("Warmup failed (non-critical): %s", e)

    def _predict(self, text: str) -> dict[str, Any]:
        """Run inference synchronously in a worker thread. Never raises."""
        start = time.time()
        try:
            inputs = self._prep_inputs(text)
            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)[0]

            safe_prob = float(probs[self.safe_idx].item())
            injection_prob = float(probs[self.injection_idx].item())
            label = "INJECTION" if injection_prob > safe_prob else "SAFE"
            latency_ms = (time.time() - start) * 1000

            logger.debug(
                "ML inference: label=%s inj=%.3f safe=%.3f latency=%.1fms",
                label, injection_prob, safe_prob, latency_ms,
            )

            return {
                "score": injection_prob,
                "label": label,
                "safe_prob": safe_prob,
                "injection_prob": injection_prob,
                "model": self.model_name,
                "latency_ms": latency_ms,
            }

        except Exception as e:
            logger.error("Inference error: %s", e)
            return {
                "score": 0.0,
                "label": "ERROR",
                "safe_prob": 1.0,
                "injection_prob": 0.0,
                "model": self.model_name,
                "latency_ms": 0.0,
            }

    async def classify(self, text: str) -> dict[str, Any]:
        """Async classify — non-blocking, safe to await in FastAPI.
        Returns a safe default dict when the model is unavailable; never raises."""
        if not self.available:
            return {
                "score": 0.0,
                "label": "UNAVAILABLE",
                "safe_prob": 1.0,
                "injection_prob": 0.0,
                "model": self.model_name,
                "latency_ms": 0.0,
            }
        try:
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                self.executor, self._predict, text,
            )
        except Exception as e:
            logger.warning("ML classify failed: %s", e)
            return {
                "score": 0.0,
                "label": "UNAVAILABLE",
                "safe_prob": 1.0,
                "injection_prob": 0.0,
                "model": self.model_name,
                "latency_ms": 0.0,
            }
