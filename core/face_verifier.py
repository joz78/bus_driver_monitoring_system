"""
core/face_verifier.py

Face verification using PyTorch + torchvision MobileNetV3-Small (pretrained).

How it works
────────────
1.  A pretrained MobileNetV3-Small (ImageNet weights) is loaded — no training needed.
2.  Its final classifier is stripped, leaving a 576-d feature extractor.
3.  On first run the system auto-enrolls the driver: captures ENROLL_FRAMES frames,
    averages their embeddings, and saves a driver_embedding.pt to models/.
4.  Every FACE_VERIFY_INTERVAL seconds the live embedding is compared to the stored
    one via cosine similarity. Score ≥ FACE_CONFIDENCE_THRESHOLD → verified.

PC ↔ Pi portability
────────────────────
Pure PyTorch CPU — identical code and weights on both platforms.
Pi install:
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
"""

import cv2
import time
import logging
import os
import numpy as np
from pathlib import Path
from config.settings import Settings
from core.result import MonitorResult

# ImageNet normalisation constants
_INPUT_SIZE    = (224, 224)
_MEAN          = [0.485, 0.456, 0.406]
_STD           = [0.229, 0.224, 0.225]
_ENROLL_FRAMES = 30   # frames averaged to build the driver embedding


class FaceVerifier:
    def __init__(self, settings: Settings):
        self.s   = settings
        self.log = logging.getLogger(__name__)

        self._model     = None
        self._device    = None
        self._embedding = None   # stored driver embedding tensor (1, 576)
        self._enrolled  = False

        self._last_verify_time = 0.0
        self._last_result      = (False, 0.0, "")
        self._enroll_buf       = []

        self._load_model()
        self._load_embedding()

    # ══════════════════════════════════════════════════════════════════════════
    # Public API
    # ══════════════════════════════════════════════════════════════════════════

    def verify(self, frame: np.ndarray, result: MonitorResult) -> MonitorResult:
        if self._model is None:
            result.warnings.append("Face verifier not loaded — check PyTorch install.")
            return result

        # Auto-enrolment on first launch
        if not self._enrolled:
            return self._run_enrolment(frame, result)

        # Throttled verification
        now = time.time()
        if now - self._last_verify_time < self.s.FACE_VERIFY_INTERVAL:
            result.face_verified, result.face_confidence, result.face_id = self._last_result
            return result

        self._last_verify_time = now
        verified, score, face_id = self._compare(frame)
        self._last_result = (verified, score, face_id)

        result.face_verified   = verified
        result.face_confidence = score
        result.face_id         = face_id
        return result

    def enroll_new_driver(self):
        """Re-enroll a new driver. Call this before handing the wheel to someone else."""
        self._enrolled   = False
        self._enroll_buf = []
        self._embedding  = None
        self.log.info("Re-enrolment triggered — look at the camera.")

    # ══════════════════════════════════════════════════════════════════════════
    # Model loading
    # ══════════════════════════════════════════════════════════════════════════

    def _load_model(self):
        try:
            import torch
            import torchvision.models as models

            self._device = torch.device("cpu")

            # Pretrained MobileNetV3-Small — fast on Pi CPU, ships in torchvision
            weights          = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
            backbone         = models.mobilenet_v3_small(weights=weights)

            # Strip the classifier — keep only the feature extractor (outputs 576-d)
            self._model = torch.nn.Sequential(*list(backbone.children())[:-1])
            self._model.eval()
            self._model.to(self._device)

            self.log.info(
                f"MobileNetV3-Small loaded (pretrained ImageNet, CPU={self._device}). "
                "Embedding dim: 576."
            )
        except ImportError:
            self.log.error(
                "PyTorch / torchvision not found.\n"
                "Install with:\n"
                "  pip install torch torchvision "
                "--index-url https://download.pytorch.org/whl/cpu"
            )
        except Exception as e:
            self.log.error(f"Model load failed: {e}")

    # ══════════════════════════════════════════════════════════════════════════
    # Embedding helpers
    # ══════════════════════════════════════════════════════════════════════════

    def _preprocess(self, frame: np.ndarray):
        """BGR OpenCV frame → normalised (1, 3, 224, 224) torch tensor."""
        import torch

        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, _INPUT_SIZE).astype(np.float32) / 255.0
        for c in range(3):
            resized[:, :, c] = (resized[:, :, c] - _MEAN[c]) / _STD[c]

        return torch.from_numpy(
            resized.transpose(2, 0, 1)
        ).unsqueeze(0).to(self._device)

    def _embed(self, frame: np.ndarray):
        """Extract L2-normalised 576-d embedding from a frame."""
        import torch
        import torch.nn.functional as F

        with torch.no_grad():
            feat = self._model(self._preprocess(frame))  # (1, 576, 1, 1)
            feat = feat.view(feat.size(0), -1)            # (1, 576)
            return F.normalize(feat, dim=1)               # unit vector

    @staticmethod
    def _cosine_sim(a, b) -> float:
        """Cosine similarity between two unit tensors → float [0, 1]."""
        return float((a * b).sum().clamp(0.0, 1.0).item())

    # ══════════════════════════════════════════════════════════════════════════
    # Auto-enrolment
    # ══════════════════════════════════════════════════════════════════════════

    def _run_enrolment(self, frame: np.ndarray, result: MonitorResult) -> MonitorResult:
        import torch
        import torch.nn.functional as F

        self._enroll_buf.append(self._embed(frame))
        n = len(self._enroll_buf)

        result.face_id         = f"Enrolling {n}/{_ENROLL_FRAMES} — look at camera"
        result.face_verified   = False
        result.face_confidence = 0.0

        if n >= _ENROLL_FRAMES:
            stacked          = torch.cat(self._enroll_buf, dim=0)       # (N, 576)
            self._embedding  = F.normalize(stacked.mean(dim=0, keepdim=True), dim=1)
            self._enrolled   = True
            self._enroll_buf = []
            self._save_embedding()
            self.log.info("Driver enrolled and embedding saved.")

        return result

    # ══════════════════════════════════════════════════════════════════════════
    # Verification
    # ══════════════════════════════════════════════════════════════════════════

    def _compare(self, frame: np.ndarray):
        try:
            score    = self._cosine_sim(self._embed(frame), self._embedding)
            verified = score >= self.s.FACE_CONFIDENCE_THRESHOLD
            face_id  = "Driver-OK" if verified else "Unknown"
            return verified, score, face_id
        except Exception as e:
            self.log.error(f"Verification error: {e}")
            return False, 0.0, ""

    # ══════════════════════════════════════════════════════════════════════════
    # Embedding persistence
    # ══════════════════════════════════════════════════════════════════════════

    def _embedding_path(self) -> Path:
        # Saved alongside other model files for easy rsync to Pi
        return Path("models") / "driver_embedding.pt"

    def _save_embedding(self):
        import torch
        try:
            path = self._embedding_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self._embedding, path)
            self.log.info(f"Embedding saved → {path}")
        except Exception as e:
            self.log.error(f"Could not save embedding: {e}")

    def _load_embedding(self):
        import torch
        path = self._embedding_path()
        if path.exists():
            try:
                self._embedding = torch.load(
                    path, map_location=self._device, weights_only=True
                )
                self._enrolled = True
                self.log.info(f"Driver embedding loaded from {path}")
            except Exception as e:
                self.log.warning(f"Embedding load failed ({e}) — will re-enroll.")
        else:
            self.log.info(
                "No embedding found — auto-enrolment will run on first launch. "
                "Sit in front of the camera."
            )
