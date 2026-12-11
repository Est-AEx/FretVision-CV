"""
pipeline.py  (modo EN VIVO)

fotograma -> preprocesado -> marcas verdes -> (cuerda, traste) -> contactos estables
audio     -> onset -> fusión visual -> columna de tablatura

No abre cámara ni micrófono: recibe fotogramas y bloques de audio con su marca de tiempo.
(Para vídeos grabados con identificación de la nota por frecuencia usa
 core/video_processor.py  /  scripts/process_video.py)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

from fretvision.audio.onset_detector import Onset, OnsetDetector
from fretvision.core.event_fusion import EventFusion, reduce_positions
from fretvision.tablature.tablature_generator import TablatureGenerator
from fretvision.tracking.contact_tracker import ContactTracker
from fretvision.tracking.finger_tracker import FingerMark, FingerTracker
from fretvision.vision.fretboard_model import FretboardModel, FretPosition
from fretvision.vision.preprocess import FramePreprocessor


def load_config(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


class FretVisionPipeline:
    def __init__(self, model: FretboardModel, tracker: FingerTracker, detector: OnsetDetector,
                 fusion: EventFusion, tab: TablatureGenerator,
                 preproc: Optional[FramePreprocessor] = None, contacts: Optional[ContactTracker] = None):
        self.model = model
        self.tracker = tracker
        self.detector = detector
        self.fusion = fusion
        self.tab = tab
        self.preproc = preproc or FramePreprocessor()
        self.contacts = contacts or ContactTracker()
        self.pending: List[Onset] = []
        self.events: List[dict] = []
        self.last_frame: Optional[np.ndarray] = None       # fotograma ya preprocesado
        self.last_marks: List[FingerMark] = []
        self.last_contacts: List[FretPosition] = []

    @classmethod
    def from_config(cls, cfg: dict, calibration_json: Optional[str] = None,
                    frame_size: Optional[Tuple[int, int]] = None, camera_name: Optional[str] = None,
                    profile: Optional[str] = None) -> "FretVisionPipeline":
        cal = cfg.get("calibration", {}) or {}
        path = calibration_json or cal.get("json")
        if not path:
            raise ValueError("Falta calibration.json en el YAML (o --calibration).")
        model = FretboardModel.from_json(path, flip_strings=bool(cal.get("flip_strings", False)))
        if frame_size:
            model.set_frame_size(*frame_size)
        trk_cfg = cfg.get("tracker", {}) or {}
        roi = None
        if frame_size and trk_cfg.get("use_roi", True) and model.is_ready:
            roi = model.roi_mask((frame_size[1], frame_size[0]), float(trk_cfg.get("roi_margin", 0.6)))
        tracker = FingerTracker.from_config(trk_cfg, roi)
        detector = OnsetDetector.from_config(cfg.get("audio", {}))
        fusion = EventFusion.from_config(cfg.get("fusion", {}))
        tab = TablatureGenerator(max_columns=int((cfg.get("tablature", {}) or {}).get("max_columns", 24)))
        preproc = FramePreprocessor.from_config(cfg, "camera" if camera_name else "video", camera_name, profile)
        return cls(model, tracker, detector, fusion, tab, preproc, ContactTracker.from_config(cfg.get("contacts", {})))

    # -------------------------------------------------------------- visión
    def process_frame(self, frame: np.ndarray, t: float) -> Dict[int, int]:
        pre = self.preproc.apply(frame)
        self.last_frame = pre
        marks = self.tracker.detect(pre)
        positions = [self.model.locate(m.x, m.y) for m in marks]
        self.last_marks = marks
        self.last_contacts = self.contacts.update([p for p in positions if p is not None])
        reduced = reduce_positions(self.last_contacts)
        self.fusion.push_visual(t, reduced)
        return reduced

    # --------------------------------------------------------------- audio
    def process_audio_block(self, block: np.ndarray, t_start: float) -> Optional[Onset]:
        o = self.detector.process_block(block, t_start)
        if o is not None:
            self.pending.append(o)
        return o

    def add_onsets(self, onsets: List[Onset]) -> None:
        self.pending.extend(onsets)

    # ------------------------------------------------------------- fusión
    def flush(self, t_now: float) -> List[dict]:
        """Resuelve onsets cuya ventana visual ya está completa (criterio visual)."""
        done, keep = [], []
        for o in self.pending:
            if t_now >= o.time + self.fusion.window_after:
                ev = self.fusion.on_audio(o.time)
                if ev is not None:
                    ev["rms"] = o.rms
                    self.tab.add_event(ev)
                    self.events.append(ev)
                    done.append(ev)
            else:
                keep.append(o)
        self.pending = keep
        return done
