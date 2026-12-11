"""
video_processor.py

Procesa un vídeo YA GRABADO (mp4, MTS, mov, mkv...) con el audio del bajo y produce:

  <stem>_fretvision.mp4   copia del vídeo con cuerdas, trastes, referencias, puntos rojos,
                          anillos y leyenda (con el audio original)
  <stem>_tab.txt          tablatura
  <stem>.mid              secuencia MIDI (duraciones por tiempo hasta la siguiente nota)
  <stem>_events.csv       una fila por nota (para depurar)
  <stem>_calibration.json / _calibration_diagnostic.png

Flujo
  1. audio  -> onsets + altura (YIN)                      (AudioAnalysis)
  2. calibración del diapasón con fotogramas del propio vídeo (cámara fija)
  3. pasada 1: marcas verdes -> contactos -> candidatos por onset -> nota (NoteResolver)
  4. duraciones por intervalo entre notas, tablatura, MIDI, CSV
  5. pasada 2: dibujar y escribir el vídeo anotado
"""

from __future__ import annotations

import csv
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from fretvision.audio.audio_analysis import AudioAnalysis, AudioNote
from fretvision.audio.audio_input import read_wav
from fretvision.core import media_io
from fretvision.core.event_fusion import EventFusion, reduce_positions
from fretvision.core.note_resolver import NoteResolver, ResolvedNote
from fretvision.core.overlay import OverlayRenderer
from fretvision.tablature.duration import assign_durations, estimate_bpm
from fretvision.tablature.midi_export import write_midi
from fretvision.tablature.tablature_generator import TablatureGenerator
from fretvision.tracking.contact_tracker import ContactTracker
from fretvision.tracking.finger_tracker import FingerTracker
from fretvision.vision.fretboard_calibrator import (CalibratorParams, FretboardCalibration,
                                                    calibrate_fretboard, draw_calibration)
from fretvision.vision.fretboard_model import FretboardModel, FretPosition
from fretvision.vision.preprocess import FramePreprocessor


@dataclass
class NoteEvent:
    note: AudioNote
    resolved: ResolvedNote
    duration: float = 0.0


# --------------------------------------------------------------------------- calibración
def _calib_params(cfg: dict) -> CalibratorParams:
    p = CalibratorParams()
    for k, v in ((cfg.get("calibration", {}) or {}).get("params", {}) or {}).items():
        if hasattr(p, k):
            setattr(p, k, v)
    return p


def _calib_score(c: FretboardCalibration) -> float:
    if len(c.strings) != 4 or c.lattice is None:
        return -1.0
    obs = sum(1 for w in c.wires if w.observed)
    return (1000.0 if c.status == "ok" else 0.0) + 10.0 * obs + 5.0 * len(c.markers) - c.lattice.residual_px


def auto_calibrate_video(video: str, preproc: FramePreprocessor, cfg: dict, n_samples: int = 15):
    """Calibra con varios fotogramas repartidos por el vídeo y se queda con el mejor.

    Lectura SECUENCIAL (grab/retrieve) en vez de saltar con CAP_PROP_POS_FRAMES: en archivos MTS
    y otros transport streams los saltos no son fiables.
    """
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if total > 0:
        targets = sorted(set(np.linspace(0.02 * total, 0.98 * total, n_samples).astype(int).tolist()))
    else:
        step = max(1, int(fps * 2))
        targets = [i * step for i in range(n_samples)]
    params = _calib_params(cfg)
    best, best_score, best_frame = None, -2.0, None
    idx = 0
    ti = 0
    while ti < len(targets):
        if not cap.grab():
            break
        if idx == targets[ti]:
            ok, fr = cap.retrieve()
            ti += 1
            if ok:
                preproc.reset()
                pre = preproc.apply(fr)
                c = calibrate_fretboard(pre, params)
                sc = _calib_score(c)
                if sc > best_score:
                    best, best_score, best_frame = c, sc, pre
        idx += 1
    cap.release()
    return best, best_frame


# --------------------------------------------------------------------------- proceso
class VideoProcessor:
    def __init__(self, cfg: dict, profile: Optional[str] = None, log=print):
        self.cfg = cfg or {}
        self.profile = profile
        self.log = log

    def _preproc(self) -> FramePreprocessor:
        return FramePreprocessor.from_config(self.cfg, source="video", override=self.profile)

    # ------------------------------------------------------------------ run
    def run(self, video: str, out_dir: str, calibration_json: Optional[str] = None,
            recalibrate: bool = False, av_offset: float = 0.0, max_seconds: Optional[float] = None,
            write_video: bool = True, show: bool = False) -> Dict[str, object]:
        cfg, log = self.cfg, self.log
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = Path(video).stem
        work = out / "_work"
        work.mkdir(exist_ok=True)

        readable = media_io.ensure_readable(video, str(work))
        w, h, fps, n_frames = media_io.video_info(readable)
        vcfg = cfg.get("video", {}) or {}
        if vcfg.get("fps_override"):
            fps = float(vcfg["fps_override"])
        if not fps or fps <= 1:
            fps = 30.0
        log(f"Vídeo: {video}  {w}x{h} @ {fps:.2f} fps  ({n_frames} fotogramas)")

        preproc = self._preproc()
        log("Preprocesado: " + preproc.describe())

        # 1) audio ------------------------------------------------------------
        acfg = cfg.get("audio", {}) or {}
        sr = int(acfg.get("sample_rate", 44100))
        wav = media_io.extract_audio(video, str(work / f"{stem}.wav"), sr)
        samples, sr = read_wav(str(wav))
        analysis = AudioAnalysis(samples, sr, acfg, av_offset)
        notes = analysis.run()
        log("Audio: " + analysis.summary())
        if max_seconds:
            notes = [n for n in notes if n.time <= max_seconds]

        # 2) calibración --------------------------------------------------------
        cal_path = Path(calibration_json) if calibration_json else out / f"{stem}_calibration.json"
        if cal_path.exists() and not recalibrate:
            log(f"Calibración reutilizada: {cal_path}")
        else:
            log("Calibrando el diapasón con fotogramas del vídeo ...")
            calib, frame_c = auto_calibrate_video(readable, preproc, cfg,
                                                  int((cfg.get("calibration", {}) or {}).get("n_frames", 15)))
            if calib is None:
                raise RuntimeError("No se pudo leer ningún fotograma para calibrar.")
            cal_path.write_text(json.dumps(calib.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
            diag = out / f"{stem}_calibration_diagnostic.png"
            cv2.imwrite(str(diag), draw_calibration(calib))
            log(f"  estado={calib.status}  cuerdas={len(calib.strings)}  "
                f"trastes obs={sum(x.observed for x in calib.wires)}  numeración={'sí' if calib.numbering_ok else 'NO'}")
            for m in calib.warnings:
                log("  AVISO: " + m)
            if calib.status != "ok":
                raise RuntimeError(
                    "Calibración incompleta (hace falta ver las 4 cuerdas, varios trastes y el marcador "
                    f"doble del traste 12). Revisa {diag}. Prueba otro perfil de preprocesado o "
                    "calibration.params.deskew_range_deg en el YAML.")
        flip = bool((cfg.get("calibration", {}) or {}).get("flip_strings", False))
        model = FretboardModel.from_json(cal_path, flip_strings=flip)
        model.set_frame_size(w, h)
        for m in model.warnings:
            log("AVISO: " + m)

        # 3) pasada 1 -----------------------------------------------------------
        tcfg = cfg.get("tracker", {}) or {}
        roi = model.roi_mask((h, w), float(tcfg.get("roi_margin", 0.6))) if tcfg.get("use_roi", True) else None
        tracker = FingerTracker.from_config(tcfg, roi)
        contacts_tr = ContactTracker.from_config(cfg.get("contacts", {}))
        fusion = EventFusion.from_config(cfg.get("fusion", {}))
        resolver = NoteResolver.from_config(cfg.get("notes", {}))

        cap = cv2.VideoCapture(readable)
        preproc.reset()
        pending = sorted(notes, key=lambda n: n.time)
        events: List[NoteEvent] = []
        frame_contacts: List[List[tuple]] = []

        def resolve_due(t_now: float, force: bool = False):
            while pending and (force or t_now >= pending[0].time + fusion.window_after):
                n = pending.pop(0)
                cmap, _ = fusion.window_positions(n.time)
                res = resolver.resolve(cmap, n.pitch)
                if res is not None:
                    events.append(NoteEvent(n, res))

        i = 0
        limit = int(max_seconds * fps) if max_seconds else None
        log("Pasada 1: detectando dedos y notas ...")
        while True:
            ok, frame = cap.read()
            if not ok or (limit is not None and i >= limit):
                break
            t = i / fps
            pre = preproc.apply(frame)
            positions = [model.locate(m.x, m.y) for m in tracker.detect(pre)]
            active = contacts_tr.update([p for p in positions if p is not None])
            fusion.push_visual(t, reduce_positions(active))
            frame_contacts.append([(p.string_index, p.string, p.fret) for p in active])
            resolve_due(t)
            i += 1
            if n_frames and i % max(1, n_frames // 10) == 0:
                log(f"  {100 * i // n_frames}%")
        cap.release()
        resolve_due(i / fps, force=True)
        total_frames = i

        # 4) duraciones, tablatura, MIDI, CSV ---------------------------------------
        dcfg = cfg.get("duration", {}) or {}
        durs = assign_durations([e.note.time for e in events], float(dcfg.get("legato", 0.95)),
                                float(dcfg.get("max_duration", 2.0)), float(dcfg.get("min_duration", 0.06)),
                                float(dcfg.get("last_duration", 0.5)))
        for e, d in zip(events, durs):
            e.duration = d

        tab = TablatureGenerator(max_columns=int((cfg.get("tablature", {}) or {}).get("max_columns", 24)))
        for e in events:
            r = e.resolved
            if r.string is not None:
                tab.add_event({"positions": r.positions or {r.string: r.fret},
                               "multiple_detection": r.multiple_detection})
        tab_path = out / f"{stem}_tab.txt"
        tab.save(tab_path)

        mcfg = cfg.get("midi", {}) or {}
        peak = max([e.note.rms for e in events] + [1e-9])
        midi_notes = []
        for e in events:
            if e.resolved.midi is None:
                continue
            vel = int(40 + 87 * min(1.0, e.note.rms / peak))
            midi_notes.append((e.note.time, e.duration, e.resolved.midi, vel))
        midi_path = write_midi(out / f"{stem}.mid", midi_notes, float(mcfg.get("tempo_bpm", 120)),
                               int(mcfg.get("program", 34)))

        csv_path = out / f"{stem}_events.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["tiempo_s", "duracion_s", "nota", "cuerda", "traste", "metodo", "hz_medido",
                         "hz_esperado", "cents", "confianza", "rms"])
            for e in events:
                r = e.resolved
                wr.writerow([f"{e.note.time:.3f}", f"{e.duration:.3f}", r.name, r.string, r.fret, r.method,
                             "" if r.freq_measured is None else f"{r.freq_measured:.2f}",
                             "" if r.freq_expected is None else f"{r.freq_expected:.2f}",
                             "" if r.cents_error is None else f"{r.cents_error:+.1f}",
                             f"{r.confidence:.2f}", f"{e.note.rms:.4f}"])

        matched = sum(1 for e in events if e.resolved.string is not None)
        log(f"Notas: {len(events)} (con posición: {matched}, solo altura: {len(events) - matched}); "
            f"tempo orientativo: {estimate_bpm([e.note.time for e in events])} BPM")
        log("\n" + tab.render() + "\n")

        result: Dict[str, object] = {"tab": str(tab_path), "midi": str(midi_path), "events_csv": str(csv_path),
                                     "calibration": str(cal_path), "n_events": len(events), "n_matched": matched,
                                     "fps": fps, "frames": total_frames}

        # 5) pasada 2: vídeo anotado -----------------------------------------------
        if write_video:
            vid_path = out / f"{stem}_fretvision.mp4"
            self._render(readable, video, vid_path, model, events, frame_contacts, preproc, fps, (w, h), show)
            result["video"] = str(vid_path)
            log(f"Vídeo anotado: {vid_path}")
        log(f"Tablatura: {tab_path}\nMIDI: {midi_path}\nEventos: {csv_path}")
        return result

    # ------------------------------------------------------------------ render
    def _render(self, readable, original, vid_path, model, events, frame_contacts, preproc, fps, size, show):
        cfg = self.cfg
        ocfg = cfg.get("output", {}) or {}
        w, h = size
        renderer = OverlayRenderer(model, (h, w), ocfg)
        draw_enhanced = str(ocfg.get("draw_on", "enhanced")) == "enhanced"
        hold = float(ocfg.get("ring_min_seconds", 0.15))
        tmp = str(Path(vid_path).with_suffix(".silent.mp4"))
        vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not vw.isOpened():
            raise RuntimeError("No se pudo crear el vídeo de salida (VideoWriter).")
        cap = cv2.VideoCapture(readable)
        preproc.reset()
        ev_sorted = sorted(events, key=lambda e: e.note.time)
        j = -1
        self.log("Pasada 2: dibujando el vídeo ...")
        for i, contacts in enumerate(frame_contacts):
            ok, frame = cap.read()
            if not ok:
                break
            t = i / fps
            base = preproc.apply(frame) if draw_enhanced else frame
            img = base.copy()
            while j + 1 < len(ev_sorted) and ev_sorted[j + 1].note.time <= t:
                j += 1
            legend = ev_sorted[j].resolved if j >= 0 else None
            active_note = None
            if j >= 0:
                e = ev_sorted[j]
                end = max(e.note.end, e.note.time + hold)
                if t <= end:
                    active_note = e.resolved
            cps = [FretPosition(string=s, fret=f, x=0, y=0, string_index=si, dist_px=0) for si, s, f in contacts]
            renderer.draw(img, cps, active_note, legend, legend_active=active_note is not None)
            vw.write(img)
            if show:
                cv2.imshow("FretVision", cv2.resize(img, None, fx=min(1.0, 1280 / w), fy=min(1.0, 1280 / w)))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        vw.release()
        cap.release()
        if show:
            cv2.destroyAllWindows()
        media_io.mux_audio(tmp, original, str(vid_path), int(ocfg.get("crf", 20)))
        try:
            Path(tmp).unlink()
        except OSError:
            pass
