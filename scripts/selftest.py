#!/usr/bin/env python3
"""
selftest.py

Prueba de punta a punta SIN cámara ni micrófono usando un diapasón sintético y un
vídeo sintético MUY OSCURO (para comprobar también el preprocesado de brillo):

  preprocesado -> calibración -> modelo -> dedos -> audio (onsets + frecuencia)
  -> cruce nota/posición -> tablatura, MIDI, CSV -> vídeo anotado (con audio)

  python scripts/selftest.py
  python scripts/selftest.py --keep data/selftest     # conserva los archivos generados
"""
import _bootstrap  # noqa: F401
import argparse
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from fretvision.audio.audio_input import write_wav
from fretvision.audio.music_utils import midi_to_freq, name_to_midi
from fretvision.audio.pitch_detector import analyze_note
from fretvision.core import media_io
from fretvision.core.note_resolver import NoteResolver
from fretvision.core.video_processor import VideoProcessor
from fretvision.tablature.duration import assign_durations
from fretvision.tablature.midi_export import read_midi_notes, write_midi, TICKS_PER_BEAT
from fretvision.tablature.tablature_generator import TablatureGenerator
from fretvision.tracking.contact_tracker import ContactTracker
from fretvision.tracking.finger_tracker import FingerTracker
from fretvision.vision.fretboard_calibrator import calibrate_fretboard
from fretvision.vision.fretboard_model import FretboardModel, FretPosition
from fretvision.vision.preprocess import FramePreprocessor

W, H = 1920, 1080
STRING_Y = [430, 490, 550, 610]
L, NUT_X = 3000.0, W - 30
WIRE_X = {n: NUT_X - L * (1 - 2 ** (-n / 12)) for n in range(0, 25)}
GREEN = (0, 200, 0)
SR = 44100
OPEN = {1: "G2", 2: "D2", 3: "A1", 4: "E1"}


def space_x(n, w=0.5):
    return WIRE_X[n] * (1 - w) + WIRE_X[n - 1] * w


def make_scene(fingers=(), dark=1.0, seed=0):
    img = np.full((H, W, 3), (190, 195, 200), np.uint8)
    img[380:660] = (40, 55, 75)
    rng = np.random.default_rng(1)
    for y in range(380, 660, 3):
        c = int(rng.integers(-8, 8))
        cv2.line(img, (0, y), (W, y), (40 + c, 55 + c, 75 + c), 1)
    for n, x in WIRE_X.items():
        if 0 < x < W:
            cv2.line(img, (int(x), 385), (int(x), 655), (185, 190, 195), 3)
    for n in (3, 5, 7, 9, 15, 17):
        cv2.circle(img, (int(space_x(n)), (STRING_Y[1] + STRING_Y[2]) // 2), 12, (210, 210, 205), -1)
    cv2.circle(img, (int(space_x(12)), (STRING_Y[0] + STRING_Y[1]) // 2), 12, (210, 210, 205), -1)
    cv2.circle(img, (int(space_x(12)), (STRING_Y[2] + STRING_Y[3]) // 2), 12, (210, 210, 205), -1)
    for y in STRING_Y:
        for xx in range(0, W, 2):
            img[y - 1:y + 2, xx:xx + 2] = 200 if (xx // 3) % 2 == 0 else 150
    for s, f in fingers:
        cv2.circle(img, (int(space_x(f, 0.25)), STRING_Y[s - 1]), 9, GREEN, -1)
    if dark < 1.0:
        img = (img.astype(np.float32) * dark).astype(np.uint8)
        noise = np.random.default_rng(seed).normal(0, 1.5, img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img


def bass_note(freq, dur=0.6, amp=0.4):
    t = np.arange(int(dur * SR)) / SR
    x = sum(a * np.sin(2 * np.pi * freq * h * t) for h, a in ((1, 1.0), (2, 0.55), (3, 0.3), (4, 0.15)))
    return (amp * x / 1.9 * np.exp(-3.5 * t)).astype(np.float32)


def check(cond, msg):
    print(("  OK    " if cond else "  FALLA ") + msg)
    if not cond:
        check.failed += 1


check.failed = 0


def ring_score(frame, c, r):
    """Fracción de puntos de una circunferencia (c, r) que son casi blancos."""
    hits = 0
    for a in np.linspace(0, 2 * np.pi, 48, endpoint=False):
        x, y = int(c[0] + r * np.cos(a)), int(c[1] + r * np.sin(a))
        if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
            px = frame[max(0, y - 1):y + 2, max(0, x - 1):x + 2].reshape(-1, 3).astype(int)
            if (px.min(axis=1) > 215).any():
                hits += 1
    return hits / 48.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", default=None)
    args = ap.parse_args()
    tmp = Path(args.keep) if args.keep else Path(tempfile.mkdtemp(prefix="fretvision_selftest_"))
    tmp.mkdir(parents=True, exist_ok=True)

    print("1) Preprocesado de brillo")
    dark = make_scene(dark=0.22)
    cfg_pp = {"preprocess": {"profile": "auto", "profiles": {
        "default": {}, "external": {"auto_exposure": {"enabled": True, "target": 115, "max_gain": 6.0}, "gamma": 1.2},
        "video": {"auto_exposure": {"enabled": True, "target": 115, "max_gain": 6.0}}}}}
    pre = FramePreprocessor.from_config(cfg_pp, "camera", "external")
    lum = lambda im: float(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).mean())
    check(lum(pre.apply(dark)) > 2.5 * lum(dark), f"la cámara oscura se aclara ({lum(dark):.0f} -> {lum(pre.apply(dark)):.0f})")
    check(FramePreprocessor({}, "x").apply(dark) is dark, "perfil vacío = sin cambios")
    check(FramePreprocessor.from_config(cfg_pp, "video").name == "video", "archivos usan el perfil 'video'")

    print("2) Calibración y modelo sobre imagen oscura preprocesada")
    pre.reset()
    calib = calibrate_fretboard(pre.apply(dark))
    check(calib.status == "ok" and calib.anchor_source == "double_12", f"calibración ok ({calib.status})")
    import json
    jpath = tmp / "calib.json"
    jpath.write_text(json.dumps(calib.to_dict()), encoding="utf-8")
    model = FretboardModel.from_json(jpath)
    model.set_frame_size(W, H)
    for s, f in [(1, 3), (2, 5), (3, 7), (4, 9), (1, 12), (2, 2)]:
        p = model.locate(space_x(f, 0.25), STRING_Y[s - 1])
        check(p is not None and (p.string, p.fret) == (s, f), f"locate cuerda {s} traste {f}")
    c = model.fret_cell_center(1, 5)
    ex = (0.5 * (WIRE_X[4] + WIRE_X[5]), STRING_Y[1])
    check(c is not None and abs(c[0] - ex[0]) < 6 and abs(c[1] - ex[1]) < 6, "centro del segmento del traste 5 (cuerda 2)")

    print("3) Frecuencia y resolución de nota")
    f_g2 = midi_to_freq(name_to_midi("G2"))
    r = analyze_note(bass_note(f_g2), SR, 0.0)
    check(r is not None and abs(r.freq - f_g2) < 0.5, f"YIN mide G2 ({None if r is None else round(r.freq, 2)} Hz)")
    res = NoteResolver()
    e2 = midi_to_freq(name_to_midi("E2"))
    n = res.resolve({1: 3, 3: 7}, analyze_note(bass_note(e2), SR, 0.0))
    check(n.string == 3 and n.fret == 7 and n.name == "E2", f"entre 2 dedos elige el que coincide con la frecuencia ({n.string},{n.fret})")
    n = res.resolve({}, analyze_note(bass_note(midi_to_freq(name_to_midi("E1"))), SR, 0.0))
    check(n.string == 4 and n.fret == 0, "nota al aire sin dedos")
    n = res.resolve({2: 5}, None)
    check(n.method == "visual" and n.positions == {2: 5}, "sin frecuencia fiable cae al criterio visual")
    ct = ContactTracker(2, 3)
    fp = lambda s, f: FretPosition(s, f, 0, 0, s - 1, 0)
    check(ct.update([fp(1, 3)]) == [] and len(ct.update([fp(1, 3)])) == 1, "contacto se confirma al 2º fotograma")
    ct.update([]), ct.update([])
    check(len(ct.update([])) == 1 and len(ct.update([])) == 0, "contacto se suelta tras 3 fotogramas perdidos")
    d = assign_durations([0.0, 1.0, 1.5], legato=0.95, max_duration=2.0, last_duration=0.5)
    check(abs(d[0] - 0.95) < 1e-9 and abs(d[1] - 0.475) < 1e-9 and d[2] == 0.5, f"duraciones por intervalo {d}")
    mp = write_midi(tmp / "t.mid", [(0.0, 0.5, 40, 90), (1.0, 0.25, 43, 90)], 120)
    nn = read_midi_notes(mp)
    check(nn == [(0, 480, 40), (960, 1200, 43)], f"MIDI se escribe y se relee {nn}")
    tab = TablatureGenerator()
    tab.add_event({"positions": {1: 5, 2: 3}, "multiple_detection": True})
    tab.add_event({"positions": {3: 7}, "multiple_detection": False})
    tl = tab.render().splitlines()
    check(tl[0] == "1|--5!-----|" and tl[2] == "3|------7--|", "tablatura con '!' alineada")

    print("4) Vídeo sintético oscuro + audio -> procesado completo")
    fps = 25
    dur = 6.5
    timeline = [  # (t_ini, t_fin, dedos)
        (0.5, 1.5, [(2, 5)]),
        (1.5, 2.5, [(1, 3), (3, 7)]),
        (3.5, 4.5, [(2, 3), (2, 5)]),
        (5.0, 5.8, [(1, 9)]),            # dedo sin sonido -> solo punto rojo
    ]
    notes = [(1.0, "G2"), (2.0, "E2"), (3.0, "E1"), (4.0, "G2")]
    sig = 0.002 * np.random.default_rng(3).standard_normal(int(dur * SR)).astype(np.float32)
    for t0, nm in notes:
        x = bass_note(midi_to_freq(name_to_midi(nm)))
        i = int(t0 * SR)
        sig[i:i + len(x)] += x
    avi = tmp / "silent.avi"
    vw = cv2.VideoWriter(str(avi), cv2.VideoWriter_fourcc(*"MJPG"), fps, (W, H))
    for i in range(int(dur * fps)):
        tt = i / fps
        fing = [f for a, b, fs in timeline if a <= tt <= b for f in fs]
        vw.write(make_scene(fing, dark=0.22, seed=i))
    vw.release()
    wav = tmp / "toma.wav"
    write_wav(str(wav), sig, SR)
    ff = media_io.find_ffmpeg()
    check(ff is not None, "ffmpeg disponible")
    if ff is None:
        return 1
    mp4 = tmp / "toma.mp4"
    subprocess.run([ff, "-y", "-v", "error", "-i", str(avi), "-i", str(wav), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "14", "-c:a", "aac", "-shortest", str(mp4)], check=True)
    mts = tmp / "toma.MTS"
    r_mts = subprocess.run([ff, "-y", "-v", "error", "-i", str(mp4), "-c:v", "libx264", "-c:a", "ac3", "-f", "mpegts",
                            str(mts)], capture_output=True)
    cfg = {"preprocess": cfg_pp["preprocess"],
           "audio": {"sample_rate": SR}, "tracker": {"use_roi": True},
           "calibration": {"n_frames": 8}, "notes": {}, "output": {"draw_on": "enhanced"},
           "duration": {}, "midi": {"tempo_bpm": 120, "program": 34}}
    out = tmp / "out"
    import shutil
    shutil.rmtree(out, ignore_errors=True)
    shutil.rmtree(tmp / "out_mts", ignore_errors=True)
    result = VideoProcessor(cfg, profile="video").run(str(mp4), str(out))
    check(result["n_events"] == 4, f"4 notas detectadas ({result['n_events']})")
    check(result["n_matched"] == 4, f"las 4 con cuerda y traste ({result['n_matched']})")
    import csv
    rows = list(csv.DictReader(open(result["events_csv"], encoding="utf-8")))
    got = [(r["nota"], r["cuerda"], r["traste"], r["metodo"]) for r in rows]
    exp = [("G2", "2", "5", "pitch"), ("E2", "3", "7", "pitch"), ("E1", "4", "0", "pitch"), ("G2", "2", "5", "pitch")]
    check(got == exp, f"notas/cuerda/traste correctos {got}")
    check(all(abs(float(r["cents"])) < 15 for r in rows), "error de frecuencia < 15 cents")
    tabtxt = Path(result["tab"]).read_text(encoding="utf-8")
    print(tabtxt)
    tl = tabtxt.splitlines()
    check(tl[1].startswith("2|--5") and tl[2].startswith("3|") and "7" in tl[2] and "0" in tl[3] and "!" not in tabtxt,
          "tablatura: una nota por columna, sin '!' (la frecuencia elimina la ambigüedad)")
    mn = read_midi_notes(result["midi"])
    check([m[2] for m in mn] == [43, 40, 28, 43], f"MIDI: notas {[m[2] for m in mn]}")
    check(abs((mn[0][1] - mn[0][0]) - 0.95 * 2 * TICKS_PER_BEAT) <= 2, "duración MIDI = 95% del tiempo hasta la siguiente nota")

    vid = cv2.VideoCapture(result["video"])
    check(vid.isOpened() and abs(vid.get(cv2.CAP_PROP_FRAME_COUNT) - dur * fps) < 4, "vídeo anotado con la misma duración")
    check(bool(media_io.has_audio_stream(result["video"])), "el vídeo anotado conserva el audio")

    def frame_at(t):
        vid.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        return vid.read()[1]

    model2 = FretboardModel.from_json(result["calibration"])
    model2.set_frame_size(W, H)
    from fretvision.core.overlay import OverlayRenderer
    rr = OverlayRenderer(model2, (H, W), {}).ring_r
    f1 = frame_at(1.15)
    c = model2.fret_cell_center(1, 5)
    px = f1[int(c[1]) - 1:int(c[1]) + 2, int(c[0]) - 1:int(c[0]) + 2].reshape(-1, 3).mean(axis=0)
    check(px[2] > 150 and px[1] < 110 and px[0] < 110, f"punto rojo en el centro del traste 5 (BGR {px.astype(int)})")
    check(ring_score(f1, c, rr) > 0.6, f"circunferencia alrededor del punto cuando suena ({ring_score(f1, c, rr):.2f})")
    f5 = frame_at(5.4)
    c9 = model2.fret_cell_center(0, 9)
    px9 = f5[int(c9[1]) - 1:int(c9[1]) + 2, int(c9[0]) - 1:int(c9[0]) + 2].reshape(-1, 3).mean(axis=0)
    check(px9[2] > 150 and px9[1] < 110, "punto rojo cuando el dedo toca sin sonar")
    check(ring_score(f5, c9, rr) < 0.2, "sin circunferencia cuando no suena")
    leg = lambda im: im[10:130, W - 420:W - 8].astype(int)
    check(np.abs(leg(frame_at(1.2)) - leg(frame_at(2.2))).mean() > 1.0, "la leyenda cambia con cada nota")
    cv2.imwrite(str(tmp / "frame_nota.png"), f1)
    vid.release()

    if r_mts.returncode == 0 and mts.exists():
        r_mts_out = tmp / "out_mts"
        ok = True
        try:
            res2 = VideoProcessor(cfg, profile="video").run(str(mts), str(r_mts_out), max_seconds=3.5, write_video=False)
            ok = res2["n_events"] >= 2
        except Exception as exc:
            print("   ", exc)
            ok = False
        check(ok, "un archivo .MTS (transport stream) también se procesa")

    print(f"\nArchivos de prueba en {tmp}")
    print("RESULTADO:", "TODO OK" if check.failed == 0 else f"{check.failed} comprobaciones fallaron")
    return 0 if check.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
