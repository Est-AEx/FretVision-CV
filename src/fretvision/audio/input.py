
def record_block(sample_rate=44100, blocksize=2048, channels=1, device=None):
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError("Install audio extras: pip install -e '.[audio]'") from exc
    return sd.rec(blocksize, samplerate=sample_rate, channels=channels,
                  dtype="float32", device=device, blocking=True)
