"""Captura de audio con callback de sounddevice -> ring buffer de samples.

TODO(m4): RawInputStream con sample_rate/block_size de config.audio;
el ring buffer debe cubrir validate_wait_ms + onset_window_ms con margen.
"""
