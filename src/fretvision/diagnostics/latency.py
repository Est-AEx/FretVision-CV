"""Medición de tiempos de software por etapa."""
from collections import defaultdict, deque
from contextlib import contextmanager
from time import perf_counter

class LatencyMonitor:
    def __init__(self, history=500):
        if history < 1:
            raise ValueError("history debe ser >= 1")
        self.samples = defaultdict(lambda: deque(maxlen=history))

    @contextmanager
    def measure(self, stage):
        start = perf_counter()
        try:
            yield
        finally:
            self.add(stage, (perf_counter()-start)*1000)

    def add(self, stage, milliseconds):
        if milliseconds < 0:
            raise ValueError("latencia negativa")
        self.samples[stage].append(float(milliseconds))

    def summary(self):
        report = {}
        for stage, values in self.samples.items():
            arr = sorted(values)
            if not arr:
                continue
            def pct(p):
                return float(arr[min(len(arr)-1, round((len(arr)-1)*p))])
            report[stage] = {
                "count": len(arr), "mean_ms": sum(arr)/len(arr),
                "p50_ms": pct(.50), "p95_ms": pct(.95), "max_ms": arr[-1]
            }
        return report
