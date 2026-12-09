from fretvision.diagnostics.latency import LatencyMonitor

def test_latency_monitor():
    m = LatencyMonitor(3)
    m.add("capture", 10)
    m.add("capture", 20)
    assert m.summary()["capture"]["mean_ms"] == 15
