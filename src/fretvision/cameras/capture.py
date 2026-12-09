
from dataclasses import dataclass
from queue import Queue, Empty, Full
from threading import Thread, Event
from time import perf_counter_ns
import cv2

@dataclass
class FramePacket:
    camera: str
    frame: object
    timestamp_ns: int
    sequence: int

class CameraWorker:
    def __init__(self, name, spec, queue_size=2):
        self.name, self.spec = name, spec
        self.queue = Queue(maxsize=max(1, queue_size))
        self.stop_event = Event()
        self.thread = None
        self.cap = None
        self.error = None
        self.dropped_frames = 0
        self.sequence = 0

    def _open(self):
        backend = self.spec.get("backend", "auto")
        if backend == "dshow":
            self.cap = cv2.VideoCapture(int(self.spec["index"]), cv2.CAP_DSHOW)
        elif backend == "msmf":
            self.cap = cv2.VideoCapture(int(self.spec["index"]), cv2.CAP_MSMF)
        else:
            self.cap = cv2.VideoCapture(int(self.spec["index"]))
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {self.name}, index={self.spec['index']}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.spec.get("width", 1280)))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.spec.get("height", 720)))
        self.cap.set(cv2.CAP_PROP_FPS, int(self.spec.get("fps", 30)))
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def _push_latest(self, packet):
        try:
            self.queue.put_nowait(packet)
        except Full:
            try:
                self.queue.get_nowait()
                self.dropped_frames += 1
            except Empty:
                pass
            try:
                self.queue.put_nowait(packet)
            except Full:
                self.dropped_frames += 1

    def _loop(self):
        try:
            self._open()
            while not self.stop_event.is_set():
                ok, frame = self.cap.read()
                ts = perf_counter_ns()
                if not ok or frame is None:
                    self.error = RuntimeError(f"Frame read failed: {self.name}")
                    break
                self._push_latest(FramePacket(self.name, frame, ts, self.sequence))
                self.sequence += 1
        except Exception as exc:
            self.error = exc
        finally:
            if self.cap is not None:
                self.cap.release()

    def start(self):
        self.stop_event.clear()
        self.thread = Thread(target=self._loop, name=f"camera-{self.name}", daemon=True)
        self.thread.start()
        return self

    def read(self, timeout=1.0):
        if self.error:
            raise RuntimeError(str(self.error)) from self.error
        try:
            return self.queue.get(timeout=timeout)
        except Empty as exc:
            if self.error:
                raise RuntimeError(str(self.error)) from self.error
            raise TimeoutError(f"No frame from {self.name}") from exc

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=2)
        if self.cap is not None:
            self.cap.release()

class DualCameraRig:
    def __init__(self, config):
        self.workers = {}
        for name in ("front", "headstock"):
            spec = config.get(name, {})
            if spec.get("enabled", True):
                self.workers[name] = CameraWorker(name, spec, spec.get("queue_size", 2))

    def start(self):
        for worker in self.workers.values():
            worker.start()
        return self

    def read_pair(self, timeout=1.0):
        if set(self.workers) != {"front", "headstock"}:
            raise RuntimeError("Both cameras must be enabled")
        return self.workers["front"].read(timeout), self.workers["headstock"].read(timeout)

    def diagnostics(self):
        return {k: {"frames": v.sequence, "dropped": v.dropped_frames,
                    "error": str(v.error) if v.error else None}
                for k, v in self.workers.items()}

    def stop(self):
        for worker in self.workers.values():
            worker.stop()

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.stop()
