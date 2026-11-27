"""One spawned worker, bounded queues, and explicit demand for each action frame."""
import multiprocessing as mp
from pathlib import Path
from queue import Empty, Full
import traceback


def worker_main(requests, replies, stop, output):
    parent = mp.parent_process()
    engine = None

    def alive():
        return not stop.is_set() and (parent is None or parent.is_alive())

    def tell(request_id, kind, payload):
        while alive():
            try:
                replies.put((request_id, kind, payload), timeout=.15)
                return
            except Full:
                continue

    try:
        while alive():
            try:
                request_id, command, arguments = requests.get(timeout=.15)
            except Empty:
                continue
            if not alive():
                break
            try:
                if engine is None:
                    tell(request_id, "progress", "Đang xác minh manifest và khởi tạo Torch trên CPU…")
                    from .engine import Engine
                    engine = Engine(Path(output))
                if command == "prepare":
                    def progress(message):
                        if not alive():
                            raise InterruptedError("Đang đóng worker")
                        tell(request_id, "progress", message)
                    result = engine.prepare(arguments, progress)
                elif command == "advance":
                    result = engine.advance()
                elif command == "save":
                    result = str(engine.save())
                elif command == "describe":
                    result = engine.describe()
                else:
                    raise ValueError(f"Lệnh demo không hợp lệ: {command}")
            except Exception as error:
                tell(request_id, "error", {"message": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()})
            else:
                tell(request_id, "result", result)
    finally:
        # Joinable queue feeder threads must not block child exit if the window has closed.
        replies.cancel_join_thread()
        if engine is not None:
            engine.close_rollout()


class WorkerClient:
    def __init__(self, output):
        ctx = mp.get_context("spawn")
        self.requests = ctx.Queue(maxsize=1)
        self.replies = ctx.Queue(maxsize=8)
        self.stop = ctx.Event()
        self.process = ctx.Process(target=worker_main, args=(self.requests, self.replies, self.stop, str(output)),
                                   name="PCGRL demo inference", daemon=True)
        try:
            self.process.start()
        except Exception:
            self.requests.close()
            self.replies.close()
            raise
        self.sequence = 0

    def send(self, command, arguments=None):
        if not self.process.is_alive():
            raise RuntimeError("Tiến trình suy luận đã thoát")
        self.sequence += 1
        self.requests.put_nowait((self.sequence, command, arguments))
        return self.sequence

    def begin_close(self):
        self.stop.set()

    def cleanup(self):
        self.process.join(timeout=0)
        result = {"pid": self.process.pid, "exitcode": self.process.exitcode}
        if result["exitcode"] is None:
            raise RuntimeError("Worker chưa thoát")
        self.process.close()
        for channel in (self.requests, self.replies):
            channel.cancel_join_thread()
            channel.close()
        return result

    def close(self, timeout=5):
        self.begin_close()
        self.process.join(timeout=timeout)
        forced = self.process.is_alive()
        if forced:
            self.process.terminate()
            self.process.join(timeout=timeout)
        return {**self.cleanup(), "forced": forced}
