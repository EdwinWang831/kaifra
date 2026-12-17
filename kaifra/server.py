"""Coordinate HTTP, the worker thread and the native scheduler lifetime."""

import json
import signal
from contextlib import contextmanager
from threading import Event, Thread, current_thread, main_thread

from .http import make_server


class EngineService:
    def __init__(self, worker, server, metadata):
        self.worker, self.server, self.metadata = worker, server, metadata
        self.thread = Thread(
            target=server.serve_forever, name="kaifra-http", daemon=False
        )
        self.thread.start()

    def close(self):
        self.server.shutdown()
        # Complete/cancel device work before waiting for HTTP handlers to leave.
        try:
            self.worker.close()
        finally:
            if self.worker.thread is None or not self.worker.thread.is_alive():
                self.server.server_close()
                self.thread.join(5)
        if self.thread.is_alive():
            raise TimeoutError("HTTP listener did not stop")


@contextmanager
def open_http_service(worker, native, config, metadata):
    service = server = None
    try:
        worker.start()
        if native is not None:
            native.bind_worker(worker.thread)
        server = make_server(
            worker,
            ("127.0.0.1", config.port),
            protocol="openai",
            model_id=config.model or metadata["backend"],
            admission_timeout=config.admission_timeout,
        )
        service = EngineService(worker, server, metadata)
        yield service
    finally:
        if service is not None:
            service.close()
        else:
            try:
                worker.close()
            finally:
                if server is not None:
                    server.server_close()


def run_service(service):
    stop = Event()
    previous = {}
    if current_thread() is main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, lambda *_: stop.set())
    try:
        print(
            json.dumps(
                dict(
                    status="READY",
                    address=service.server.server_address,
                    metadata=service.metadata,
                    worker=service.worker.snapshot(),
                )
            ),
            flush=True,
        )
        while not stop.wait(0.25):
            if service.worker.snapshot()["status"] == "failed":
                raise RuntimeError("model worker failed; inspect the health endpoint")
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
