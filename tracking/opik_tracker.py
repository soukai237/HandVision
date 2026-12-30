from __future__ import annotations

import atexit
import functools
import logging
import queue
import threading
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from typing import Any

from tracking._utils import sanitize
from tracking.config import OpikSettings, get_opik_settings

LOGGER = logging.getLogger(__name__)

ASYNC_QUEUE_SIZE = 32
_ASYNC_GET_TIMEOUT_S = 0.2

_current_trace: ContextVar[Any | None] = ContextVar("opik_current_trace", default=None)
_current_span: ContextVar[Any | None] = ContextVar("opik_current_span", default=None)
_sync_suppressed: ContextVar[bool] = ContextVar("opik_sync_suppressed", default=False)

_tracker_lock = threading.Lock()
_cached_tracker: OpikTracker | None = None
_cached_key: tuple[Any, ...] | None = None


def error_info_from_exception(exc: BaseException) -> dict[str, str]:

    return {
        "exception_type": type(exc).__name__,
        "message": str(exc)[:500],
        "traceback": traceback.format_exc(limit=10)[-1500:],
    }


class _NoopHandle:
    def set_output(self, output: Any) -> None:
        return None

    def update(self, *, output: Any = None, metadata: Mapping[str, Any] | None = None) -> None:
        return None

    def set_error(self, exc: BaseException) -> None:
        return None


class TrackHandle:
    def __init__(
        self,
        tracker: OpikTracker,
        obj: Any,
        *,
        start_time: datetime,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self._tracker = tracker
        self._obj = obj
        self._start_perf = time.perf_counter()
        self._start_time = start_time
        self._metadata: dict[str, Any] = sanitize(dict(metadata or {})) or {}
        self._output: Any = None
        self._error_info: dict[str, Any] | None = None
        self._finished = False

    def set_output(self, output: Any) -> None:
        self._output = sanitize(output)

    def update(self, *, output: Any = None, metadata: Mapping[str, Any] | None = None) -> None:
        if output is not None:
            self.set_output(output)
        if metadata:
            merged = dict(self._metadata)
            merged.update(sanitize(dict(metadata)) or {})
            self._metadata = merged

    def set_error(self, exc: BaseException) -> None:
        self._error_info = error_info_from_exception(exc)
        self._metadata["status"] = "error"

    def finish(self) -> None:
        if self._finished:
            return
        self._finished = True
        duration_ms = max(0.0, (time.perf_counter() - self._start_perf) * 1000.0)
        metadata = dict(self._metadata)
        metadata.setdefault("status", "ok")
        metadata["duration_ms"] = round(duration_ms, 3)
        kwargs: dict[str, Any] = {
            "end_time": datetime.now(UTC),
            "metadata": sanitize(metadata),
        }
        if self._output is not None:
            kwargs["output"] = sanitize(self._output)
        if self._error_info is not None:
            kwargs["error_info"] = sanitize(self._error_info)
        try:
            self._obj.end(**kwargs)
        except Exception as exc:
            self._tracker._warn_once("Clôture d'un élément Opik impossible", exc)


class OpikTracker:
    def __init__(self, settings: OpikSettings | None = None) -> None:
        self.settings = settings or get_opik_settings()
        self._client: Any | None = None
        self._client_lock = threading.Lock()
        self._failed = False
        self._last_error: str | None = None
        self._warned = False
        self._queue: queue.Queue[dict[str, Any] | None] | None = None
        self._worker: threading.Thread | None = None
        self._queue_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._dropped_events = 0

    @property
    def configured(self) -> bool:

        return self.settings.enabled

    @property
    def active(self) -> bool:

        return self._client is not None

    @property
    def error(self) -> str | None:

        return self._last_error

    @property
    def dropped_events(self) -> int:

        return self._dropped_events

    def _warn_once(self, message: str, exc: BaseException) -> None:
        self._last_error = f"{type(exc).__name__}: {exc}"
        if not self._warned:
            self._warned = True
            LOGGER.warning("%s : %s", message, self._last_error)

    def ensure_client(self) -> bool:

        if not self.configured or self._failed:
            return False
        if self._client is not None:
            return True
        with self._client_lock:
            if not self.configured or self._failed:
                return False
            if self._client is not None:
                return True
            try:
                import opik

                kwargs: dict[str, Any] = {
                    "project_name": self.settings.project_name,
                    "batching": True,
                }
                if self.settings.workspace:
                    kwargs["workspace"] = self.settings.workspace
                if self.settings.api_key:
                    kwargs["api_key"] = self.settings.api_key
                self._client = opik.Opik(**kwargs)
                return True
            except Exception as exc:
                self._failed = True
                self._warn_once("Initialisation du client Opik impossible", exc)
                return False

    @contextmanager
    def trace_context(
        self,
        name: str,
        *,
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
        tags: Sequence[str] | None = None,
    ) -> Iterator[TrackHandle | _NoopHandle]:
        if not self.ensure_client():
            yield _NoopHandle()
            return
        try:
            obj = self._client.trace(
                name=name,
                input=sanitize(input),
                metadata=sanitize(metadata),
                tags=list(tags or []),
            )
        except Exception as exc:
            self._warn_once("Création du trace Opik impossible", exc)
            yield _NoopHandle()
            return
        handle = TrackHandle(self, obj, start_time=datetime.now(UTC), metadata=metadata)
        token_trace = _current_trace.set(obj)
        token_span = _current_span.set(None)
        try:
            yield handle
        except BaseException as exc:
            handle.set_error(exc)
            raise
        finally:
            handle.finish()
            _current_span.reset(token_span)
            _current_trace.reset(token_trace)

    @contextmanager
    def span_context(
        self,
        name: str,
        *,
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
        tags: Sequence[str] | None = None,
    ) -> Iterator[TrackHandle | _NoopHandle]:
        if not self.ensure_client():
            yield _NoopHandle()
            return
        parent_span = _current_span.get()
        parent_trace = _current_trace.get()
        token_trace = None
        token_span = None
        try:
            if parent_span is not None:
                obj = parent_span.span(
                    name=name,
                    input=sanitize(input),
                    metadata=sanitize(metadata),
                    tags=list(tags or []),
                )
                token_span = _current_span.set(obj)
            elif parent_trace is not None:
                obj = parent_trace.span(
                    name=name,
                    input=sanitize(input),
                    metadata=sanitize(metadata),
                    tags=list(tags or []),
                )
                token_span = _current_span.set(obj)
            else:
                obj = self._client.trace(
                    name=name,
                    input=sanitize(input),
                    metadata=sanitize(metadata),
                    tags=list(tags or []),
                )
                token_trace = _current_trace.set(obj)
                token_span = _current_span.set(None)
        except Exception as exc:
            self._warn_once("Création d'un span Opik impossible", exc)
            yield _NoopHandle()
            return
        handle = TrackHandle(self, obj, start_time=datetime.now(UTC), metadata=metadata)
        try:
            yield handle
        except BaseException as exc:
            handle.set_error(exc)
            raise
        finally:
            handle.finish()
            if token_span is not None:
                _current_span.reset(token_span)
            if token_trace is not None:
                _current_trace.reset(token_trace)

    def record_async(
        self,
        metadata: Mapping[str, Any],
        spans: Sequence[Mapping[str, Any]],
        *,
        tags: Sequence[str] | None = None,
        error_info: Mapping[str, Any] | None = None,
    ) -> bool:

        if not self.configured:
            return False
        event: dict[str, Any] = {
            "metadata": sanitize(dict(metadata)) or {},
            "spans": [sanitize(dict(span)) or {} for span in spans],
            "tags": [str(tag) for tag in (tags or ["realtime"])],
        }
        if error_info is not None:
            event["error_info"] = sanitize(dict(error_info))
        queue_ref, _ = self._ensure_worker()
        assert queue_ref is not None
        try:
            queue_ref.put_nowait(event)
            return True
        except queue.Full:
            self._dropped_events += 1
            try:
                queue_ref.get_nowait()
                queue_ref.task_done()
            except queue.Empty:
                pass
            try:
                queue_ref.put_nowait(event)
                return True
            except queue.Full:
                return False

    def _ensure_worker(self) -> tuple[queue.Queue[dict[str, Any] | None] | None, threading.Thread | None]:
        with self._queue_lock:
            if self._queue is None:
                self._queue = queue.Queue(maxsize=ASYNC_QUEUE_SIZE)
            if self._worker is None or not self._worker.is_alive():
                self._stop_event.clear()
                self._worker = threading.Thread(
                    target=self._async_worker,
                    name="opik-realtime-tracer",
                    daemon=True,
                )
                self._worker.start()
            return self._queue, self._worker

    def _async_worker(self) -> None:
        queue_ref = self._queue
        if queue_ref is None:
            return
        while not self._stop_event.is_set():
            try:
                event = queue_ref.get(timeout=_ASYNC_GET_TIMEOUT_S)
            except queue.Empty:
                continue
            try:
                if event is not None:
                    self._process_async_event(event)
            except Exception as exc:
                self._warn_once("Traitement Opik temps réel impossible", exc)
            finally:
                queue_ref.task_done()

    def _process_async_event(self, event: Mapping[str, Any]) -> None:
        if not self.ensure_client():
            return
        metadata = dict(event.get("metadata") or {})
        spans_spec = list(event.get("spans") or [])
        now = datetime.now(UTC)
        total_ms = _coerce_duration_ms(metadata.get("duration_ms"), default=None)
        if total_ms is None:
            total_ms = sum(_coerce_duration_ms(span.get("duration_ms"), default=0.0) for span in spans_spec)
        total_ms = max(0.0, total_ms)
        trace_start = now - timedelta(milliseconds=total_ms)
        trace_input = {
            key: metadata[key]
            for key in ("hand_detected", "model_id", "feature_type", "classifier_type")
            if key in metadata
        }
        trace_output = {
            key: metadata[key]
            for key in ("hand_detected", "predicted_class", "confirmed_gesture", "command", "status")
            if key in metadata
        }
        try:
            trace = self._client.trace(
                name="complete_recognition",
                start_time=trace_start,
                input=sanitize(trace_input),
                metadata=sanitize(metadata),
                tags=list(event.get("tags") or ["realtime"]),
            )
        except Exception as exc:
            self._warn_once("Création du trace Opik temps réel impossible", exc)
            return

        cursor = trace_start
        for spec in spans_spec:
            duration_ms = max(0.0, _coerce_duration_ms(spec.get("duration_ms"), default=0.0))
            span_start = cursor
            span_end = cursor + timedelta(milliseconds=duration_ms)
            cursor = span_end
            span_metadata = dict(spec.get("metadata") or {})
            span_metadata["status"] = str(spec.get("status", "ok"))
            span_metadata["duration_ms"] = round(duration_ms, 3)
            try:
                span = trace.span(
                    name=str(spec.get("name", "operation")),
                    start_time=span_start,
                    input=sanitize(spec.get("input")),
                    metadata=sanitize(span_metadata),
                    tags=list(spec.get("tags") or []),
                )
                end_kwargs: dict[str, Any] = {
                    "end_time": span_end,
                    "metadata": sanitize(span_metadata),
                }
                if spec.get("output") is not None:
                    end_kwargs["output"] = sanitize(spec["output"])
                if spec.get("error_info") is not None:
                    end_kwargs["error_info"] = sanitize(spec["error_info"])
                span.end(**end_kwargs)
            except Exception as exc:
                self._warn_once("Journalisation d'un span Opik temps réel impossible", exc)

        end_kwargs = {
            "end_time": now,
            "output": sanitize(trace_output),
            "metadata": sanitize(metadata),
        }
        if event.get("error_info") is not None:
            end_kwargs["error_info"] = sanitize(event["error_info"])
        try:
            trace.end(**end_kwargs)
        except Exception as exc:
            self._warn_once("Clôture du trace Opik temps réel impossible", exc)

    def flush(self, timeout: int = 2) -> bool:

        client = self._client
        if client is None:
            return False
        try:
            if hasattr(client, "flush"):
                result = client.flush(timeout=timeout)
                return bool(result) if result is not None else True
        except Exception as exc:
            self._warn_once("Flush Opik impossible", exc)
        return False

    def shutdown(self) -> None:

        self._stop_event.set()
        queue_ref = self._queue
        worker = self._worker
        if queue_ref is not None:
            with suppress(queue.Full):
                queue_ref.put_nowait(None)
        if worker is not None and worker.is_alive():
            worker.join(timeout=1.0)
        self._worker = None
        client = self._client
        if client is not None:
            self.flush(timeout=1)
            try:
                if hasattr(client, "end"):
                    client.end(timeout=1, flush=False)
            except Exception as exc:
                self._warn_once("Clôture du client Opik impossible", exc)
        self._client = None


def _coerce_duration_ms(value: Any, *, default: float | None) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def get_tracker() -> OpikTracker:

    global _cached_tracker, _cached_key
    settings = get_opik_settings()
    key = (settings.api_key, settings.workspace, settings.project_name, settings.disabled)
    with _tracker_lock:
        if _cached_tracker is None or _cached_key != key:
            if _cached_tracker is not None:
                _cached_tracker.shutdown()
            _cached_tracker = OpikTracker(settings)
            _cached_key = key
        return _cached_tracker


def reset_tracker() -> None:

    global _cached_tracker, _cached_key
    with _tracker_lock:
        tracker = _cached_tracker
        _cached_tracker = None
        _cached_key = None
    if tracker is not None:
        tracker.shutdown()


def is_enabled() -> bool:

    return get_tracker().configured


@contextmanager
def suppress_sync() -> Iterator[None]:

    token = _sync_suppressed.set(True)
    try:
        yield
    finally:
        _sync_suppressed.reset(token)


@contextmanager
def track_trace(
    name: str,
    *,
    input: Any = None,
    metadata: Mapping[str, Any] | None = None,
    tags: Sequence[str] | None = None,
) -> Iterator[TrackHandle | _NoopHandle]:

    if _sync_suppressed.get():
        yield _NoopHandle()
        return
    tracker = get_tracker()
    if not tracker.configured or not tracker.ensure_client():
        yield _NoopHandle()
        return
    with tracker.trace_context(name, input=input, metadata=metadata, tags=tags) as handle:
        yield handle


@contextmanager
def track_span(
    name: str,
    *,
    input: Any = None,
    metadata: Mapping[str, Any] | None = None,
    tags: Sequence[str] | None = None,
) -> Iterator[TrackHandle | _NoopHandle]:

    if _sync_suppressed.get():
        yield _NoopHandle()
        return
    tracker = get_tracker()
    if not tracker.configured or not tracker.ensure_client():
        yield _NoopHandle()
        return
    with tracker.span_context(name, input=input, metadata=metadata, tags=tags) as handle:
        yield handle


def record_recognition_async(
    metadata: Mapping[str, Any],
    spans: Sequence[Mapping[str, Any]],
    *,
    tags: Sequence[str] | None = None,
    error_info: Mapping[str, Any] | None = None,
) -> bool:

    tracker = get_tracker()
    if not tracker.configured:
        return False
    return tracker.record_async(metadata, spans, tags=tags, error_info=error_info)


def flush(timeout: int = 2) -> bool:

    return get_tracker().flush(timeout=timeout)


def _safe_build(
    builder: Callable[..., Any] | None,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    if builder is None:
        return None
    try:
        return builder(*args, **kwargs)
    except Exception:
        return None


def traced(
    name: str,
    *,
    metadata_fn: Callable[..., Mapping[str, Any] | None] | None = None,
    input_fn: Callable[..., Any] | None = None,
    output_fn: Callable[..., Any] | None = None,
    tags: Sequence[str] | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            metadata = _safe_build(metadata_fn, args, kwargs)
            input_data = _safe_build(input_fn, args, kwargs)
            with track_span(name, input=input_data, metadata=metadata, tags=tags) as handle:
                result = func(*args, **kwargs)
                output = _safe_build(output_fn, (result, *args), kwargs)
                if output is not None:
                    handle.set_output(output)
                return result

        return wrapper

    return decorator


def _shutdown_at_exit() -> None:
    try:
        reset_tracker()
    except Exception:
        return


atexit.register(_shutdown_at_exit)
