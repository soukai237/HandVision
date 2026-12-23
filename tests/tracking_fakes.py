"""Doubles de test partagés pour vérifier le suivi Comet/Opik sans réseau."""

from __future__ import annotations

import threading
import time
import types
from typing import Any


def build_fake_opik_module() -> types.ModuleType:
    """Construit un faux module ``opik`` enregistrant traces, spans et appels.

    Le module exposé contient ``clients`` (instances créées) et ``state``
    (drapeaux de panne et événements de synchronisation pour tester le
    comportement non bloquant).
    """
    clients: list[Any] = []
    state: dict[str, Any] = {
        "fail_client_init": False,
        "fail_trace": False,
        "fail_span": False,
        "fail_flush": False,
        "trace_delay": 0.0,
        "end_delay": 0.0,
        "block_trace": None,  # threading.Event ou None
        "release_trace": None,  # threading.Event ou None
        "trace_entered": None,  # threading.Event ou None
    }

    class FakeSpan:
        def __init__(self, name: str, **kwargs: Any) -> None:
            self.name = name
            self.create_kwargs = kwargs
            self.children: list[FakeSpan] = []
            self.ended = False
            self.end_kwargs: dict[str, Any] | None = None

        def span(self, **kwargs: Any) -> FakeSpan:
            if state["fail_span"]:
                raise RuntimeError("création de span impossible")
            child = FakeSpan(str(kwargs.pop("name", "span")), **kwargs)
            self.children.append(child)
            return child

        def end(self, **kwargs: Any) -> None:
            if state["end_delay"]:
                time.sleep(float(state["end_delay"]))
            self.ended = True
            self.end_kwargs = kwargs

    class FakeTrace(FakeSpan):
        pass

    class FakeOpikClient:
        def __init__(self, **kwargs: Any) -> None:
            if state["fail_client_init"]:
                raise ConnectionError("initialisation Opik impossible (panne réseau simulée)")
            self.init_kwargs = kwargs
            self.traces: list[FakeTrace] = []
            self.flushed = 0
            self.ended = False
            self.end_kwargs: dict[str, Any] | None = None
            clients.append(self)

        def trace(self, **kwargs: Any) -> FakeTrace:
            entered = state["trace_entered"]
            if entered is not None:
                entered.set()
            block = state["block_trace"]
            if block is not None:
                release = state["release_trace"]
                if not block.wait(timeout=3.0):
                    raise TimeoutError("attente de libération du faux client expirée")
                if release is not None:
                    release.set()
            if state["trace_delay"]:
                time.sleep(float(state["trace_delay"]))
            if state["fail_trace"]:
                raise RuntimeError("panne réseau simulée")
            trace = FakeTrace(str(kwargs.pop("name", "trace")), **kwargs)
            self.traces.append(trace)
            return trace

        def flush(self, timeout: int | None = None) -> bool:
            if state["fail_flush"]:
                raise RuntimeError("flush Opik impossible")
            self.flushed += 1
            return True

        def end(self, timeout: int | None = None, flush: bool = True) -> None:
            self.ended = True
            self.end_kwargs = {"timeout": timeout, "flush": flush}

    module = types.ModuleType("opik")
    module.Opik = FakeOpikClient
    module.clients = clients
    module.state = state
    module.__version__ = "fake"
    return module


def build_fake_comet_module() -> types.ModuleType:
    """Construit un faux module ``comet_ml`` respectant l'API utilisée.

    Le module exposé contient ``experiments``, ``start_calls``, ``configs`` et
    ``state`` (drapeaux de panne).
    """
    experiments: list[Any] = []
    start_calls: list[dict[str, Any]] = []
    configs: list[dict[str, Any]] = []
    state: dict[str, Any] = {
        "fail_start": False,
        "fail_log_parameters": False,
        "fail_log_metrics": False,
        "fail_log_asset": False,
        "fail_add_tag": False,
        "fail_end": False,
    }

    class FakeExperimentConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            configs.append(kwargs)

    class FakeExperiment:
        def __init__(self, start_kwargs: dict[str, Any], config_kwargs: dict[str, Any]) -> None:
            self.start_kwargs = start_kwargs
            self.config_kwargs = config_kwargs
            self.parameters: list[tuple[dict[str, Any], dict[str, Any]]] = []
            self.metrics: list[tuple[dict[str, Any], dict[str, Any]]] = []
            self.assets: list[tuple[str, dict[str, Any]]] = []
            self.tags: list[str] = []
            self.ended = False

        def _check(self, flag: str, message: str) -> None:
            if state[flag]:
                raise RuntimeError(message)

        def log_parameters(self, parameters: dict[str, Any], **kwargs: Any) -> None:
            self._check("fail_log_parameters", "log_parameters indisponible")
            self.parameters.append((parameters, kwargs))

        def log_metrics(self, metrics: dict[str, Any], **kwargs: Any) -> None:
            self._check("fail_log_metrics", "log_metrics indisponible")
            self.metrics.append((metrics, kwargs))

        def log_asset(self, path: str, **kwargs: Any) -> None:
            self._check("fail_log_asset", "log_asset indisponible")
            self.assets.append((path, kwargs))

        def add_tag(self, tag: str) -> None:
            self._check("fail_add_tag", "add_tag indisponible")
            self.tags.append(tag)

        def end(self) -> None:
            self._check("fail_end", "end indisponible")
            self.ended = True

    def start(**kwargs: Any) -> FakeExperiment:
        start_calls.append(kwargs)
        if state["fail_start"]:
            raise ConnectionError("connexion Comet impossible (panne réseau simulée)")
        experiment_config = kwargs.get("experiment_config")
        config_kwargs = dict(experiment_config.kwargs) if experiment_config is not None else {}
        experiment = FakeExperiment(kwargs, config_kwargs)
        experiments.append(experiment)
        return experiment

    module = types.ModuleType("comet_ml")
    module.start = start
    module.ExperimentConfig = FakeExperimentConfig
    module.experiments = experiments
    module.start_calls = start_calls
    module.configs = configs
    module.state = state
    module.__version__ = "fake"
    return module


def make_blocking_trace_events() -> tuple[threading.Event, threading.Event, threading.Event]:
    """Retourne (block, release, entered) pour contrôler un faux appel réseau."""
    return threading.Event(), threading.Event(), threading.Event()
