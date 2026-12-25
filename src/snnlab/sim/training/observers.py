"""User reducers over isolated evaluation snapshots, never model state."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch

from snnlab.sim.graph.plan import _signal_axes
from snnlab.sim.training.policies import FrozenValues


@dataclass(frozen=True)
class ObservationBatch:
    """Callback-scoped detached snapshots; tensor contents must not be mutated."""

    signals: Mapping[str, torch.Tensor]
    predictions: Mapping[str, torch.Tensor]
    targets: Mapping[str, torch.Tensor]
    signal_axes: Mapping[str, tuple]
    metadata: FrozenValues
    sample_indices: tuple[int, ...]
    sample_ids: tuple | None
    sample_count: int
    dt_ms: float
    duration_ms: float
    epoch: int
    updates: int
    split: str
    probe_name: str | None
    draw_index: int
    draw_seed: int | None


class ObservationAccumulator(Protocol):
    """One accumulator per evaluation probe/draw; factories receive config."""

    def add(self, batch: ObservationBatch) -> None:
        """Reduce a snapshot batch, weighting sums using its actual sample count."""
        ...

    def finish(self) -> Mapping[str, Any]:
        """Return compact named JSON values, using None/status for undefined values."""
        ...


def _json_values(value):
    """Reject tensors, NaNs and non-string keys rather than silently coercing them."""
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("observation mappings require string keys")
        return {key: _json_values(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_values(item) for item in value]
    if value is None or type(value) in (str, bool, int, float):
        return value
    raise TypeError("observation values must be JSON values; reduce tensors to scalars")


@dataclass(frozen=True)
class ObservationReducer:
    """A factory(config) creating one add/finish accumulator per probe or draw.

    Identity/version/configuration are the resume contract. Callers must bump the
    version when changing callback semantics; callback code is never pickled.
    Predictions use graph output IDs; signals use graph signal IDs.
    """

    factory: Callable[[Mapping], ObservationAccumulator]
    identity: str
    version: str = "1"
    config: Mapping = field(default_factory=dict)
    signals: Sequence[str] = field(default_factory=tuple)
    predictions: Sequence[str] = field(default_factory=tuple)
    targets: Sequence[str] = field(default_factory=tuple)

    def contract(self):
        if not callable(self.factory):
            raise TypeError("observer factory must be callable")
        if any(
            not isinstance(v, str) or not v.strip()
            for v in (self.identity, self.version)
        ):
            raise ValueError("observer identity and version require nonempty strings")
        if not isinstance(self.config, Mapping):
            raise TypeError("observer config must be a mapping")
        config = _json_values(self.config)
        json.dumps(config, allow_nan=False)
        result = dict(identity=self.identity, version=self.version, config=config)
        for field_name in ("signals", "predictions", "targets"):
            names = getattr(self, field_name)
            if (
                isinstance(names, str)
                or any(not isinstance(v, str) for v in names)
                or len(names) != len(set(names))
            ):
                raise ValueError(f"observer {field_name} requires unique names")
            result[field_name] = list(names)
        return result


def validate_reducers(reducers, graph, *, probe=False):
    if not isinstance(reducers, Mapping):
        raise TypeError("observers must be a mapping")
    axes = _signal_axes(graph)
    outputs = {row["id"] for row in graph.get("outputs", [])}
    for name, spec in reducers.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(spec, ObservationReducer)
        ):
            raise ValueError(
                "observers require nonempty names and ObservationReducer values"
            )
        spec.contract()
        if missing := set(spec.signals) - axes.keys():
            raise ValueError(f"observer {name}: unknown signals {sorted(missing)}")
        if missing := set(spec.predictions) - outputs:
            raise ValueError(f"observer {name}: unknown predictions {sorted(missing)}")
        if probe and spec.targets:
            raise ValueError(
                f"observer {name}: unlabelled probes cannot request targets"
            )


def _snapshot(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, Mapping):
        return FrozenValues({key: _snapshot(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_snapshot(item) for item in value)
    return value


class ObserverDraw:
    """Private reducer lifecycle for a single evaluation draw."""

    def __init__(
        self,
        specs,
        *,
        graph,
        epoch,
        updates,
        split,
        probe_name,
        draw_index,
        draw_seed,
        dt_ms,
        duration_ms,
    ):
        self.specs = specs
        self.context = dict(
            epoch=epoch,
            updates=updates,
            split=split,
            probe_name=probe_name,
            draw_index=draw_index,
            draw_seed=draw_seed,
            dt_ms=dt_ms,
            duration_ms=duration_ms,
        )
        self.axes = _signal_axes(graph)
        self.sample_count = self.batch_count = 0
        self.reducers = {}
        for name, spec in specs.items():
            reducer = self._call(
                name, spec.factory, FrozenValues(spec.contract()["config"])
            )
            if not callable(getattr(reducer, "add", None)) or not callable(
                getattr(reducer, "finish", None)
            ):
                raise TypeError(
                    f"{self._label(name)}: factory must return an add/finish reducer"
                )
            self.reducers[name] = reducer

    def _label(self, name):
        return f"observer {name!r}, epoch {self.context['epoch']}, probe {self.context['probe_name']!r}, draw {self.context['draw_index']}"

    def _call(self, name, function, *args):
        # Local import keeps specifications independent of observation state.
        from snnlab.sim.training.observations import evaluation_rng

        try:
            with evaluation_rng(), torch.no_grad():
                return function(*args)
        except Exception as error:
            raise RuntimeError(f"{self._label(name)}: {error}") from error

    def add(self, signals, predictions, targets, indices, metadata):
        metadata = metadata or {}
        count = len(indices)
        for name, spec in self.specs.items():
            batch = ObservationBatch(
                signals=_snapshot({key: signals[key] for key in spec.signals}),
                predictions=_snapshot(
                    {key: predictions[key] for key in spec.predictions}
                ),
                targets=_snapshot({key: targets[key] for key in spec.targets}),
                signal_axes=FrozenValues(
                    {
                        key: ("time", "batch", "neuron")
                        if key.endswith(".spikes")
                        else self.axes[key]
                        for key in spec.signals
                    }
                ),
                metadata=_snapshot(metadata),
                sample_indices=tuple(metadata.get("sample_indices", indices.tolist())),
                sample_ids=tuple(metadata["sample_ids"])
                if "sample_ids" in metadata
                else None,
                sample_count=count,
                **self.context,
            )
            self._call(name, self.reducers[name].add, batch)
        self.sample_count += count
        self.batch_count += 1

    def finish(self):
        result = {}
        for name, reducer in self.reducers.items():

            def finalise(reducer=reducer):
                values = reducer.finish()
                if not isinstance(values, Mapping):
                    raise TypeError(
                        "finish() must return a mapping of compact named summaries"
                    )
                values = _json_values(values)
                json.dumps(values, allow_nan=False)
                return values

            result[name] = dict(
                sample_count=self.sample_count,
                batch_count=self.batch_count,
                values=self._call(name, finalise),
            )
        return dict(
            draw_index=self.context["draw_index"],
            seed=self.context["draw_seed"],
            sample_count=self.sample_count,
            observers=result,
        )


class EvaluationMeasurements:
    """Opt-in draw bookkeeping alongside the unchanged pooled evaluation."""

    def __init__(self, reducers, *, keep_metrics, **context):
        self.reducers, self.keep_metrics, self.context = reducers, keep_metrics, context
        self.draws, self.observer_draws = [], []

    def begin_draw(self, index, seed, loss_template):
        self.index, self.seed = index, seed
        self.observer = (
            ObserverDraw(
                self.reducers, draw_index=index, draw_seed=seed, **self.context
            )
            if self.reducers
            else None
        )
        self.cross_entropies, self.correct = {}, {}
        self.loss = torch.zeros_like(loss_template) if self.keep_metrics else None

    def observe(self, signals, predictions, targets, indices, metadata):
        if self.observer is not None:
            self.observer.add(signals, predictions, targets, indices, metadata)

    @staticmethod
    def _scalar(value):
        value = value.detach()
        return (value.cpu() if value.device.type == "mps" else value).double()

    def add_cross_entropy(self, name, value, count):
        if self.keep_metrics:
            self.cross_entropies[name] = (
                self.cross_entropies.get(name, 0.0) + self._scalar(value) * count
            )

    def add_loss(self, value, count):
        if self.keep_metrics:
            self.loss += self._scalar(value) * count

    def add_correct(self, name, hits):
        if self.keep_metrics:
            self.correct[name] = self.correct.get(name, 0) + hits

    def finish_draw(self, sample_count, host_metrics):
        if self.observer is not None:
            self.observer_draws.append(self.observer.finish())
        if self.keep_metrics:
            values = host_metrics(
                {
                    "loss": self.loss,
                    **{f"ce/{k}": v for k, v in self.cross_entropies.items()},
                    **{f"correct/{k}": v for k, v in self.correct.items()},
                }
            )
            self.draws.append(
                {
                    "draw_index": self.index,
                    "seed": self.seed,
                    "sample_count": sample_count,
                    "loss": values["loss"] / sample_count,
                    "correct": {k: int(values[f"correct/{k}"]) for k in self.correct},
                    "accuracies": {
                        k: values[f"correct/{k}"] / sample_count for k in self.correct
                    },
                    "cross_entropies": {
                        k: values[f"ce/{k}"] / sample_count
                        for k in self.cross_entropies
                    },
                }
            )

    def attach(self, metrics):
        if self.observer_draws:
            metrics["observation"]["observer_draws"] = self.observer_draws
        if self.keep_metrics:
            metrics["draws"] = self.draws
