"""Scientific summaries use existing forwards without changing training."""

import copy
import json
import random
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from snnlab import sim
from snnlab.sim.training.observations import GradientMeasurements
from snnlab.sim.training.observers import ObserverDraw
from snnlab.sim.training.trainer import train
from snnlab.sim.training.training_loop import _capture_and_clip_gradients
from tests.sim.test_epoch_observations import request


class Timing:
    def __init__(self, config):
        self.power = self.spikes = self.samples = 0

    def add(self, batch):
        spikes = batch.signals["out.spikes"]
        assert not spikes.requires_grad
        assert batch.signal_axes["out.spikes"] == ("time", "batch", "neuron")
        assert batch.duration_ms == spikes.shape[0] * batch.dt_ms
        self.power += float(spikes.sum(-1).square().sum())
        self.spikes += int(spikes.sum())
        self.samples += batch.sample_count

    def finish(self):
        return {
            "power": self.power / self.samples,
            "contrast": self.power / self.spikes if self.spikes else None,
            "status": "ok" if self.spikes else "no_spikes",
        }


def timing_observer():
    return sim.ObservationReducer(Timing, "timing", signals=("out.spikes",))


def test_equal_count_rasters_distinguish_timing_and_silence():
    spec = request()
    volley = torch.zeros(4, 1, 2)
    volley[0, 0, :] = 1
    asynchronous = torch.zeros_like(volley)
    asynchronous[0, 0, 0] = asynchronous[2, 0, 1] = 1
    records = []
    for raster in (volley, asynchronous, torch.zeros_like(volley)):
        draw = ObserverDraw(
            {"timing": timing_observer()},
            graph=spec.graph,
            epoch=1,
            updates=3,
            split="reference",
            probe_name="reference",
            draw_index=0,
            draw_seed=31,
            dt_ms=1,
            duration_ms=4,
        )
        draw.add({"out.spikes": raster}, {}, {}, torch.tensor([0]), None)
        records.append(draw.finish()["observers"]["timing"]["values"])
    assert volley.sum() == asynchronous.sum()
    assert (
        records[0]["contrast"]
        == float(volley.sum(-1).square().sum() / volley.sum())
        == 2
    )
    assert (
        records[1]["contrast"]
        == float(asynchronous.sum(-1).square().sum() / asynchronous.sum())
        == 1
    )
    assert records[2] == {"power": 0, "contrast": None, "status": "no_spikes"}


def test_probe_snapshots_match_independent_forward_and_are_not_retained():
    spec = request()
    obs = sim.EpochObservations(
        probes={
            "reference": sim.ObservationProbe(
                input_bindings=spec.input_bindings,
                observers={"timing": timing_observer()},
            )
        }
    )
    result = train(replace(spec, observations=obs))
    with torch.no_grad():
        _, signals = result.model._forward(
            {"events": spec.input_bindings[0].value},
            diagnostics=False,
            required_signals=("out.spikes",),
        )
    spikes = signals["out.spikes"]
    record = result.metrics["epochs"][-1]["observations"]["probes"]["reference"][
        "observer_draws"
    ][0]
    assert record["sample_count"] == 5
    timing = record["observers"]["timing"]
    assert timing["batch_count"] == 3
    assert timing["values"]["power"] == pytest.approx(
        float(spikes.sum(-1).square().sum()) / 5
    )
    # History/checkpoints contain only JSON summaries, never callback tensors.
    json.dumps(result.training_checkpoint.observation_state, allow_nan=False)


class Validate:
    batches = []

    def __init__(self, config):
        self.scores, self.targets, self.rates = [], [], []

    def add(self, batch):
        random.random()
        np.random.random(3)
        torch.rand(3)
        self.scores.append(batch.predictions["scores"])
        self.targets.append(batch.targets["label"])
        rates = batch.metadata.encoder.selected_rates_hz
        self.rates.extend(rates)
        self.batches.append(batch)

    def finish(self):
        scores, targets = torch.cat(self.scores), torch.cat(self.targets).long()
        return {
            "ce": float(torch.nn.functional.cross_entropy(scores, targets)),
            "correct": int((scores.argmax(-1) == targets).sum()),
            "rates": self.rates,
        }


def dataset_request(tmp_path, *, initial=True):
    spec = request()
    snapshot = tmp_path / "validation.npz"
    np.savez(
        snapshot,
        features=np.array(
            [[1, 0], [0, 1], [1, 1], [0, 0], [0.2, 0.9]], dtype=np.float32
        ),
        labels=np.array([0, 1, 0, 1, 0]),
        ids=np.array(["a", "b", "c", "d", "e"]),
    )
    binding = sim.DatasetSnapshotBinding(
        snapshot,
        "events",
        "validation-fixture",
        "validation",
        sim.DatasetEncoder(
            "rate_poisson",
            duration_ms=4,
            rates_hz=(200, 500, 900),
            seed=11,
            rng_policy="sample_v1",
        ),
        target_id="label",
        sample_ids_key="ids",
        sample_indices=(4, 2, 0, 3, 1),
    )
    recipe = copy.deepcopy(spec.training)
    recipe["regularizers"] = [
        {
            "kind": "spike_budget",
            "signals": ["out.spikes"],
            "strength": 0.001,
            "config": {"ceiling": {"value": 0.0, "unit": "Hz"}},
        }
    ]
    return replace(
        spec,
        training=recipe,
        validation=sim.ValidationSpec(
            input_bindings=(binding,), encoding_seeds=(7, 11, 19)
        ),
        metrics=sim.TrainingMetrics(
            train="none", validation="epoch", initial=("validation",) if initial else ()
        ),
        dataset_prefetch=2,
        observations=sim.EpochObservations(
            per_draw_validation=True,
            validation_observers={
                "validate": sim.ObservationReducer(
                    Validate, "validate", predictions=("scores",), targets=("label",)
                )
            },
        ),
    )


@pytest.mark.parametrize("initial", [False, True])
def test_three_draw_statistics_alignment_regularisation_and_epoch_reports(
    tmp_path, initial
):
    spec = dataset_request(tmp_path, initial=initial)
    Validate.batches = []
    reports = []
    measured = train(replace(spec, on_epoch_end=reports.append))
    plain = train(replace(spec, observations=None))
    for row in measured.metrics["epochs"]:
        if row["epoch"] == 0 and not initial:
            assert "validation_draws" not in row
            continue
        draws = row["validation_draws"]
        custom = row["observations"]["validation"]["observer_draws"]
        assert [d["seed"] for d in draws] == [7, 11, 19]
        assert [d["draw_index"] for d in draws] == [0, 1, 2]
        assert [d["sample_count"] for d in draws] == [5, 5, 5]
        for direct, retained in zip(custom, draws, strict=True):
            result = direct["observers"]["validate"]
            assert result["sample_count"] == 5
            assert result["batch_count"] == 3
            assert result["values"]["ce"] == pytest.approx(
                retained["cross_entropies"]["objective[0]"]
            )
            assert result["values"]["correct"] == retained["correct"]["objective[0]"]
            assert (
                retained["accuracies"]["objective[0]"]
                == result["values"]["correct"] / 5
            )
        assert (
            sum(d["correct"]["objective[0]"] for d in draws) / 15
            == row["validation_accuracy"]
        )
        assert sum(
            d["cross_entropies"]["objective[0]"] * d["sample_count"] for d in draws
        ) / 15 == pytest.approx(row["validation_cross_entropies"]["objective[0]"])
        assert sum(d["loss"] * d["sample_count"] for d in draws) / 15 == pytest.approx(
            row["validation_loss"]
        )
        assert any(d["loss"] > d["cross_entropies"]["objective[0]"] for d in draws)
        if row["epoch"] > 0:
            assert reports[row["epoch"] - 1].validation.draws[0].seed == 7
    from snnlab.sim.inputs.provider import DatasetProvider

    provider = DatasetProvider(
        spec.graph,
        spec.validation.input_bindings[0],
        device="cpu",
        execution_seed=spec.seed,
        encoding_seeds=(7, 11, 19),
    )
    for batch in Validate.batches:
        assert batch.sample_indices == tuple(batch.metadata.sample_indices)
        assert batch.sample_ids == tuple("abcde"[i] for i in batch.sample_indices)
        assert batch.targets["label"].tolist() == [
            0 if i in (0, 2, 4) else 1 for i in batch.sample_indices
        ]
        assert len(batch.metadata.encoder.selected_rates_hz) == batch.sample_count
        assert batch.draw_seed in (7, 11, 19)
        local = [
            spec.validation.input_bindings[0].sample_indices.index(i)
            for i in batch.sample_indices
        ]
        _, direct_metadata = provider._batch(
            local, phase="validation", draw_seed=batch.draw_seed
        )
        assert batch.metadata.encoder.selected_rates_hz == tuple(
            direct_metadata["encoder"]["selected_rates_hz"]
        )
        with pytest.raises(TypeError):
            batch.predictions["scores"] = torch.zeros(1)
    assert measured.metrics["selection_record"] == plain.metrics["selection_record"]
    assert [
        {
            k: v
            for k, v in row.items()
            if not k.startswith("observations") and k not in ("validation_draws",)
        }
        for row in measured.metrics["epochs"]
    ] == plain.metrics["epochs"]


@pytest.mark.parametrize("clip", [None, 2.0])
def test_global_norm_multiple_groups_frozen_missing_and_no_gradient_copies(clip):
    p = torch.nn.Parameter(torch.zeros(2))
    q = torch.nn.Parameter(torch.zeros(1))
    frozen = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
    unused = torch.nn.Parameter(torch.zeros(1))
    measurements = GradientMeasurements((), global_norm=True)
    context = SimpleNamespace(
        parameter_map={"p": p, "q": q, "frozen": frozen, "unused": unused},
        observation_spec=sim.EpochObservations(global_gradient_norm=True),
        training_recipe={"gradient_clip": clip},
        optimizer_groups=({"params": [p, unused]}, {"params": [q, frozen]}),
        gradient_measurements=lambda: measurements,
        device="cpu",
    )
    for a, b in ((3.0, 4.0), (0.0, 2.0)):
        p.grad = torch.tensor([a, 0.0])
        q.grad = torch.tensor([b])
        before = [p.grad.clone(), q.grad.clone()]
        assert _capture_and_clip_gradients(context, 0, 2) == {}
        if clip is None:
            torch.testing.assert_close(p.grad, before[0], rtol=0, atol=0)
            torch.testing.assert_close(q.grad, before[1], rtol=0, atol=0)
        else:
            assert torch.linalg.vector_norm(torch.cat([p.grad, q.grad])) <= clip
    assert measurements.finish()["global_pre_clip_l2_norm"] == {
        "mean": 3.5,
        "max": 5.0,
        "updates": 2,
        "status": "ok",
    }
    assert isinstance(measurements.global_state["sum"], torch.Tensor)
    assert measurements.global_state["sum"].device == p.device


@pytest.mark.parametrize("microbatch", [None, 1])
@pytest.mark.parametrize("clip", [None, 0.001])
def test_global_norm_at_effective_update_boundary(monkeypatch, microbatch, clip):
    import snnlab.sim.training.training_loop as loop

    spec = request()
    recipe = {**spec.training, "gradient_clip": clip}
    norms = []
    original = loop._capture_and_clip_gradients

    def inspect(context, update, update_count):
        norms.append(
            float(
                torch.linalg.vector_norm(
                    torch.cat(
                        [
                            p.grad.detach().flatten()
                            for group in context.optimizer_groups
                            for p in group["params"]
                            if p.grad is not None
                        ]
                    )
                )
            )
        )
        return original(context, update, update_count)

    monkeypatch.setattr(loop, "_capture_and_clip_gradients", inspect)
    spec = replace(
        spec,
        training=recipe,
        observations=sim.EpochObservations(global_gradient_norm=True),
        batching=sim.Batching(microbatch_size=microbatch),
    )
    measured = train(spec)
    assert len(norms) == 6
    assert max(norms) > 0.001
    for row, expected in zip(
        measured.metrics["epochs"][1:], (norms[:3], norms[3:]), strict=True
    ):
        stats = row["observations"]["gradients"]["global_pre_clip_l2_norm"]
        assert stats["mean"] == pytest.approx(sum(expected) / 3)
        assert stats["max"] == pytest.approx(max(expected))
        assert stats["updates"] == 3


@pytest.mark.parametrize("updates", [1, 3, 4])
def test_mid_epoch_resume_of_all_summaries_and_config_rejection(tmp_path, updates):
    spec = dataset_request(tmp_path)
    spec = replace(
        spec,
        observations=replace(spec.observations, global_gradient_norm=True),
        batching=sim.Batching(microbatch_size=1),
    )
    full = train(spec)
    partial = train(
        replace(spec, updates=updates, save_final_checkpoint=tmp_path / "checkpoint")
    )
    resumed = train(replace(spec, checkpoint=tmp_path / "checkpoint"))
    assert resumed.metrics["epochs"] == full.metrics["epochs"]
    json.dumps(partial.training_checkpoint.observation_state, allow_nan=False)
    for name in full.parameters:
        torch.testing.assert_close(
            resumed.parameters[name], full.parameters[name], rtol=0, atol=0
        )
    changed = replace(
        spec.observations,
        validation_observers={
            "validate": replace(
                spec.observations.validation_observers["validate"], version="2"
            )
        },
    )
    with pytest.raises(ValueError, match="observation configuration"):
        train(replace(spec, observations=changed, checkpoint=tmp_path / "checkpoint"))


def test_observers_isolate_rng_mutations_and_preserve_forward_counts(monkeypatch):
    spec = request()
    forwards = []
    original = sim.GraphExecutor._forward

    def stochastic(model, *args, **kwargs):
        # Every forward consumes global RNG, detecting interference with later
        # evaluation batches as well as with training.
        torch.rand(2)
        forwards.append(1)
        return original(model, *args, **kwargs)

    monkeypatch.setattr(sim.GraphExecutor, "_forward", stochastic)

    class Mutate:
        def __init__(self, config):
            torch.rand(10)

        def add(self, batch):
            batch.signals["out.spikes"].zero_()
            torch.rand(10)
            np.random.random(3)
            random.random()

        def finish(self):
            torch.rand(10)
            return {"ok": True}

    probe = sim.ObservationProbe(input_bindings=spec.input_bindings)
    plain = train(
        replace(spec, observations=sim.EpochObservations(probes={"reference": probe}))
    )
    count = len(forwards)
    forwards.clear()
    observer = sim.ObservationReducer(Mutate, "mutate", signals=("out.spikes",))
    measured = train(
        replace(
            spec,
            observations=sim.EpochObservations(
                probes={
                    "reference": replace(
                        probe,
                        observers={"mutate": observer, "timing": timing_observer()},
                    )
                }
            ),
        )
    )
    assert len(forwards) == count
    assert measured.metrics["selection_record"] == plain.metrics["selection_record"]
    for name in plain.parameters:
        torch.testing.assert_close(
            measured.parameters[name], plain.parameters[name], rtol=0, atol=0
        )
        for key in plain.optimizer_state[name]:
            torch.testing.assert_close(
                measured.optimizer_state[name][key],
                plain.optimizer_state[name][key],
                rtol=0,
                atol=0,
            )
    torch.testing.assert_close(
        measured.training_checkpoint.rng_state,
        plain.training_checkpoint.rng_state,
        rtol=0,
        atol=0,
    )
    assert (
        measured.metrics["epochs"][-1]["observations"]["probes"]["reference"][
            "observer_draws"
        ][0]["observers"]["timing"]["values"]["power"]
        > 0
    )


@pytest.mark.parametrize("phase", ["factory", "add", "finish"])
def test_callback_failures_are_contextual_and_restore_rng(phase):
    class Fail:
        def __init__(self, config):
            if phase == "factory":
                self.fail()

        def fail(self):
            torch.rand(3)
            raise ValueError("bad measurement")

        def add(self, batch):
            if phase == "add":
                self.fail()

        def finish(self):
            self.fail()

    spec = request()
    state = torch.get_rng_state().clone()
    with pytest.raises(
        RuntimeError, match="observer 'broken', epoch 2, probe 'reference', draw 0"
    ) as error:
        draw = ObserverDraw(
            {"broken": sim.ObservationReducer(Fail, "broken")},
            graph=spec.graph,
            epoch=2,
            updates=3,
            split="reference",
            probe_name="reference",
            draw_index=0,
            draw_seed=None,
            dt_ms=1,
            duration_ms=4,
        )
        draw.add({}, {}, {}, torch.tensor([0]), None)
        draw.finish()
    assert isinstance(error.value.__cause__, ValueError)
    torch.testing.assert_close(state, torch.get_rng_state(), rtol=0, atol=0)


@pytest.mark.parametrize(
    "option",
    [
        "unknown_signal",
        "unknown_prediction",
        "unknown_target",
        "probe_target",
        "nan_config",
        "non_json_result",
    ],
)
def test_invalid_observer_contracts_fail_clearly(option):
    spec = request()
    observer = sim.ObservationReducer(Timing, "timing")
    if option == "unknown_signal":
        observer = replace(observer, signals=("missing.spikes",))
    elif option == "unknown_prediction":
        observer = replace(observer, predictions=("missing",))
    elif option in ("unknown_target", "probe_target"):
        observer = replace(observer, targets=("missing",))
    elif option == "nan_config":
        observer = replace(observer, config={"bad": float("nan")})
    else:

        class Bad:
            def __init__(self, config):
                pass

            def add(self, batch):
                pass

            def finish(self):
                return {"raster": torch.ones(3)}

        observer = replace(observer, factory=Bad)
    obs = sim.EpochObservations(validation_observers={"bad": observer})
    if option == "probe_target":
        obs = sim.EpochObservations(
            probes={
                "reference": sim.ObservationProbe(
                    input_bindings=spec.input_bindings, observers={"bad": observer}
                )
            }
        )
    with pytest.raises((ValueError, RuntimeError), match="observer|JSON"):
        train(replace(spec, observations=obs))


def test_history_export_preserves_draws_and_rejects_inconsistent_counts(tmp_path):
    result = train(dataset_request(tmp_path))
    path = result.write_metrics(tmp_path / "metrics.json")
    history = sim.TrainingHistory.read(path)
    assert history.epochs[-1].splits["validation"].draws[0].sample_count == 5
    assert sim.read_metrics(path) == result.metrics
    invalid = copy.deepcopy(result.metrics)
    invalid["epochs"][-1]["validation_draws"][0]["correct"]["objective[0]"] = 6
    with pytest.raises(ValueError, match="draw accuracy"):
        sim.TrainingHistory.from_metrics(invalid)
    invalid = copy.deepcopy(result.metrics)
    invalid["epochs"][-1]["validation_cross_entropies"]["objective[0]"] += 1
    with pytest.raises(ValueError, match="disagree with aggregate"):
        sim.TrainingHistory.from_metrics(invalid)


def test_resume_rejects_invalid_partial_global_count(tmp_path):
    spec = replace(
        request(), observations=sim.EpochObservations(global_gradient_norm=True)
    )
    first = train(replace(spec, updates=1))
    first.training_checkpoint.observation_state["gradients"]["global"]["count"] = 0
    sim.save_training_checkpoint(tmp_path / "checkpoint", first.training_checkpoint)
    with pytest.raises(ValueError, match="global gradient observation"):
        train(replace(spec, checkpoint=tmp_path / "checkpoint"))


def test_zero_global_norm_is_measured_and_nonfinite_gradients_still_fail():
    parameter = torch.nn.Parameter(torch.zeros(1))
    measurements = GradientMeasurements((), global_norm=True)
    context = SimpleNamespace(
        parameter_map={"weight": parameter},
        observation_spec=sim.EpochObservations(global_gradient_norm=True),
        training_recipe={},
        optimizer_groups=({"params": [parameter]},),
        gradient_measurements=lambda: measurements,
        device="cpu",
    )
    _capture_and_clip_gradients(context, 0, 2)
    assert measurements.finish()["global_pre_clip_l2_norm"] == {
        "mean": 0.0,
        "max": 0.0,
        "updates": 1,
        "status": "ok",
    }
    parameter.grad = torch.full((1,), float("nan"))
    with pytest.raises(RuntimeError, match="nonfinite combined gradient"):
        _capture_and_clip_gradients(context, 0, 2)
    assert measurements.global_state["count"] == 1


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_capture_keeps_observers_outside_replay():
    from tests.sim.test_training_replay import compare
    from tests.sim.test_training_replay import request as replay_request

    class Count:
        def __init__(self, config):
            self.spikes = 0

        def add(self, batch):
            assert batch.signals["cells.spikes"].device.type == "cuda"
            self.spikes += int(batch.signals["cells.spikes"].sum())

        def finish(self):
            return {"spikes": self.spikes}

    kwargs = replay_request(device="cuda", recurrent=True)
    kwargs["validation"] = sim.ValidationSpec(
        input_bindings=kwargs["input_bindings"], targets=kwargs["targets"]
    )
    kwargs["observations"] = sim.EpochObservations(
        global_gradient_norm=True,
        per_draw_validation=True,
        probes={
            "reference": sim.ObservationProbe(
                input_bindings=kwargs["input_bindings"],
                observers={
                    "count": sim.ObservationReducer(
                        Count, "count", signals=("cells.spikes",)
                    )
                },
            )
        },
    )
    captured = sim.train(**kwargs, cuda_graphs="auto")
    eager = sim.train(**kwargs, cuda_graphs="off")
    compare(captured, eager)
    assert captured.metrics["cuda_graphs"]["replayed_updates"] > 0
    for left, right in zip(
        captured.metrics["epochs"][1:], eager.metrics["epochs"][1:], strict=True
    ):
        a = left["observations"]["gradients"]["global_pre_clip_l2_norm"]
        b = right["observations"]["gradients"]["global_pre_clip_l2_norm"]
        assert a["updates"] == b["updates"] == 3
        assert a["mean"] == pytest.approx(b["mean"], rel=3e-4, abs=3e-4)
        assert a["max"] == pytest.approx(b["max"], rel=3e-4, abs=3e-4)


def test_draws_separate_unweighted_cross_entropy_for_each_objective():
    spec = request()
    recipe = copy.deepcopy(spec.training)
    first = recipe["objectives"][0]
    first["weight"] = 2.0
    recipe["objectives"].append({**first, "target": "other", "weight": 3.0})
    targets = {**spec.targets, "other": 1 - spec.targets["label"]}
    result = train(
        replace(
            spec,
            training=recipe,
            targets=targets,
            validation=replace(spec.validation, targets=targets),
            observations=sim.EpochObservations(per_draw_validation=True),
        )
    )
    draw = result.metrics["epochs"][-1]["validation_draws"][0]
    assert draw["seed"] is None
    with torch.no_grad():
        forward, _ = result.model._forward(
            {"events": spec.input_bindings[0].value}, diagnostics=False
        )
    for index, target in enumerate(targets.values()):
        key = f"objective[{index}]"
        direct = torch.nn.functional.cross_entropy(forward.outputs["scores"], target)
        assert draw["cross_entropies"][key] == pytest.approx(float(direct))
        assert draw["correct"][key] == int(
            (forward.outputs["scores"].argmax(-1) == target).sum()
        )
    assert draw["loss"] == pytest.approx(
        2 * draw["cross_entropies"]["objective[0]"]
        + 3 * draw["cross_entropies"]["objective[1]"]
    )
