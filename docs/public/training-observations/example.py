"""Compact reference timing, three validation draws and global gradient norms."""

import json
import shutil
from pathlib import Path

import numpy as np
import torch

from snnlab import lang, sim, viz

OUTPUT_DIR = Path(__file__).resolve().parent / "results"


class ReferenceTiming:
    def __init__(self, config):
        self.count = self.power = self.samples = 0

    def add(self, batch):
        counts = batch.signals["E.spikes"].sum(-1)
        self.count += float(counts.sum())
        self.power += float(counts.square().sum())
        self.samples += batch.sample_count

    def finish(self):
        return {
            "population_count_power": self.power / self.samples,
            "spike_weighted_population_count": self.power / self.count
            if self.count
            else None,
            "status": "ok" if self.count else "no_spikes",
        }


class AccuracyByRate:
    def __init__(self, config):
        self.groups = {}

    def add(self, batch):
        correct = (
            (batch.predictions["scores"].argmax(-1) == batch.targets["label"])
            .cpu()
            .tolist()
        )
        for rate, hit in zip(
            batch.metadata.encoder.selected_rates_hz, correct, strict=True
        ):
            group = self.groups.setdefault(str(rate), {"examples": 0, "correct": 0})
            group["examples"] += 1
            group["correct"] += int(hit)

    def finish(self):
        return {
            key: {**group, "accuracy": group["correct"] / group["examples"]}
            for key, group in self.groups.items()
        }


def prepare_results():
    if OUTPUT_DIR.is_symlink():
        OUTPUT_DIR.unlink()
    elif OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True)


def main():
    prepare_results()
    features = np.array(
        [[1, 0], [0, 1], [1, 0.1], [0.1, 1], [0.8, 0.2]], dtype=np.float32
    )
    snapshot = OUTPUT_DIR / "data.npz"
    np.savez(
        snapshot,
        features=features,
        labels=np.array([0, 1, 0, 1, 0]),
        sample_ids=np.arange(100, 105),
    )

    net = lang.Network("training_observations", dt=1 * lang.ms)
    events = net.input(
        "events", shape=("time", "batch", 2), signal_type="spikes", unit="spike"
    )
    cells = net.population(
        "E",
        size=2,
        neuron=lang.LeakyIntegrator(tau=2 * lang.ms, soft_reset_threshold=1.0),
        spiking=True,
    )
    drive = net.connect(
        events,
        cells.excitatory,
        name="drive",
        synapse=lang.LeakyIntegrator(tau=2 * lang.ms),
        weight=lang.LowerClampedNormal(4, 0.1),
    )
    scores = lang.reduce(
        cells.pre_reset_voltage, operation="mean", over="time", name="mean"
    )
    net.output("scores", scores)
    recipe = lang.TrainSpec(
        objectives=[lang.CrossEntropy(prediction=scores, target="label")],
        parameter_groups=[lang.ParameterGroup([drive.weight], name="weights", lr=0.01)],
        optimizer=lang.AdamW(weight_decay=0),
        gradient_clip=0.01,
    )
    bundle = lang.compile(net, training=recipe)
    viz.render_diagram(
        lang.diagram(bundle, view="expanded"),
        OUTPUT_DIR / "network.png",
        scale=2,
    )

    def data(split):
        return sim.DatasetSnapshotBinding(
            path=snapshot,
            input_id="events",
            dataset_id="tiny-two-class",
            split=split,
            encoder=sim.DatasetEncoder(
                "rate_poisson",
                duration_ms=20,
                rates_hz=(200, 500, 900),
                seed=11,
                rng_policy="sample_v1",
            ),
            target_id="label",
            sample_ids_key="sample_ids",
        )

    reference = torch.zeros(20, 1, 2)
    reference[::2, 0, 0] = 1
    result = sim.train(
        graph=bundle.graph,
        training=bundle.training,
        input_bindings=(data("train"),),
        validation=sim.ValidationSpec(
            input_bindings=(data("validation"),), encoding_seeds=(7, 11, 19)
        ),
        epochs=2,
        batch_size=2,
        device="cpu",
        performance=sim.Performance(compile_mode=None, dataset_prefetch=2),
        diagnostics=False,
        observations=sim.EpochObservations(
            per_draw_validation=True,
            global_gradient_norm=True,
            validation_observers={
                "accuracy_by_rate": sim.ObservationReducer(
                    AccuracyByRate,
                    identity="example.accuracy_by_rate",
                    predictions=("scores",),
                    targets=("label",),
                )
            },
            probes={
                "reference": sim.ObservationProbe(
                    input_bindings=(sim.DenseArrayBinding("events", reference),),
                    observers={
                        "timing": sim.ObservationReducer(
                            ReferenceTiming,
                            identity="example.reference_timing",
                            signals=("E.spikes",),
                        )
                    },
                )
            },
        ),
        save_final_checkpoint=OUTPUT_DIR / "checkpoint",
    )
    (OUTPUT_DIR / "epochs.json").write_text(
        json.dumps(result.metrics["epochs"], indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
