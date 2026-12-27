import json
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from absl import app
from absl import flags
from ml_collections import config_flags

import matplotlib.pyplot as plt
import numpy as np

from leaknet import network, records
from leaknet.problems import NUM_BINS, PIPELINES, STEPS, T0, T_NET

FLAGS = flags.FLAGS

flags.DEFINE_string("workdir", "results", "Directory of the networks.")
flags.DEFINE_string("record", None, "File of the measured record.")
flags.DEFINE_float("flow", None, "Flow before the closure (l/s).")
flags.DEFINE_string("base_record", None, "File of a leak-free record.")
flags.DEFINE_float("base_flow", None, "Flow of the leak-free record (l/s).")
flags.DEFINE_string("plot", None, "File for a figure of the record and the maps.")

config_flags.DEFINE_config_file(
    "config",
    "configs/leaknet.py",
    "File path to the configuration.",
    lock_config=True,
)


def plot(data, probs, places, scores, threshold, pipeline):
    """The record above, the probabilities along the pipeline below."""
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 4.6), layout="constrained")
    t = (T0 + np.arange(T_NET) / STEPS) * pipeline.tau
    ax1.plot(t, data["h"][0, :T_NET], color="black", lw=0.9)
    ax1.set_xlabel("Time after the closure (s)")
    ax1.set_ylabel("Change of the head (m)")

    x = (np.arange(NUM_BINS) + 0.5) / NUM_BINS * pipeline.L
    y = probs[network.NEAR]
    ax2.plot(x, y, color="black", lw=1.1, label="Leak within 2 % of the length")
    label = "Dead-end branch"
    ax2.plot(x, probs[-1], color="#0072B2", lw=1.1, ls="--", label=label)
    for place, score in zip(places, scores):
        face = "black" if score >= threshold else "white"
        args = dict(marker="o", ms=5, mec="black", mfc=face, clip_on=False)
        ax2.plot(place, np.interp(place, x, y), **args)
    ax2.set_xlim(0, pipeline.L)
    ax2.set_ylim(0, 1)
    ax2.set_xlabel("Distance from the tank (m)")
    ax2.set_ylabel("Probability")
    ax2.legend(frameon=False)
    fig.savefig(FLAGS.plot, dpi=200)


def main(argv):
    config = FLAGS.config
    pipeline = PIPELINES[config.pipeline]
    path = network.get_path(FLAGS.workdir, config)
    model = network.load_network(path)
    thresholds = json.load(open(path.replace(".pt", ".json")))

    args = (FLAGS.flow, FLAGS.base_record, FLAGS.base_flow)
    data = records.load_records(FLAGS.record, pipeline, *args)
    with_base = FLAGS.base_record is not None
    threshold = thresholds["with_base" if with_base else "without_base"]
    probs = network.predict(model, data, pipeline, with_base)
    places, scores = [v.double().cpu().numpy()[0] for v in network.locate(probs)]
    places = places * pipeline.L

    for place, score in zip(places, scores):
        text = "reported leak" if score >= threshold else "candidate location"
        print("{:6.1f} m  score {:.3f}  {}".format(place, score, text))
    if FLAGS.plot is not None:
        probs = probs[0].cpu().numpy()
        plot(data, probs, places, scores, threshold, pipeline)


if __name__ == "__main__":
    flags.mark_flags_as_required(["record"])
    app.run(main)
