import json
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from absl import app
from absl import flags
from absl import logging
from ml_collections import config_flags

import numpy as np

from leaknet import evaluation, network
from leaknet.samples import PIPELINES

FLAGS = flags.FLAGS

flags.DEFINE_string("workdir", "results", "Directory of the networks and sets.")

config_flags.DEFINE_config_file(
    "config",
    "configs/leaknet.py",
    "File path to the configuration.",
    lock_config=True,
)


def main(argv):
    config = FLAGS.config
    pipeline = PIPELINES[config.pipeline]
    path = network.get_path(FLAGS.workdir, config)
    model = network.load_network(path)

    def answer(name, with_base):
        path = os.path.join(FLAGS.workdir, "sets", f"{config.pipeline}_{name}.npz")
        data = dict(np.load(path))
        probs = network.predict(model, data, pipeline, with_base)
        locations, scores = [v.double().cpu().numpy() for v in network.locate(probs)]
        return evaluation.Counts(locations, scores, data)

    # The validation set gives one threshold without and one with a baseline
    # signal
    thresholds = {}
    for mode in ("without_base", "with_base"):
        with_base = mode == "with_base"
        thresholds[mode] = answer("validation", with_base).find_threshold()
        for name in ("in_distribution", "out_of_distribution"):
            res = answer(name, with_base).measures(thresholds[mode])
            res["error"] *= pipeline.L
            logging.info(
                "{} {}: top-3 recall {:.3f}, mean error {:.1f} m, "
                "recall {:.3f}, precision {:.3f}".format(
                    name, mode, *res.values()
                )
            )
    json.dump(thresholds, open(path.replace(".pt", ".json"), "w"), indent=1)


if __name__ == "__main__":
    app.run(main)
