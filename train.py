import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from absl import app
from absl import flags
from ml_collections import config_flags

from leaknet import network, training

FLAGS = flags.FLAGS

flags.DEFINE_string("workdir", "results", "Directory to store the networks.")

config_flags.DEFINE_config_file(
    "config",
    "configs/leaknet.py",
    "File path to the training hyperparameter configuration.",
    lock_config=True,
)


def main(argv):
    path = network.get_path(FLAGS.workdir, FLAGS.config)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    training.train(FLAGS.config, path)


if __name__ == "__main__":
    app.run(main)
