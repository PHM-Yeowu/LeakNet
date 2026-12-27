import ml_collections


def get_config():
    """Get the default configuration."""
    config = ml_collections.ConfigDict()

    config.name = "leaknet"

    # Problem setup
    config.pipeline = "chamran"  # key of problems.PIPELINES
    config.ranges = "default"  # of the training problems, key of problems.RANGES
    config.test_ranges = "default"  # of the validation and in-range problems

    # Arch
    config.arch = arch = ml_collections.ConfigDict()
    arch.hidden_dim = 256
    arch.num_layers = 8

    # Optim
    config.optim = optim = ml_collections.ConfigDict()
    optim.learning_rate = 2e-3  # Muon, matrices of the encoder
    optim.learning_rate_rest = 5e-4  # AdamW, all other weights
    optim.weight_decay = 0.02
    optim.warmup_steps = 2000
    optim.max_grad_norm = 1.0

    # Training
    config.training = training = ml_collections.ConfigDict()
    training.num_records = 16000000
    training.batch_size = 256
    training.pool_size = 1024  # problems simulated at once
    training.num_views = 2  # records of every simulated problem

    # Logging
    config.logging = logging = ml_collections.ConfigDict()
    logging.log_every_steps = 200
    logging.eval_every_steps = 1000

    # Integer for the random seeds of the weights and the problems
    config.seed = 1

    return config
