import ml_collections


def get_config():
    """Get the default configuration."""
    config = ml_collections.ConfigDict()

    config.name = "leaknet"

    # Problem setup
    config.pipeline = "chamran"  # key of samples.PIPELINES
    config.ranges = "default"  # of the training samples, key of samples.RANGES
    config.test_ranges = "default"  # of the validation and in-distribution test sets

    # Arch
    config.arch = arch = ml_collections.ConfigDict()
    arch.hidden_dim = 384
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
    training.num_samples = 16000000
    training.batch_size = 256
    training.pool_size = 1024  # tests simulated at once
    training.num_views = 2  # samples of every simulated test

    # Logging
    config.logging = logging = ml_collections.ConfigDict()
    logging.log_every_steps = 200
    logging.eval_every_steps = 1000

    # Integer for the random seeds of the weights and the samples
    config.seed = 1

    return config
