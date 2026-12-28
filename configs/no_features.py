from configs.leaknet import get_config as get_base_config


def get_config():
    config = get_base_config()
    config.name = "no_features"
    config.ranges = "no_features"  # tested with pipe features as before
    return config
