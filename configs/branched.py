from configs.leaknet import get_config as get_base_config


def get_config():
    config = get_base_config()
    config.pipeline = "perugia_branched"
    config.ranges = config.test_ranges = "long_branches"
    return config
