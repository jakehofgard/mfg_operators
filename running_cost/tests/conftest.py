from pathlib import Path


def pytest_configure(config):
    # Keep pytest's temporary datasets and checkpoints in this experiment folder.
    if config.option.basetemp is None:
        config.option.basetemp = str(Path(__file__).resolve().parents[1] / '.test_tmp')
