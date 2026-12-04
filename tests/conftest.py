import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from mechanisms.config import ROOT
from mechanisms.environment import Environment
from mechanisms.tasks import subset_sum


@pytest.fixture
def config():
    """Compose the default submission configuration.

    Returns:
        Resolved configuration.
    """
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
        return OmegaConf.to_container(compose(config_name="submit"), resolve=True)


@pytest.fixture
def make_env(config, tmp_path):
    """Provide a factory of subset-sum environments.

    Args:
        config: Composed submission configuration.
        tmp_path: Temporary directory for the audit.

    Returns:
        Function building an environment for seed 0.
    """

    def build():
        """Build an environment.

        Returns:
            Environment for seed 0.
        """
        public, answer = subset_sum.generate(config["task"], 0)
        return Environment(
            config, dict(public=public, answer=answer, seed=0), tmp_path / "audit.json"
        )

    return build
