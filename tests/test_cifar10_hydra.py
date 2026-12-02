from pathlib import Path
import unittest

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from scripts.train import parse_args


class TestCIFAR10Hydra(unittest.TestCase):
    def test_pilots_match_published_json_recipes(self):
        configs = Path(__file__).resolve().parents[1] / "configs"
        with initialize_config_dir(config_dir=str(configs), version_base="1.3"):
            for path in sorted(configs.glob("cifar10_tiny_*.json")):
                with self.subTest(experiment=path.stem):
                    cfg = compose(config_name="config", overrides=[
                        f"experiment={path.stem}", "system.output=runs/test",
                    ])
                    system = OmegaConf.to_container(cfg.system, resolve=True)
                    training = OmegaConf.to_container(cfg.training, resolve=True)
                    _, hydra_args = parse_args([], {**system, **training})
                    _, json_args = parse_args(["--config", str(path)])
                    self.assertEqual(hydra_args.tracker, "clearml")
                    for key, value in vars(json_args).items():
                        if key not in ("config", "output", "tracker"):
                            self.assertEqual(getattr(hydra_args, key), value, key)
