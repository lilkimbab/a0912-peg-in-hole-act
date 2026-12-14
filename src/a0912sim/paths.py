from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY = ROOT / "third_party"
ASSETS = ROOT / "assets"
ROBOT_DIR = ASSETS / "robot"
OUTPUTS = ROOT / "outputs"

DOOSAN_DIR = THIRD_PARTY / "doosan-robot2"
MENAGERIE_DIR = THIRD_PARTY / "mujoco_menagerie"
