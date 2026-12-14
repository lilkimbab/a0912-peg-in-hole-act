"""Download the upstream robot descriptions at pinned commits into third_party/.

- doosan-robot2 (Apache-2.0): A0912 URDF + .dae meshes (+ Doosan's own MJCF, used only as a
  cross-check of our conversion, never as the model we simulate).
- mujoco_menagerie: Robotiq 2F-85 MJCF + STL meshes.

Pinning commits keeps the build reproducible even if upstream changes.
"""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from a0912sim.paths import DOOSAN_DIR, MENAGERIE_DIR  # noqa: E402

DOOSAN_SHA = "8a17c43590f30ed21b229fa9beb0047e66def641"  # branch jazzy, 2026-12
MENAGERIE_SHA = "c78175e250ba36b0c131b8886bdce64eb77bb22a"  # branch main, 2026-12

MESH_PARTS = ["0_0", "1_0", "1_1", "1_2", "2_0", "2_1", "2_2", "3_0", "3_1", "4_0", "4_1", "5_0", "5_1", "6_0"]

DOOSAN_FILES = (
    ["LICENSE", "dsr_description2/urdf/a0912.white.urdf"]
    + [f"dsr_description2/meshes/a0912_white/A0912_{p}.dae" for p in MESH_PARTS]
    + [f"dsr_description2/meshes/a0912_collision/A0912_{p}.dae" for p in MESH_PARTS]
    + ["dsr_description2/mujoco_models/a0912/a0912.xml"]  # reference only
)
MENAGERIE_FILES = [
    "robotiq_2f85/2f85.xml",
    "robotiq_2f85/LICENSE",
    "robotiq_2f85/README.md",
] + [
    f"robotiq_2f85/assets/{n}.stl"
    for n in ["base", "base_mount", "coupler", "driver", "follower", "pad", "silicone_pad", "spring_link"]
]


def fetch(repo: str, sha: str, files: list[str], dest: Path) -> None:
    for rel in files:
        out = dest / rel
        if out.exists() and out.stat().st_size > 0:
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{repo}/{sha}/{rel}"
        print("GET", url)
        with urllib.request.urlopen(url, timeout=60) as r:
            out.write_bytes(r.read())


def main() -> None:
    fetch("DoosanRobotics/doosan-robot2", DOOSAN_SHA, DOOSAN_FILES, DOOSAN_DIR)
    fetch("google-deepmind/mujoco_menagerie", MENAGERIE_SHA, MENAGERIE_FILES, MENAGERIE_DIR)
    (DOOSAN_DIR / "COMMIT").write_text(DOOSAN_SHA + "\n")
    (MENAGERIE_DIR / "COMMIT").write_text(MENAGERIE_SHA + "\n")
    print("done")


if __name__ == "__main__":
    main()
