"""Bundle the large results that are not in git, for upload to a download link (README "다운로드").

    uv run python scripts/package_release.py --final act_v2 --demos demos_v2 --runs act_main act_v2 act_v3 act_v4

-> outputs/release/
   checkpoints.zip   final.pt + train_log.csv + summary.json of every listed run
   <demos>.hdf5      demonstration file of the final model (already gzip-compressed inside, copied as is)
   eval_records.zip  outputs/eval/*.json and *_traj.npz (every evaluation, per-step state) + all evaluation videos
   SHA256SUMS.txt    checksums, so a download can be verified
The final model's checkpoint is also copied to checkpoints/<final>.pt inside the repository (28 MB) so that the
evaluation in the README runs without downloading anything.
"""
import argparse
import hashlib
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", required=True, help="run name of the final model, e.g. act_v2")
    ap.add_argument("--demos", required=True, help="demonstration file of the final model, e.g. demos_v2")
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()
    out = ROOT / "outputs" / "release"
    out.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(out / "checkpoints.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for run in args.runs:
            d = ROOT / "outputs" / "checkpoints" / run
            for name in ["final.pt", "train_log.csv", "summary.json"]:
                if (d / name).exists():
                    z.write(d / name, f"checkpoints/{run}/{name}")
    shutil.copy(ROOT / "outputs" / "data" / f"{args.demos}.hdf5", out / f"{args.demos}.hdf5")
    with zipfile.ZipFile(out / "eval_records.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((ROOT / "outputs" / "eval").glob("*")):
            if p.is_file() and p.suffix in (".json", ".npz", ".csv"):
                z.write(p, f"eval/{p.name}")
        for p in sorted((ROOT / "outputs" / "videos").rglob("*.mp4")):
            z.write(p, f"videos/{p.relative_to(ROOT / 'outputs' / 'videos').as_posix()}")

    repo_ckpt = ROOT / "checkpoints"
    repo_ckpt.mkdir(exist_ok=True)
    shutil.copy(ROOT / "outputs" / "checkpoints" / args.final / "final.pt", repo_ckpt / f"{args.final}.pt")

    lines = [f"{sha256(p)}  {p.name}" for p in sorted(out.iterdir()) if p.is_file() and p.name != "SHA256SUMS.txt"]
    (out / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")
    for p in sorted(out.iterdir()):
        print(f"{p.stat().st_size / 2**20:8.1f} MB  {p.name}")
    print(f"{(repo_ckpt / f'{args.final}.pt').stat().st_size / 2**20:8.1f} MB  checkpoints/{args.final}.pt (in the repository)")


if __name__ == "__main__":
    main()
