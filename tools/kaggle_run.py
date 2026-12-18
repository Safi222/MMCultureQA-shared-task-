"""Run a notebook from this repo on a Kaggle GPU, from the VS Code terminal.

    python tools/kaggle_run.py notebooks/05_my_experiment.ipynb --slug mmcqa-arz-exp05 --wait --download

What it does:
  1. copies the notebook into a temporary folder with a kernel-metadata.json (GPU on, Internet on, private);
  2. `kaggle kernels push` uploads it and starts a "Save & Run All" run on Kaggle (it keeps running if you close VS Code);
  3. with --wait it checks the status every minute; with --download it saves the run's output files to outputs/<slug>/.

Needs: `pip install kaggle` and a Kaggle API token (Kaggle > Settings > API > Create New Token -> kaggle.json in
~/.kaggle/ on Mac/Linux or C:\\Users\\<you>\\.kaggle\\ on Windows). Never commit kaggle.json.

Secrets (HF_TOKEN, GITHUB_TOKEN): the CLI cannot attach Kaggle secrets. Push once, open the notebook on kaggle.com,
attach the secrets under Add-ons > Secrets, then push again with the same --slug. If a run says a token is missing,
attach them again in the web editor.
"""
import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

ACCELERATORS = {"t4x2": "NvidiaTeslaT4", "l4": "NvidiaL4X1"}  # L4 may not be available on free accounts


def kaggle_user():
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    for p in (pathlib.Path.home() / ".kaggle" / "kaggle.json",
              pathlib.Path.home() / ".config" / "kaggle" / "kaggle.json"):
        if p.exists():
            return json.loads(p.read_text())["username"]
    sys.exit("No Kaggle credentials found. Kaggle > Settings > API > Create New Token, then put kaggle.json in ~/.kaggle/")


def run(cmd):
    print("$", " ".join(cmd))
    out = subprocess.run(cmd, capture_output=True, text=True)
    print(out.stdout.strip() or out.stderr.strip())
    if out.returncode != 0:
        sys.exit(out.returncode)
    return out.stdout


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("notebook", help="path to the .ipynb to run")
    ap.add_argument("--slug", required=True, help="Kaggle notebook name, lowercase-with-dashes, e.g. mmcqa-arz-exp05")
    ap.add_argument("--gpu", default="t4x2", choices=ACCELERATORS, help="t4x2 (default, free) or l4")
    ap.add_argument("--source", action="append", default=[],
                    help="another Kaggle notebook whose output this one reads, e.g. safia/mmcqa-run1 (repeatable)")
    ap.add_argument("--dataset", action="append", default=[], help="a Kaggle dataset to attach, owner/name (repeatable)")
    ap.add_argument("--timeout", type=int, default=0, help="stop the run after this many seconds (0 = Kaggle's limit)")
    ap.add_argument("--wait", action="store_true", help="wait until the run finishes")
    ap.add_argument("--download", action="store_true", help="after --wait, download the outputs to outputs/<slug>/")
    a = ap.parse_args()

    nb = pathlib.Path(a.notebook)
    if not nb.exists() or nb.suffix != ".ipynb":
        sys.exit(f"not a notebook: {nb}")
    kid = f"{kaggle_user()}/{a.slug}"

    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(nb, pathlib.Path(tmp) / nb.name)
        meta = {
            "id": kid, "title": a.slug, "code_file": nb.name, "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": a.dataset, "kernel_sources": a.source, "competition_sources": [], "model_sources": [],
        }
        (pathlib.Path(tmp) / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        cmd = ["kaggle", "kernels", "push", "-p", tmp, "--accelerator", ACCELERATORS[a.gpu]]
        if a.timeout:
            cmd += ["--timeout", str(a.timeout)]
        run(cmd)
    print(f"\nRunning on Kaggle: https://www.kaggle.com/code/{kid}")

    if not a.wait:
        print(f"Check later with:  kaggle kernels status {kid}")
        return
    while True:
        time.sleep(60)
        status = subprocess.run(["kaggle", "kernels", "status", kid], capture_output=True, text=True).stdout.lower()
        print(time.strftime("%H:%M"), status.strip())
        if any(s in status for s in ("complete", "error", "cancel")):
            break
    if a.download:
        dest = pathlib.Path("outputs") / a.slug
        dest.mkdir(parents=True, exist_ok=True)
        run(["kaggle", "kernels", "output", kid, "-p", str(dest), "-o"])
        print(f"Outputs saved in {dest}/ (git ignores this folder)")


if __name__ == "__main__":
    main()
