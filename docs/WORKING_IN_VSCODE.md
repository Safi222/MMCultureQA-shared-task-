# Working on this project from VS Code

Three things: Git (push to GitHub), a Colab GPU inside VS Code (interactive), and Kaggle GPUs from the terminal (long runs).

## 1. One-time setup
1. Install **Git** and **VS Code**.
2. In VS Code, Extensions: install **Python**, **Jupyter** (Microsoft) and **Google Colab** (publisher: Google).
3. Terminal (`` Ctrl+` ``): `pip install kaggle` (for section 4).

## 2. Put the repo on GitHub
- **If `Safi222/mmcqa-arz` already exists on GitHub:** `git clone https://github.com/Safi222/mmcqa-arz.git`, copy these files into it (replace the old ones), then in the Source Control panel write a message and click **Commit**, then **Sync Changes**.
- **If it doesn't exist yet:** File > Open Folder > this folder. Source Control panel > **Publish to GitHub** > choose public or private. VS Code creates the repo and pushes.

After that, every change is: Source Control > message > Commit > Sync.
Never commit `kaggle.json`, `.env` or tokens (`.gitignore` already blocks them).

## 3. Interactive work on a Colab GPU (inside VS Code)
1. Open a notebook, click **Select Kernel** (top right) > **Colab** > **New Colab Server** > **GPU** > **T4**, and sign in with Google.
2. Cells now run on Colab's GPU; you edit in VS Code.

Two limits of the extension (as of now):
- `drive.mount()` does not work. Keep inputs on **Hugging Face** instead (task data is already loaded from there; upload adapters to a private HF model repo).
- Colab Secrets (`userdata.get`) do not work. Log in with `from huggingface_hub import login; login()` and paste the token when asked, or put it in a `.env` file on the runtime.
- The Colab runtime cannot see your local files; anything it needs must be downloaded inside the notebook.

Good for: short tests, debugging, plots. Colab can disconnect, so don't use it for 5-hour training.

## 4. Long runs on Kaggle GPUs (from the VS Code terminal)
1. Kaggle > Settings > API > **Create New Token** → `kaggle.json`. Put it in `~/.kaggle/` (Windows: `C:\Users\<you>\.kaggle\`).
2. Run a notebook on Kaggle's T4 ×2:
   ```bash
   python tools/kaggle_run.py notebooks/05_my_experiment.ipynb --slug mmcqa-arz-exp05 --wait --download
   ```
   It uploads the notebook, runs **Save & Run All** on Kaggle (it keeps running if you close your laptop), waits, and downloads the outputs to `outputs/mmcqa-arz-exp05/`.
3. Without `--wait`: check with `kaggle kernels status <you>/mmcqa-arz-exp05`, download later with `kaggle kernels output <you>/mmcqa-arz-exp05 -p outputs/exp05`.
4. **Secrets:** the first time, open the notebook on kaggle.com and attach `HF_TOKEN` under Add-ons > Secrets, then push again with the same `--slug`.
5. To read another run's outputs (e.g. the trained adapter), add `--source <you>/<that-notebook-slug>`; it appears under `/kaggle/input/`.

Kaggle gives 30 GPU hours a week (resets Saturday). Check the quota on kaggle.com before long runs.
