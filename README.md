# panda-downloader

CLI tool to download [PANDA](https://www.kaggle.com/competitions/prostate-cancer-grade-assessment) competition data from Kaggle.

## Setup

1. Get your token from https://www.kaggle.com/settings → API → Create New Token
2. Place it at `~/.kaggle/access_token`:
   ```bash
   mkdir -p ~/.kaggle && echo 'KGAT_xxxx...' > ~/.kaggle/access_token && chmod 600 ~/.kaggle/access_token
   ```
3. Accept the competition rules at https://www.kaggle.com/competitions/prostate-cancer-grade-assessment/rules
4. Install dependencies:
   ```bash
   uv sync
   ```

## Usage

```bash
# Download everything (default)
uv run panda-dl --output /path/to/data

# Download specific targets
uv run panda-dl --output /path/to/data --images
uv run panda-dl --output /path/to/data --masks
uv run panda-dl --output /path/to/data --csvs
uv run panda-dl --output /path/to/data --images --masks
```

Existing complete files are skipped. Partial downloads are resumed automatically.

## Data structure

```
data/
├── train.csv
├── test.csv
├── sample_submission.csv
├── train_images/          # {image_id}.tiff
└── train_label_masks/     # {image_id}_mask.tiff
```

`train_images` and `train_label_masks` contain 10,616 TIFF files each.

## Kaggle daily quota

Kaggle imposes a daily download quota. When the limit is hit, the downloader
automatically sleeps until the quota resets (typically ~26 hours) and resumes.

To run unattended over SSH, use `tmux`:

```bash
tmux new -s panda
uv run panda-dl --output /path/to/data
# Ctrl+B → D to detach; SSH can be disconnected safely
tmux attach -t panda      # re-attach to check progress
```
