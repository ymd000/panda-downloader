# panda-downloader

CLI tool to download [PANDA](https://www.kaggle.com/competitions/prostate-cancer-grade-assessment) competition data from Kaggle.

## Setup

1. Get your Kaggle API key from https://www.kaggle.com/settings → API → Create New Token
2. Place it at `~/.kaggle/kaggle.json`
3. Accept the competition rules at https://www.kaggle.com/competitions/prostate-cancer-grade-assessment/rules

```bash
uv sync
```

## Usage

```bash
# Download everything (default)
uv run panda-dl --savedir /path/to/data

# Download specific targets
uv run panda-dl masks --savedir /path/to/data
uv run panda-dl images masks --savedir /path/to/data
uv run panda-dl csvs --savedir /path/to/data
```

Existing complete files are skipped. Partial downloads are resumed automatically.
