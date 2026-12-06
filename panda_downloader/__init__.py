import argparse
import csv
import json
import sys
import time
import zipfile
from pathlib import Path
from urllib.parse import quote

import requests
import requests.auth
from tqdm import tqdm


class _BearerAuth(requests.auth.AuthBase):
    """リダイレクト後も Bearer token を再付与する。"""
    def __init__(self, token: str) -> None:
        self.token = token

    def __call__(self, r: requests.PreparedRequest) -> requests.PreparedRequest:
        r.headers["Authorization"] = f"Bearer {self.token}"
        return r


COMPETITION = "prostate-cancer-grade-assessment"
API_BASE = "https://www.kaggle.com/api/v1"
ACCESS_TOKEN = Path.home() / ".kaggle" / "access_token"
KAGGLE_JSON = Path.home() / ".kaggle" / "kaggle.json"
COMPETITION_PAGE = f"https://www.kaggle.com/competitions/{COMPETITION}/rules"

MAX_RETRIES = 5
REQUEST_DELAY = 0.5  # seconds between file requests
TIMEOUT = (30, 120)  # (connect, read) seconds

CSV_FILES = ["sample_submission.csv", "test.csv", "train.csv"]
DIR_FILES = ["train_images", "train_label_masks"]


def build_session() -> requests.Session:
    session = requests.Session()
    session.headers["User-Agent"] = "python-kaggle/1.6.17"
    if ACCESS_TOKEN.exists():
        token = ACCESS_TOKEN.read_text().strip()
        session.auth = _BearerAuth(token)
        return session
    if KAGGLE_JSON.exists():
        creds = json.loads(KAGGLE_JSON.read_text())
        session.auth = (creds["username"], creds["key"])
        return session
    print("Error: credentials not found.", file=sys.stderr)
    print(f"  Option 1 (Kaggle CLI copy-paste): echo <token> > {ACCESS_TOKEN} && chmod 600 {ACCESS_TOKEN}", file=sys.stderr)
    print(f"  Option 2 (kaggle.json): place it at {KAGGLE_JSON}", file=sys.stderr)
    print( "  Get your token: https://www.kaggle.com/settings → API", file=sys.stderr)
    sys.exit(1)


class DownloadError(Exception):
    pass


def _remote_size(resp: requests.Response, offset: int) -> int | None:
    content_range = resp.headers.get("Content-Range", "")
    total = content_range.rsplit("/", 1)[-1]
    if total.isdigit():
        return int(total)
    length = resp.headers.get("Content-Length")
    if length is None:
        return None
    return int(length) + (offset if resp.status_code == 206 else 0)


def _download_raw(
    session: requests.Session,
    remote_path: str,
    dest: Path,
    desc: str,
) -> None:
    """1ファイル（またはzip）をダウンロードする。サイズが一致するまで再開・再試行する。"""
    if not dest.parent.is_dir():
        dest.parent.mkdir(parents=True, exist_ok=True)
    last_error = "unknown error"
    actual_remote: int | None = None

    for attempt in range(1, MAX_RETRIES + 1):
        offset = dest.stat().st_size if dest.exists() else 0

        url = f"{API_BASE}/competitions/data/download/{COMPETITION}/{quote(remote_path, safe='')}"
        headers: dict[str, str] = {}
        if offset:
            headers["Range"] = f"bytes={offset}-"

        try:
            resp = session.get(url, headers=headers, stream=True, timeout=TIMEOUT)
            if resp.status_code == 403:
                print(f"Error: Access denied. Accept the competition rules at:\n  {COMPETITION_PAGE}", file=sys.stderr)
                sys.exit(1)
            if resp.status_code == 429:
                retry_after = int(resp.headers.get("Retry-After", 0))
                if retry_after > 300:
                    from datetime import datetime, timedelta
                    resume_at = datetime.now() + timedelta(seconds=retry_after)
                    print(f"\nError: Kaggle daily download quota exceeded.", file=sys.stderr)
                    print(f"  Retry-After: {retry_after}s — resume after {resume_at.strftime('%Y-%m-%d %H:%M')}", file=sys.stderr)
                    sys.exit(1)
                tqdm.write(f"  429 rate limited, waiting {retry_after or 60}s...", file=sys.stderr)
                time.sleep(retry_after or 60)
                attempt -= 1  # 429 はリトライ回数に数えない
                continue
            if resp.status_code == 416:
                actual_remote = _remote_size(resp, offset)
                if actual_remote == offset:
                    return
                raise DownloadError(f"local ({offset} B) doesn't match remote ({actual_remote} B): {dest}")
            resp.raise_for_status()

            actual_remote = _remote_size(resp, offset)
            if resp.status_code != 206:
                offset = 0

            with (
                open(dest, "ab" if offset else "wb") as f,
                tqdm(
                    total=actual_remote,
                    initial=offset,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=desc,
                    leave=True,
                ) as bar,
            ):
                for chunk in resp.iter_content(chunk_size=65536):
                    f.write(chunk)
                    bar.update(len(chunk))

        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as e:
            last_error = str(e)
            tqdm.write(f"  retry {attempt}/{MAX_RETRIES}: {e}", file=sys.stderr)
            continue

        size = dest.stat().st_size
        if actual_remote is None:
            tqdm.write(f"  WARNING: remote size unknown, cannot verify {dest.name} ({size} B)", file=sys.stderr)
            return
        if size == actual_remote:
            return
        if size > actual_remote:
            raise DownloadError(f"local ({size} B) > remote ({actual_remote} B): {dest}")
        last_error = f"incomplete ({size}/{actual_remote} B)"
        tqdm.write(f"  retry {attempt}/{MAX_RETRIES}: {last_error}, resuming...", file=sys.stderr)

    raise DownloadError(f"gave up after {MAX_RETRIES} attempts: {last_error}")


def download_csv(session: requests.Session, name: str, output: Path) -> None:
    dest = output / name
    if dest.exists():
        print(f"  skip {name} (already exists)")
        return
    _download_raw(session, name, dest, name)


def _read_image_ids(csv_path: Path) -> list[str]:
    with open(csv_path, newline="") as f:
        return [row["image_id"] for row in csv.DictReader(f)]


def _extract_zip(zip_path: Path, dest: Path) -> None:
    """zip から dest と同名のファイルを取り出す。"""
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        target = dest.name if dest.name in names else names[0]
        data = zf.read(target)
    dest.write_bytes(data)
    zip_path.unlink()


def _download_tiff(
    session: requests.Session,
    remote_path: str,
    dest: Path,
    desc: str,
) -> None:
    """TIFF を zip で受け取りつつ展開して保存する。zip は中間ファイルとして扱う。"""
    if dest.exists():
        return
    zip_dest = dest.with_suffix(".tiff.zip")
    _download_raw(session, remote_path, zip_dest, desc)
    _extract_zip(zip_dest, dest)


def download_images(session: requests.Session, output: Path, train_csv: Path) -> None:
    ids = _read_image_ids(train_csv)
    target_dir = output / "train_images"
    target_dir.mkdir(exist_ok=True)

    pending = [i for i in ids if not (target_dir / f"{i}.tiff").exists()]
    print(f"  {len(ids)} images total — {len(ids) - len(pending)} already exist, {len(pending)} to download.")

    failed: list[str] = []
    for idx, image_id in enumerate(ids, 1):
        dest = target_dir / f"{image_id}.tiff"
        if dest.exists():
            continue
        time.sleep(REQUEST_DELAY)
        try:
            _download_tiff(session, f"train_images/{image_id}.tiff", dest, f"[{idx}/{len(ids)}] {image_id}.tiff")
        except Exception as e:
            tqdm.write(f"  FAILED: {image_id}.tiff ({e})", file=sys.stderr)
            failed.append(image_id)

    if failed:
        raise DownloadError(f"{len(failed)} files failed")


def download_masks(session: requests.Session, output: Path, train_csv: Path) -> None:
    ids = _read_image_ids(train_csv)
    target_dir = output / "train_label_masks"
    target_dir.mkdir(exist_ok=True)

    pending = [i for i in ids if not (target_dir / f"{i}_mask.tiff").exists()]
    print(f"  {len(ids)} masks total — {len(ids) - len(pending)} already exist, {len(pending)} to download.")

    failed: list[str] = []
    for idx, image_id in enumerate(ids, 1):
        dest = target_dir / f"{image_id}_mask.tiff"
        if dest.exists():
            continue
        time.sleep(REQUEST_DELAY)
        try:
            _download_tiff(session, f"train_label_masks/{image_id}_mask.tiff", dest, f"[{idx}/{len(ids)}] {image_id}_mask.tiff")
        except Exception as e:
            tqdm.write(f"  FAILED: {image_id}_mask.tiff ({e})", file=sys.stderr)
            failed.append(image_id)

    if failed:
        raise DownloadError(f"{len(failed)} files failed")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download PANDA (prostate-cancer-grade-assessment) data from Kaggle",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data"),
        metavar="DIR",
        help="Output directory (default: data/)",
    )
    parser.add_argument("--images", action="store_true", help="Download train_images/")
    parser.add_argument("--masks", action="store_true", help="Download train_label_masks/")
    parser.add_argument("--csvs", action="store_true", help="Download CSV files")
    args = parser.parse_args()

    any_specified = args.images or args.masks or args.csvs
    want_images = not any_specified or args.images
    want_masks = not any_specified or args.masks
    want_csvs = not any_specified or args.csvs

    output: Path = args.output
    if not output.is_dir():
        output.mkdir(parents=True, exist_ok=True)

    session = build_session()
    failed: list[str] = []

    if want_csvs:
        print("Downloading CSV files...")
        for name in CSV_FILES:
            try:
                download_csv(session, name, output)
            except Exception as e:
                tqdm.write(f"  FAILED: {name} ({e})", file=sys.stderr)
                failed.append(name)

    train_csv = output / "train.csv"
    if (want_images or want_masks) and not train_csv.exists():
        print("train.csv not found — downloading first...")
        try:
            download_csv(session, "train.csv", output)
        except Exception as e:
            print(f"Error: cannot download train.csv: {e}", file=sys.stderr)
            sys.exit(1)

    if want_images:
        print("Downloading train_images/...")
        try:
            download_images(session, output, train_csv)
        except Exception as e:
            tqdm.write(f"  FAILED: train_images ({e})", file=sys.stderr)
            failed.append("train_images")

    if want_masks:
        print("Downloading train_label_masks/...")
        try:
            download_masks(session, output, train_csv)
        except Exception as e:
            tqdm.write(f"  FAILED: train_label_masks ({e})", file=sys.stderr)
            failed.append("train_label_masks")

    if failed:
        print(f"\nFailed: {', '.join(failed)}", file=sys.stderr)
        sys.exit(1)
    else:
        print("\nDone.")
