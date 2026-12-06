import argparse
import csv
import json
import sys
import time
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote

import requests
import requests.auth
from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

console = Console()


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
    console.print("[red]Error:[/red] credentials not found.")
    console.print(f"  Option 1: echo <token> > {ACCESS_TOKEN} && chmod 600 {ACCESS_TOKEN}")
    console.print(f"  Option 2: place kaggle.json at {KAGGLE_JSON}")
    console.print("  Get your token: https://www.kaggle.com/settings → API")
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
    progress: Progress,
    file_task: TaskID,
) -> None:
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
                console.print(f"\n[red]Error:[/red] Access denied. Accept the rules at:\n  {COMPETITION_PAGE}")
                sys.exit(1)
            if resp.status_code == 429:
                retry_after = int(resp.headers.get("Retry-After", 60))
                resume_at = datetime.now() + timedelta(seconds=retry_after)
                console.print(
                    f"\n[yellow]429 quota exceeded.[/yellow] Sleeping {retry_after}s"
                    f" until [cyan]{resume_at.strftime('%Y-%m-%d %H:%M:%S')}[/cyan] ..."
                )
                time.sleep(retry_after)
                attempt -= 1
                continue
            if resp.status_code == 416:
                actual_remote = _remote_size(resp, offset)
                if actual_remote == offset:
                    progress.update(file_task, completed=offset, total=offset)
                    return
                raise DownloadError(f"local ({offset} B) doesn't match remote ({actual_remote} B)")
            resp.raise_for_status()

            actual_remote = _remote_size(resp, offset)
            if resp.status_code != 206:
                offset = 0

            progress.update(file_task, completed=offset, total=actual_remote)
            with open(dest, "ab" if offset else "wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    f.write(chunk)
                    progress.update(file_task, advance=len(chunk))

        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as e:
            last_error = str(e)
            console.print(f"  [yellow]retry {attempt}/{MAX_RETRIES}:[/yellow] {e}")
            continue

        size = dest.stat().st_size
        if actual_remote is None:
            console.print(f"  [yellow]WARNING:[/yellow] remote size unknown ({dest.name}, {size} B)")
            return
        if size == actual_remote:
            return
        if size > actual_remote:
            raise DownloadError(f"local ({size} B) > remote ({actual_remote} B)")
        last_error = f"incomplete ({size}/{actual_remote} B)"
        console.print(f"  [yellow]retry {attempt}/{MAX_RETRIES}:[/yellow] {last_error}, resuming...")

    raise DownloadError(f"gave up after {MAX_RETRIES} attempts: {last_error}")


def _make_progress() -> Progress:
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    )


def download_csv(session: requests.Session, name: str, output: Path) -> None:
    dest = output / name
    if dest.exists():
        console.print(f"  skip [dim]{name}[/dim] (already exists)")
        return
    with _make_progress() as progress:
        file_task = progress.add_task(name, total=None)
        _download_raw(session, name, dest, progress, file_task)


def _read_image_ids(csv_path: Path) -> list[str]:
    with open(csv_path, newline="") as f:
        return [row["image_id"] for row in csv.DictReader(f)]


def _extract_zip(zip_path: Path, dest: Path) -> None:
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
    progress: Progress,
    overall_task: TaskID,
    file_task: TaskID,
) -> None:
    if dest.exists():
        progress.advance(overall_task)
        return
    zip_dest = dest.with_suffix(".tiff.zip")
    progress.update(file_task, description=dest.name, completed=0, total=None)
    _download_raw(session, remote_path, zip_dest, progress, file_task)
    _extract_zip(zip_dest, dest)
    progress.advance(overall_task)


def _download_folder(
    session: requests.Session,
    output: Path,
    train_csv: Path,
    folder: str,
    suffix: str,
    remote_tmpl: str,
) -> list[str]:
    ids = _read_image_ids(train_csv)
    target_dir = output / folder
    target_dir.mkdir(exist_ok=True)

    pending = [i for i in ids if not (target_dir / f"{i}{suffix}").exists()]
    console.print(
        f"  [bold]{len(ids)}[/bold] files — "
        f"[green]{len(ids) - len(pending)} already exist[/green], "
        f"[cyan]{len(pending)} to download[/cyan]"
    )

    failed: list[str] = []
    with _make_progress() as progress:
        overall = progress.add_task(f"[green]{folder}", total=len(ids))
        file_task = progress.add_task("", total=None)

        for image_id in ids:
            dest = target_dir / f"{image_id}{suffix}"
            if dest.exists():
                progress.advance(overall)
                continue
            time.sleep(REQUEST_DELAY)
            try:
                _download_tiff(
                    session,
                    remote_tmpl.format(image_id=image_id),
                    dest,
                    progress,
                    overall,
                    file_task,
                )
            except Exception as e:
                console.print(f"  [red]FAILED:[/red] {dest.name} ({e})")
                failed.append(image_id)
                progress.advance(overall)

    return failed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download PANDA (prostate-cancer-grade-assessment) data from Kaggle",
    )
    parser.add_argument("--output", type=Path, default=Path("data"), metavar="DIR",
                        help="Output directory (default: data/)")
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
        console.print("[bold]Downloading CSV files...[/bold]")
        for name in CSV_FILES:
            try:
                download_csv(session, name, output)
            except Exception as e:
                console.print(f"  [red]FAILED:[/red] {name} ({e})")
                failed.append(name)

    train_csv = output / "train.csv"
    if (want_images or want_masks) and not train_csv.exists():
        console.print("train.csv not found — downloading first...")
        try:
            download_csv(session, "train.csv", output)
        except Exception as e:
            console.print(f"[red]Error:[/red] cannot download train.csv: {e}")
            sys.exit(1)

    if want_images:
        console.print("[bold]Downloading train_images/...[/bold]")
        f = _download_folder(session, output, train_csv, "train_images", ".tiff",
                             "train_images/{image_id}.tiff")
        failed.extend(f)

    if want_masks:
        console.print("[bold]Downloading train_label_masks/...[/bold]")
        f = _download_folder(session, output, train_csv, "train_label_masks", "_mask.tiff",
                             "train_label_masks/{image_id}_mask.tiff")
        failed.extend(f)

    if failed:
        console.print(f"\n[red]Failed:[/red] {', '.join(failed)}")
        sys.exit(1)
    else:
        console.print("\n[green]Done.[/green]")
