import argparse
import csv
import json
import sys
import time
import threading
import zipfile
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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

# ダウンロードスレッドから HTTP サーバーへ共有する進捗状態
_state: dict = {}
_state_lock = threading.Lock()

_HTML = """\
<!doctype html><html><head><meta charset="utf-8">
<title>panda-downloader</title>
<style>
  body { font-family: monospace; background: #111; color: #eee; padding: 2em; }
  h1 { color: #7cf; }
  .bar-wrap { background: #333; border-radius: 4px; height: 18px; margin: 4px 0 12px; }
  .bar { background: #4c8; height: 18px; border-radius: 4px; transition: width 0.5s; }
  .info { color: #aaa; font-size: 0.9em; }
  .file { color: #fc8; }
  .done { color: #4c8; }
  .wait { color: #fa4; }
</style></head><body>
<h1>panda-downloader</h1>
<div id="root">Loading...</div>
<script>
function fmt(b) {
  if (b == null) return '?';
  if (b < 1e3) return b + ' B';
  if (b < 1e6) return (b/1e3).toFixed(1) + ' KB';
  if (b < 1e9) return (b/1e6).toFixed(1) + ' MB';
  return (b/1e9).toFixed(2) + ' GB';
}
function pct(a, b) { return b ? Math.min(100, (a/b*100)).toFixed(1) : 0; }
async function refresh() {
  try {
    const r = await fetch('/state.json');
    const s = await r.json();
    let html = '';
    for (const [name, t] of Object.entries(s.tasks || {})) {
      const p = pct(t.completed, t.total);
      const cls = t.completed >= t.total && t.total > 0 ? 'done' : 'info';
      html += `<h3>${name}</h3>`;
      html += `<div class="bar-wrap"><div class="bar" style="width:${p}%"></div></div>`;
      html += `<div class="${cls}">${t.completed_fmt} / ${t.total_fmt}  (${p}%)</div>`;
    }
    if (s.current_file) html += `<p class="file">▶ ${s.current_file}</p>`;
    if (s.sleeping_until) html += `<p class="wait">⏳ quota reset at ${s.sleeping_until}</p>`;
    if (s.done) html += `<p class="done">✓ Done</p>`;
    document.getElementById('root').innerHTML = html || 'Starting...';
  } catch(e) { document.getElementById('root').innerHTML = 'Connecting...'; }
}
refresh();
setInterval(refresh, 1000);
</script></body></html>
"""


def _update_state(**kwargs: object) -> None:
    with _state_lock:
        _state.update(kwargs)


def _update_task(name: str, completed: int, total: int | None) -> None:
    with _state_lock:
        tasks = _state.setdefault("tasks", {})
        tasks[name] = {
            "completed": completed,
            "total": total or 0,
            "completed_fmt": _fmt_bytes(completed),
            "total_fmt": _fmt_bytes(total or 0),
        }


def _fmt_bytes(b: int) -> str:
    if b < 1e3: return f"{b} B"
    if b < 1e6: return f"{b/1e3:.1f} KB"
    if b < 1e9: return f"{b/1e6:.1f} MB"
    return f"{b/1e9:.2f} GB"


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/state.json":
            with _state_lock:
                body = json.dumps(_state).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)
        else:
            body = _HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

    def log_message(self, *_) -> None:
        pass  # アクセスログを抑制


def _start_server(port: int) -> None:
    server = ThreadingHTTPServer(("", port), _Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    console.print(f"[dim]Progress dashboard: http://localhost:{port}[/dim]")
    console.print(f"[dim]  SSH port forward: ssh -L {port}:localhost:{port} <host>[/dim]")


class _BearerAuth(requests.auth.AuthBase):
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
REQUEST_DELAY = 0.5
TIMEOUT = (30, 120)

CSV_FILES = ["sample_submission.csv", "test.csv", "train.csv"]


def build_session() -> requests.Session:
    session = requests.Session()
    session.headers["User-Agent"] = "python-kaggle/1.6.17"
    if ACCESS_TOKEN.exists():
        session.auth = _BearerAuth(ACCESS_TOKEN.read_text().strip())
        return session
    if KAGGLE_JSON.exists():
        creds = json.loads(KAGGLE_JSON.read_text())
        session.auth = (creds["username"], creds["key"])
        return session
    console.print("[red]Error:[/red] credentials not found.")
    console.print(f"  Option 1: echo <token> > {ACCESS_TOKEN} && chmod 600 {ACCESS_TOKEN}")
    console.print(f"  Option 2: place kaggle.json at {KAGGLE_JSON}")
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
                console.print(f"\n[red]Error:[/red] Access denied.\n  {COMPETITION_PAGE}")
                sys.exit(1)
            if resp.status_code == 429:
                retry_after = int(resp.headers.get("Retry-After", 60))
                resume_at = datetime.now() + timedelta(seconds=retry_after)
                resume_str = resume_at.strftime("%Y-%m-%d %H:%M:%S")
                console.print(
                    f"\n[yellow]429 quota exceeded.[/yellow] Sleeping {retry_after}s"
                    f" until [cyan]{resume_str}[/cyan] ..."
                )
                _update_state(sleeping_until=resume_str)
                time.sleep(retry_after)
                _update_state(sleeping_until=None)
                attempt -= 1
                continue
            if resp.status_code == 416:
                content_range = resp.headers.get("Content-Range", "")
                total_str = content_range.rsplit("/", 1)[-1]
                if total_str.isdigit() and int(total_str) == offset:
                    progress.update(file_task, completed=offset, total=offset)
                    return
                console.print(
                    f"  [yellow]416:[/yellow] local ({offset} B) unsatisfiable,"
                    f" discarding and restarting {dest.name}"
                )
                dest.unlink()
                continue
            resp.raise_for_status()

            actual_remote = _remote_size(resp, offset)
            if resp.status_code != 206:
                offset = 0

            progress.update(file_task, completed=offset, total=actual_remote)
            _update_task(dest.name, offset, actual_remote)
            with open(dest, "ab" if offset else "wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    f.write(chunk)
                    progress.update(file_task, advance=len(chunk))
                    _update_task(dest.name, (dest.stat().st_size), actual_remote)

        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as e:
            last_error = str(e)
            console.print(f"  [yellow]retry {attempt}/{MAX_RETRIES}:[/yellow] {e}")
            continue

        size = dest.stat().st_size
        if actual_remote is None:
            console.print(f"  [yellow]WARNING:[/yellow] remote size unknown ({dest.name})")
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


# Kaggle はファイルによって zip でラップせず生 TIFF を返すことがある。
# magic bytes で判定して分岐する。
_ZIP_MAGIC = b"PK\x03\x04"
_TIFF_MAGICS = (b"II", b"MM")


def _finalize_tiff(tmp: Path, dest: Path) -> None:
    with open(tmp, "rb") as f:
        magic = f.read(4)
    if magic.startswith(_ZIP_MAGIC):
        _extract_zip(tmp, dest)
        return
    if magic[:2] in _TIFF_MAGICS:
        tmp.rename(dest)
        return
    raise DownloadError(f"unknown file type (magic={magic.hex()})")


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
    tmp = dest.with_suffix(".tiff.zip")
    progress.update(file_task, description=dest.name, completed=0, total=None)
    _update_state(current_file=dest.name)
    _download_raw(session, remote_path, tmp, progress, file_task)
    _finalize_tiff(tmp, dest)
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
        _update_task(folder, len(ids) - len(pending), len(ids))

        for image_id in ids:
            dest = target_dir / f"{image_id}{suffix}"
            if dest.exists():
                progress.advance(overall)
                continue
            time.sleep(REQUEST_DELAY)
            try:
                _download_tiff(session, remote_tmpl.format(image_id=image_id),
                               dest, progress, overall, file_task)
                ov = progress.tasks[overall]
                _update_task(folder, int(ov.completed), ov.total)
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
    parser.add_argument("--port", type=int, default=None, metavar="PORT",
                        help="Enable browser progress dashboard on this port (e.g. 8765)")
    args = parser.parse_args()

    any_specified = args.images or args.masks or args.csvs
    want_images = not any_specified or args.images
    want_masks = not any_specified or args.masks
    want_csvs = not any_specified or args.csvs

    output: Path = args.output
    if not output.is_dir():
        output.mkdir(parents=True, exist_ok=True)

    if args.port:
        _start_server(args.port)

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

    _update_state(done=True, current_file=None)

    if failed:
        console.print(f"\n[red]Failed:[/red] {', '.join(failed)}")
        sys.exit(1)
    else:
        console.print("\n[green]Done.[/green]")
