import re
import tempfile
import urllib.parse
import zipfile
from collections import deque
from pathlib import Path

import httpx
from bs4 import BeautifulSoup


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORPUS_ROOT = PROJECT_ROOT / "data" / "corpus"
PYTHON_DOWNLOAD_PAGE = "https://docs.python.org/3/download.html"
POSTGRES_ROOT = "https://www.postgresql.org/docs/18/"


def download_python_docs() -> str:
    destination = CORPUS_ROOT / "python"
    destination.mkdir(parents=True, exist_ok=True)

    with httpx.Client(follow_redirects=True, timeout=60) as client:
        download_page = client.get(PYTHON_DOWNLOAD_PAGE)
        download_page.raise_for_status()
        soup = BeautifulSoup(download_page.text, "html.parser")

        archive_link = next(
            (
                link["href"]
                for link in soup.select('a[href$="-docs-html.zip"]')
                if "archives/" in link["href"]
            ),
            None,
        )
        if archive_link is None:
            raise RuntimeError("Could not find the Python HTML documentation archive.")

        archive_url = urllib.parse.urljoin(PYTHON_DOWNLOAD_PAGE, archive_link)
        version_match = re.search(r"python-(\d+\.\d+)-docs-html\.zip", archive_link)
        version = version_match.group(1) if version_match else "3"

        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as temp_file:
            response = client.get(archive_url)
            response.raise_for_status()
            temp_file.write(response.content)
            temp_path = Path(temp_file.name)

    try:
        with zipfile.ZipFile(temp_path) as archive:
            archive.extractall(destination)
    finally:
        temp_path.unlink(missing_ok=True)

    return version


def download_postgresql_docs() -> str:
    destination = CORPUS_ROOT / "postgresql"
    destination.mkdir(parents=True, exist_ok=True)

    queue = deque([POSTGRES_ROOT])
    visited: set[str] = set()

    with httpx.Client(follow_redirects=True, timeout=60) as client:
        while queue:
            url = queue.popleft()
            parsed = urllib.parse.urlsplit(url)
            url = urllib.parse.urlunsplit(
                (parsed.scheme, parsed.netloc, parsed.path, "", "")
            )
            if url in visited:
                continue
            visited.add(url)

            response = client.get(url)
            if response.status_code != 200:
                continue
            content_type = response.headers.get("content-type", "")
            if "text/html" not in content_type:
                continue

            relative_path = urllib.parse.urlsplit(url).path.removeprefix("/docs/18/")
            if not relative_path:
                relative_path = "index.html"
            if not relative_path.endswith(".html"):
                continue

            output_path = destination / Path(relative_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(response.content)

            soup = BeautifulSoup(response.text, "html.parser")
            for link in soup.select("a[href]"):
                href = urllib.parse.urlsplit(link["href"])
                if href.scheme or href.netloc:
                    continue
                absolute_url = urllib.parse.urljoin(url, urllib.parse.urlunsplit(href))
                if not absolute_url.startswith(POSTGRES_ROOT):
                    continue
                if urllib.parse.urlsplit(absolute_url).path.endswith(".html"):
                    queue.append(absolute_url)

    return "18"


def main() -> None:
    python_version = download_python_docs()
    postgresql_version = download_postgresql_docs()
    print(
        f"Downloaded Python {python_version} and "
        f"PostgreSQL {postgresql_version} HTML corpora."
    )


if __name__ == "__main__":
    main()
