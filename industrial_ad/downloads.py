"""Verified HTTPS downloads, including Python.org installations on macOS."""

from pathlib import Path
import os
import shutil
import ssl
import urllib.request


def ssl_context():
    for ca in ["/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt"]:
        if Path(ca).is_file():
            return ssl.create_default_context(cafile=ca)
    return ssl.create_default_context()


def download(url, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    temporary = destination.with_suffix(f".{os.getpid()}.part")
    try:
        with urllib.request.urlopen(
            url, context=ssl_context(), timeout=120
        ) as response:
            with open(temporary, "wb") as output:
                shutil.copyfileobj(response, output, length=1024 * 1024)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
