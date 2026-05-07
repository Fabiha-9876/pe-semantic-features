#!/usr/bin/env python3
"""
Benign PE Sample Downloader

Downloads known-clean Windows PE files from trusted official sources
for use as benign samples in malware vs benign classification.

Sources:
- SysInternals Suite (Microsoft) - contains many small PE tools
- Python embedded distribution (contains .exe and .dll files)
- Git for Windows portable
"""

import os
import sys
import zipfile
import urllib.request
import shutil
import ssl
from pathlib import Path


# Trusted download sources with direct URLs
DOWNLOAD_SOURCES = {
    'sysinternals': {
        'url': 'https://download.sysinternals.com/files/SysinternalsSuite.zip',
        'description': 'Microsoft SysInternals Suite (~70 PE files)',
    },
    'python_embed': {
        'url': 'https://www.python.org/ftp/python/3.12.0/python-3.12.0-embed-amd64.zip',
        'description': 'Python 3.12 embedded distribution (~15 PE files)',
    },
    'npp': {
        'url': 'https://github.com/notepad-plus-plus/notepad-plus-plus/releases/download/v8.6.2/npp.8.6.2.portable.x64.zip',
        'description': 'Notepad++ portable (~5 PE files)',
    },
    '7zip': {
        'url': 'https://www.7-zip.org/a/7z2301-x64.exe',
        'description': '7-Zip installer (1 PE file, self-extracting)',
    },
    'cmake': {
        'url': 'https://github.com/Kitware/CMake/releases/download/v3.28.1/cmake-3.28.1-windows-x86_64.zip',
        'description': 'CMake portable (~10 PE files)',
    },
}

PE_EXTENSIONS = {'.exe', '.dll', '.sys', '.scr', '.drv', '.ocx', '.cpl'}


def download_file(url, dest_path, description=''):
    """Download a file using curl (handles SSL better on macOS)."""
    print(f"  Downloading: {description or url}")

    import subprocess
    try:
        result = subprocess.run(
            ['curl', '-L', '-o', str(dest_path), '-#', '--fail', url],
            capture_output=True, text=True, timeout=300
        )
        if result.returncode == 0 and dest_path.exists() and dest_path.stat().st_size > 0:
            size_kb = dest_path.stat().st_size // 1024
            print(f"    Downloaded {size_kb}KB")
            return True
        else:
            print(f"    Failed: {result.stderr.strip()}")
            return False
    except Exception as e:
        print(f"    Failed: {e}")
        return False


def extract_pe_files(archive_path, output_dir):
    """Extract PE files from a zip archive."""
    extracted = []

    if not zipfile.is_zipfile(archive_path):
        # It might be a standalone PE file (like 7z installer)
        if archive_path.suffix.lower() in PE_EXTENSIONS:
            dest = output_dir / archive_path.name
            shutil.copy2(archive_path, dest)
            extracted.append(str(dest))
        return extracted

    try:
        with zipfile.ZipFile(archive_path, 'r') as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                ext = Path(info.filename).suffix.lower()
                if ext in PE_EXTENSIONS:
                    # Extract with flat filename to avoid nested dirs
                    basename = Path(info.filename).name
                    # Prefix to avoid name collisions
                    dest = output_dir / f"benign_{basename}"

                    with zf.open(info) as src, open(dest, 'wb') as dst:
                        dst.write(src.read())

                    extracted.append(str(dest))
    except Exception as e:
        print(f"    Extract error: {e}")

    return extracted


def download_benign_samples(output_dir, sources=None):
    """
    Download and extract benign PE samples.

    Args:
        output_dir: Directory to store benign PE files
        sources: List of source keys to use (default: all)

    Returns:
        List of extracted PE file paths
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    temp_dir = output_dir / '_temp_downloads'
    temp_dir.mkdir(exist_ok=True)

    if sources is None:
        sources = list(DOWNLOAD_SOURCES.keys())

    all_pe_files = []

    print("=" * 60)
    print("BENIGN PE SAMPLE DOWNLOADER")
    print("=" * 60)

    for source_key in sources:
        if source_key not in DOWNLOAD_SOURCES:
            print(f"Unknown source: {source_key}")
            continue

        source = DOWNLOAD_SOURCES[source_key]
        url = source['url']
        desc = source['description']

        print(f"\n[{source_key}] {desc}")

        # Download
        filename = url.split('/')[-1]
        download_path = temp_dir / filename

        if download_path.exists():
            print(f"  Already downloaded: {filename}")
        else:
            success = download_file(url, download_path, desc)
            if not success:
                continue

        # Extract PE files
        pe_files = extract_pe_files(download_path, output_dir)
        all_pe_files.extend(pe_files)
        print(f"  Extracted {len(pe_files)} PE files")

    # Cleanup temp
    shutil.rmtree(temp_dir, ignore_errors=True)

    # Summary
    print(f"\n{'=' * 60}")
    print(f"TOTAL: {len(all_pe_files)} benign PE files in {output_dir}")
    print(f"{'=' * 60}")

    return all_pe_files


def main():
    script_dir = Path(__file__).parent
    output_dir = script_dir / 'benign_samples'

    # Allow specifying sources via command line
    sources = sys.argv[1:] if len(sys.argv) > 1 else None

    pe_files = download_benign_samples(output_dir, sources)

    if pe_files:
        print(f"\nBenign samples ready at: {output_dir}")
        print(f"Next step: Run feature extraction on these samples")
    else:
        print("\nNo PE files were downloaded. Check your internet connection.")


if __name__ == "__main__":
    main()
