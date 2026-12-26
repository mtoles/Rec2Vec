"""Cache versioned source PDFs and extracted full text for UDA-CSPaper."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import re
import subprocess
import threading
import time
import urllib.request

from utils.synthetic_attribute_protocol import digest, read, write


def source_url(name, drive_files):
    if name in drive_files:
        return ('https://drive.usercontent.google.com/download?id=' + drive_files[name]['id']
                + '&export=download&authuser=0&confirm=t')
    arxiv = re.match(r'^(\d{4}\.\d{4,5}v\d+)_', name)
    return 'https://arxiv.org/pdf/' + arxiv[1] if arxiv else None


def fetch(annotations, drive_listing, output):
    with annotations.open(newline='', encoding='utf-8-sig') as handle:
        rows = list(csv.DictReader(handle))
    drive_files = read(drive_listing)
    pdfs, texts = output / 'cspaper-pdf', output / 'cspaper-text'
    pdfs.mkdir(parents=True, exist_ok=True)
    texts.mkdir(exist_ok=True)
    manifest_path = output / 'cspaper_source_manifest.json'
    previous = ({row['name']: row for row in read(manifest_path)['documents']}
                if manifest_path.exists() else {})
    records, unresolved = [], []
    rate_lock, records_lock = threading.Lock(), threading.Lock()
    last_request = [0.]

    def download(row):
        name = row['pdf_filename']
        url = source_url(name, drive_files)
        if url is None:
            with records_lock:
                unresolved.append(name)
            return
        pdf, text = pdfs / name, texts / (name + '.txt')
        if not pdf.exists():
            if 'arxiv.org' in url:
                with rate_lock:
                    time.sleep(max(0, 3 - (time.monotonic() - last_request[0])))
                    last_request[0] = time.monotonic()
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Rec2Vec dataset research'}),
                                        timeout=120) as response:
                body = response.read()
            if not body.startswith(b'%PDF'):
                raise ValueError(f'Source is not a PDF: {name}')
            temporary = pdf.with_suffix('.part')
            temporary.write_bytes(body)
            temporary.rename(pdf)
        if not text.exists():
            subprocess.run(['pdftotext', '-layout', '-enc', 'UTF-8', str(pdf), str(text)], check=True)
        if not text.read_text().strip():
            raise ValueError(f'Empty extracted paper text: {name}')
        record = {'name': name, 'url': url, 'pdf_sha256': digest(pdf), 'text_sha256': digest(text)}
        if name in previous and any(record[key] != previous[name][key] for key in ('pdf_sha256', 'text_sha256')):
            raise ValueError(f'Cached paper source changed: {name}')
        with records_lock:
            records.append(record)
            print(f'Source verified: {len(records)}: {name}', flush=True)

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(download, rows))
    write(manifest_path, {'documents': sorted(records, key=lambda row: row['name']),
                         'unresolved': sorted(unresolved), 'annotations_sha256': digest(annotations),
                         'drive_listing_sha256': digest(drive_listing), 'code_sha256': digest(__file__),
                         'extraction': 'pdftotext -layout -enc UTF-8; no summaries or annotation text substituted.'})
    print(f'Full texts ready: {len(records)}; source PDFs unresolved: {len(unresolved)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--drive-listing', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    fetch(args.annotations, args.drive_listing, args.output)


if __name__ == '__main__':
    main()
