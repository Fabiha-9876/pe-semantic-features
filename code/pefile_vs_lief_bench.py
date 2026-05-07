#!/usr/bin/env python3
"""
Re-benchmark pefile (2024.8.26) vs LIEF (0.17.3) on current versions.

R1 flagged that the paper's claim of ~100x LIEF speedup over pefile cites
old numbers (Shafiq 2009 reported ~4 s/file for pefile). pefile has been
actively maintained for 15 years; modern versions are much faster on
modern hardware.

We measure end-to-end feature extraction throughput on the SAME 1,428
PE files used elsewhere in the paper, computing a comparable per-file
feature dictionary in each library so the work performed is similar.

Outputs:
  Output/pefile_vs_lief_benchmark.json
"""

import json
import time
from pathlib import Path

import lief
import pefile


REPO = Path(__file__).resolve().parent.parent
EXTRACTED = REPO / 'extracted'
BENIGN = REPO / 'Codes' / 'benign_samples'
OUT = REPO / 'Output'


def list_files(limit=None):
    files = []
    for d in [EXTRACTED, BENIGN]:
        if d.exists():
            for p in sorted(d.glob('*')):
                if p.is_file() and p.stat().st_size > 0:
                    files.append(p)
    if limit:
        files = files[:limit]
    return files


def extract_pefile(path):
    """Match the rough work done in our LIEF pipeline:
    parse, read header fields, sections, imports, checksum-equivalent."""
    pe = pefile.PE(str(path), fast_load=False)
    feats = {
        'machine': pe.FILE_HEADER.Machine,
        'sections': pe.FILE_HEADER.NumberOfSections,
        'timestamp': pe.FILE_HEADER.TimeDateStamp,
        'characteristics': pe.FILE_HEADER.Characteristics,
        'subsystem': pe.OPTIONAL_HEADER.Subsystem,
        'image_base': pe.OPTIONAL_HEADER.ImageBase,
        'entry_point': pe.OPTIONAL_HEADER.AddressOfEntryPoint,
        'size_of_image': pe.OPTIONAL_HEADER.SizeOfImage,
        'size_of_code': pe.OPTIONAL_HEADER.SizeOfCode,
        'dll_chars': pe.OPTIONAL_HEADER.DllCharacteristics,
        'checksum': pe.OPTIONAL_HEADER.CheckSum,
        'computed_checksum': pe.generate_checksum(),
        'section_names': [s.Name.rstrip(b'\x00').decode('latin-1', errors='replace') for s in pe.sections],
        'section_entropies': [s.get_entropy() for s in pe.sections],
    }
    if hasattr(pe, 'DIRECTORY_ENTRY_IMPORT'):
        imports = []
        for entry in pe.DIRECTORY_ENTRY_IMPORT:
            for imp in entry.imports:
                if imp.name:
                    imports.append(imp.name.decode('latin-1', errors='replace'))
        feats['num_imports'] = len(imports)
        feats['num_dlls'] = len(pe.DIRECTORY_ENTRY_IMPORT)
    else:
        feats['num_imports'] = 0
        feats['num_dlls'] = 0
    pe.close()
    return feats


def extract_lief(path):
    pe = lief.PE.parse(str(path))
    if pe is None:
        raise RuntimeError("LIEF parse failed")
    feats = {
        'machine': int(pe.header.machine),
        'sections': pe.header.numberof_sections,
        'timestamp': pe.header.time_date_stamps,
        'characteristics': int(pe.header.characteristics),
        'subsystem': int(pe.optional_header.subsystem),
        'image_base': pe.optional_header.imagebase,
        'entry_point': pe.optional_header.addressof_entrypoint,
        'size_of_image': pe.optional_header.sizeof_image,
        'size_of_code': pe.optional_header.sizeof_code,
        'dll_chars': int(pe.optional_header.dll_characteristics),
        'checksum': pe.optional_header.checksum,
        'computed_checksum': pe.compute_checksum(),
        'section_names': [s.name for s in pe.sections],
        'section_entropies': [s.entropy for s in pe.sections],
        'num_imports': sum(len(lib.entries) for lib in pe.imports),
        'num_dlls': len(pe.imports),
    }
    return feats


def time_extractor(extractor, files, label):
    n_ok, n_err, total_t = 0, 0, 0.0
    for p in files:
        try:
            t0 = time.perf_counter()
            extractor(p)
            total_t += time.perf_counter() - t0
            n_ok += 1
        except Exception:
            n_err += 1
    avg_s = total_t / max(1, n_ok)
    fps = n_ok / total_t if total_t > 0 else 0.0
    print(f'{label:>8}: ok={n_ok} err={n_err} total={total_t:.2f}s '
          f'avg={avg_s*1000:.1f}ms/file  throughput={fps:.2f} files/sec')
    return {
        'label': label,
        'ok': n_ok,
        'err': n_err,
        'total_seconds': total_t,
        'avg_ms_per_file': avg_s * 1000,
        'throughput_fps': fps,
    }


def main():
    files = list_files()
    print(f'Files: {len(files)}')
    print(f'pefile version: {pefile.__version__}')
    print(f'lief version:   {lief.__version__}')
    print()

    # Warm-up small batch (caches, JIT)
    print('--- warm-up (50 files each) ---')
    time_extractor(extract_pefile, files[:50], 'pefile')
    time_extractor(extract_lief, files[:50], 'lief')

    print()
    print(f'--- full benchmark on {len(files)} files (single-threaded) ---')
    pe_res = time_extractor(extract_pefile, files, 'pefile')
    lf_res = time_extractor(extract_lief, files, 'lief')

    speedup = pe_res['avg_ms_per_file'] / lf_res['avg_ms_per_file'] \
        if lf_res['avg_ms_per_file'] > 0 else float('inf')
    print()
    print(f'LIEF speedup over pefile (single-threaded): {speedup:.2f}x')

    out = {
        'n_files': len(files),
        'pefile_version': pefile.__version__,
        'lief_version': lief.__version__,
        'pefile': pe_res,
        'lief': lf_res,
        'lief_speedup_over_pefile': speedup,
    }
    OUT.mkdir(exist_ok=True)
    with open(OUT / 'pefile_vs_lief_benchmark.json', 'w') as fh:
        json.dump(out, fh, indent=2)
    print(f'Wrote {OUT / "pefile_vs_lief_benchmark.json"}')


if __name__ == '__main__':
    main()
