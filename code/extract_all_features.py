#!/usr/bin/env python3
"""
Batch Feature Extractor for PE Files

Processes all PE files in a directory using multiprocessing for speed.
Outputs a CSV file with 60 semantic features per file.

Usage:
    python extract_all_features.py [input_dir] [output_csv]

Default:
    input_dir: ./extracted
    output_csv: ./features_output.csv
"""

import os
import sys
import csv
import time
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, Any, List, Tuple
import multiprocessing

# Import our feature extractor
from semantic_feature_extractor import extract_features
from feature_categories import ALL_FEATURES


def process_single_file(filepath: str) -> Tuple[str, Dict[str, Any]]:
    """
    Process a single file and return its features.

    Args:
        filepath: Path to PE file

    Returns:
        Tuple of (filepath, features_dict)
    """
    try:
        features = extract_features(filepath)
        return (filepath, features)
    except Exception as e:
        return (filepath, {'parse_error': str(e), 'filename': os.path.basename(filepath)})


def get_pe_files(directory: str) -> List[str]:
    """
    Get all PE files (.exe, .dll, .sys) from directory.

    Args:
        directory: Directory to scan

    Returns:
        List of file paths
    """
    pe_extensions = {'.exe', '.dll', '.sys', '.scr', '.drv', '.ocx', '.cpl'}
    files = []

    dir_path = Path(directory)
    for ext in pe_extensions:
        files.extend(str(f) for f in dir_path.glob(f'*{ext}'))

    return sorted(files)


def extract_all_features(
    input_dir: str,
    output_csv: str,
    max_workers: int = None,
    show_progress: bool = True
) -> Dict[str, Any]:
    """
    Extract features from all PE files in a directory.

    Args:
        input_dir: Directory containing PE files
        output_csv: Output CSV file path
        max_workers: Number of parallel workers (default: CPU count)
        show_progress: Whether to show progress updates

    Returns:
        Statistics dictionary
    """
    # Get list of PE files
    pe_files = get_pe_files(input_dir)
    total_files = len(pe_files)

    if total_files == 0:
        print(f"No PE files found in {input_dir}")
        return {'total': 0, 'success': 0, 'failed': 0}

    print(f"Found {total_files} PE files to process")

    # Determine worker count
    if max_workers is None:
        max_workers = min(multiprocessing.cpu_count(), 8)
    print(f"Using {max_workers} parallel workers")

    # Prepare CSV headers
    headers = ['filename', 'filepath', 'filesize', 'parse_error'] + ALL_FEATURES

    # Statistics
    stats = {
        'total': total_files,
        'success': 0,
        'failed': 0,
        'non_pe': 0
    }

    start_time = time.time()

    # Open CSV for writing
    with open(output_csv, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=headers, extrasaction='ignore')
        writer.writeheader()

        # Process files in parallel
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            futures = {
                executor.submit(process_single_file, filepath): filepath
                for filepath in pe_files
            }

            completed = 0
            for future in as_completed(futures):
                filepath = futures[future]
                completed += 1

                try:
                    _, features = future.result()

                    if features.get('parse_error'):
                        if 'Not a valid PE' in str(features.get('parse_error', '')):
                            stats['non_pe'] += 1
                        else:
                            stats['failed'] += 1
                    else:
                        stats['success'] += 1

                    # Write to CSV
                    writer.writerow(features)

                except Exception as e:
                    stats['failed'] += 1
                    writer.writerow({
                        'filename': os.path.basename(filepath),
                        'filepath': filepath,
                        'parse_error': str(e)
                    })

                # Progress update
                if show_progress and completed % 50 == 0:
                    elapsed = time.time() - start_time
                    rate = completed / elapsed if elapsed > 0 else 0
                    remaining = (total_files - completed) / rate if rate > 0 else 0
                    print(f"  Progress: {completed}/{total_files} ({100*completed/total_files:.1f}%) "
                          f"- {rate:.1f} files/sec - ETA: {remaining:.0f}s")

    # Final statistics
    total_time = time.time() - start_time
    stats['time_seconds'] = total_time
    stats['files_per_second'] = total_files / total_time if total_time > 0 else 0

    return stats


def main():
    parser = argparse.ArgumentParser(
        description='Extract semantic PE features from all files in a directory'
    )
    parser.add_argument(
        'input_dir',
        nargs='?',
        default='./extracted',
        help='Directory containing PE files (default: ./extracted)'
    )
    parser.add_argument(
        'output_csv',
        nargs='?',
        default='./features_output.csv',
        help='Output CSV file (default: ./features_output.csv)'
    )
    parser.add_argument(
        '-w', '--workers',
        type=int,
        default=None,
        help='Number of parallel workers (default: CPU count)'
    )
    parser.add_argument(
        '-q', '--quiet',
        action='store_true',
        help='Suppress progress output'
    )

    args = parser.parse_args()

    # Convert to absolute paths
    script_dir = Path(__file__).parent
    input_dir = Path(args.input_dir)
    if not input_dir.is_absolute():
        input_dir = script_dir / input_dir

    output_csv = Path(args.output_csv)
    if not output_csv.is_absolute():
        output_csv = script_dir / output_csv

    print("=" * 60)
    print("Semantic PE Feature Extractor")
    print("=" * 60)
    print(f"Input directory:  {input_dir}")
    print(f"Output CSV:       {output_csv}")
    print()

    # Run extraction
    stats = extract_all_features(
        str(input_dir),
        str(output_csv),
        max_workers=args.workers,
        show_progress=not args.quiet
    )

    # Print results
    print()
    print("=" * 60)
    print("EXTRACTION COMPLETE")
    print("=" * 60)
    print(f"Total files:      {stats['total']}")
    print(f"Successfully parsed: {stats['success']}")
    print(f"Non-PE files:     {stats['non_pe']}")
    print(f"Failed:           {stats['failed']}")
    print(f"Time:             {stats['time_seconds']:.1f} seconds")
    print(f"Speed:            {stats['files_per_second']:.2f} files/second")
    print(f"\nOutput saved to:  {output_csv}")
    print(f"Features extracted: 60 semantic features per file")


if __name__ == "__main__":
    main()
