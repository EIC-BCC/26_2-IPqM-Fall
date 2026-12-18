import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

KEYS = ['subject_id', 'activity', 'with_rifle', 'repetition']
BOUNDS = ['start_index', 'end_index']
COLUMNS = KEYS + BOUNDS + ['label_fractions']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--hz', type=int, required=True)
    parser.add_argument('--window', type=float, required=True)
    parser.add_argument('--step', type=float, required=True)
    args = parser.parse_args()

    if not (args.hz > 0 and 0 < args.window < float('inf') and 0 < args.step < float('inf')):
        parser.error('hz, window and step must be finite and positive')
    size, stride = round(args.hz * args.window), round(args.hz * args.step)
    if size < 1 or stride < 1 or abs(size / args.hz - args.window) > 1e-9 or abs(stride / args.hz - args.step) > 1e-9:
        parser.error('Window and step must correspond to integer sample counts')

    directory = args.root / f'{args.hz}hz'
    recordings = pd.read_csv(directory / 'recordings.csv').set_index(KEYS, verify_integrity=True)
    annotations = pd.read_csv(directory / 'recordings_annotated.csv')
    labels = set(pd.read_csv(args.root / 'metadata/labels_description.csv')['label'])
    output = directory / f'windows_{args.window:g}_{args.step:g}.csv'

    if unknown := set(annotations['label']) - labels:
        raise ValueError(f'Unknown annotation labels: {unknown}')
    if annotations[KEYS + BOUNDS].isna().any().any() or recordings[BOUNDS].isna().any().any():
        raise ValueError('Missing recording identifiers or indices')
    for frame in (recordings, annotations):
        if not all(pd.api.types.is_integer_dtype(frame[c]) for c in BOUNDS):
            raise ValueError('Indices must be integers')
        if ((frame.start_index < 0) | (frame.end_index <= frame.start_index)).any():
            raise ValueError('Invalid recording or segment bounds')

    groups = annotations.groupby(KEYS, sort=True)
    if set(groups.groups) != set(recordings.index):
        raise ValueError('Recording identifiers do not match annotations')

    windows = []
    for key, group in groups:
        segments = list(group.sort_values('start_index')[BOUNDS + ['label']].itertuples(index=False, name=None))
        first, last = recordings.loc[key, BOUNDS]
        if (segments[0][0] != first or segments[-1][1] != last or
                any(a[1] != b[0] for a, b in zip(segments, segments[1:]))):
            raise ValueError(f'{key}: annotation gaps, overlaps or incorrect recording bounds')

        for start in range(first, last - size + 1, stride):
            end = start + size
            counts = Counter()
            for left, right, label in segments:
                overlap = min(end, right) - max(start, left)
                if overlap > 0:
                    counts[label] += overlap
            fractions = {label: round(count / size, 6) for label, count in sorted(counts.items())}
            windows.append((*key, start, end, json.dumps(fractions, separators=(',', ':'))))

    pd.DataFrame(windows, columns=COLUMNS).to_csv(output, index=False)
    print(f'{len(windows):,} windows from {len(recordings):,} recordings -> {output}')


if __name__ == '__main__':
    main()
