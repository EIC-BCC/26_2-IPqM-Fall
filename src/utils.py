import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

TASKS = ('flat', 'fall')


def read_metadata(path):
    metadata = pd.read_csv(path, dtype=str, keep_default_na=False).set_index('label', verify_integrity=True)
    if len(metadata) != 28 or any(not label or label != label.strip() for label in metadata.index):
        raise ValueError('Expected 28 unique, nonempty detailed labels')
    if set(metadata['fall_label']) != {'fall', 'non-fall'}:
        raise ValueError('Expected both binary fall labels')
    if set(metadata['transition_label']) != {'transition', 'non-transition'}:
        raise ValueError('Expected both binary transition labels')
    return metadata


def task_classes(metadata, task):
    if task == 'flat':
        return sorted(metadata.index)
    if task == 'fall':
        return sorted(metadata['fall_label'].unique())
    raise ValueError(f'Unknown task: {task}')


def probability_columns(classes):
    return [f'prob_{label}' for label in classes]


def prediction_values(frame, classes):
    columns = probability_columns(classes)
    if set(columns) - set(frame.columns):
        raise ValueError('Missing named probability columns')
    values = frame[columns].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    if (not np.isfinite(values).all() or (values < 0).any()
            or not np.allclose(values.sum(axis=1), 1, rtol=0, atol=1e-6)):
        raise ValueError('Invalid prediction probabilities or scores')
    extra = [c for c in frame if c.startswith('prob_') and c not in columns]
    if extra and (frame[extra].notna() & frame[extra].ne('')).any().any():
        raise ValueError('Unexpected class probabilities for task')
    return values


def window_counts(raw, size, labels):
    fractions = json.loads(raw)
    if (size <= 0 or not isinstance(fractions, dict) or not fractions
            or set(fractions) - set(labels)
            or any(not isinstance(v, (float, int)) or not math.isfinite(v) or not 0 < v <= 1 for v in fractions.values())):
        raise ValueError('Invalid window label fractions')
    counts = {k: round(v * size) for k, v in fractions.items()}
    if sum(counts.values()) != size or any(n <= 0 or abs(n / size - fractions[k]) > 0.00000051 for k, n in counts.items()):
        raise ValueError('Fractions do not represent complete integer sample counts')
    return counts


def flat_priority(label, metadata):
    return (0 if metadata.at[label, 'fall_label'] == 'fall' else
            1 if metadata.at[label, 'transition_label'] == 'transition' else 2, label)


def winner(weights, order):
    # Order breaks exact ties deterministically.
    return max(order, key=lambda label: weights.get(label, 0))


def aggregate(weights, mapping):
    grouped = Counter()
    for label, value in weights.items():
        grouped[mapping[label]] += value
    return grouped


WINDOW_KEYS = ['subject_id', 'activity', 'with_rifle', 'repetition', 'start_index', 'end_index']
WINDOW_COLUMNS = WINDOW_KEYS + ['label_fractions']


def read_windows(path):
    frame = pd.read_csv(path)
    if list(frame.columns) != WINDOW_COLUMNS:
        raise ValueError(f'{path}: expected exactly {WINDOW_COLUMNS}')
    if frame.empty or frame.isna().any().any():
        raise ValueError(f'{path}: empty windows or missing values')
    if not pd.api.types.is_bool_dtype(frame.with_rifle):
        raise ValueError(f'{path}: with_rifle must be boolean')
    for column in ('repetition', 'start_index', 'end_index'):
        if not pd.api.types.is_integer_dtype(frame[column]):
            raise ValueError(f'{path}: {column} must be integer')
    if (frame.start_index.lt(0) | frame.end_index.le(frame.start_index)).any():
        raise ValueError(f'{path}: invalid window bounds')
    if frame.duplicated(WINDOW_KEYS).any():
        raise ValueError(f'{path}: duplicate windows')
    if (frame.end_index - frame.start_index).nunique() != 1:
        raise ValueError(f'{path}: inconsistent window lengths')
    return frame


def load_targets(path):
    path = Path(path)
    frame = read_windows(path)
    metadata = read_metadata(path.parent.parent / 'metadata' / 'labels_description.csv')
    flat_order = sorted(metadata.index, key=lambda label: flat_priority(label, metadata))
    fall_map = metadata['fall_label'].to_dict()
    fall_order = task_classes(metadata, 'fall')
    flat, fall = [], []
    for raw, start, end in frame[['label_fractions', 'start_index', 'end_index']].itertuples(index=False, name=None):
        counts = window_counts(raw, end - start, metadata.index)
        flat.append(winner(counts, flat_order))
        fall.append(winner(aggregate(counts, fall_map), fall_order))
    frame['flat'] = flat
    frame['fall'] = fall
    return frame


def read_task_definitions(path):
    # The metadata defines the class universe, not the set observed in a window file.
    metadata = read_metadata(Path(path).parent.parent / 'metadata' / 'labels_description.csv')
    return {task: (task, task_classes(metadata, task)) for task in TASKS}


def semantic_mapping(metadata, properties):
    """Joint semantic classes; selected events override undefined state properties."""
    if properties == ['flat']:
        return {label: label for label in metadata.index}
    columns = [p + '_label' for p in properties]
    if not properties or len(set(properties)) != len(properties) or set(columns) - set(metadata.columns):
        raise ValueError('Choose unique semantic properties from metadata (or flat alone)')
    mapping = {}
    for label, row in metadata.iterrows():
        if 'fall' in properties and row['fall_label'] == 'fall':
            mapping[label] = 'fall'
            continue
        if 'transition' in properties and row['transition_label'] == 'transition':
            mapping[label] = 'transition'
            continue
        values = []
        for prop, column in zip(properties, columns):
            value = row[column].strip() or 'unknown'
            # Locomotion detail is not applicable to down or stationary states.
            if (prop == 'upright_moving' and value == 'unknown'
                    and {'posture', 'movement'}.issubset(properties)
                    and row['posture_label'] in ('upright', 'down')
                    and row['movement_label'] in ('moving', 'stationary')
                    and (row['posture_label'], row['movement_label']) != ('upright', 'moving')):
                continue
            values.append(value)
        mapping[label] = 'unknown' if 'unknown' in values else '|'.join(values)
    return mapping


DEVICES = ('chest', 'left', 'right')


SENSORS = ('acc', 'gyro')


TIME_STATS = ('mean', 'std', 'min', 'max', 'iqr', 'maxad', 'minad')


RAW = [f'{device}_{axis}' for device in DEVICES for axis in ('ax', 'ay', 'az', 'wx', 'wy', 'wz')]


MAG = [f'{device}_{sensor}_mag' for device in DEVICES for sensor in ('a', 'w')]


CHANNELS = RAW + MAG


def channel_spec():
    raw = [(f'{device}_{axis}', device, 'acc' if axis.startswith('a') else 'gyro', False)
           for device in DEVICES for axis in ('ax', 'ay', 'az', 'wx', 'wy', 'wz')]
    mag = [(f'{device}_{letter}_mag', device, sensor, True)
           for device in DEVICES for letter, sensor in (('a', 'acc'), ('w', 'gyro'))]
    return raw + mag


def feature_spec():
    return [(f'{name}_{stat}', device, sensor, 'time', mag)
            for stat in TIME_STATS for name, device, sensor, mag in channel_spec()]


def extract_window(window):
    w = np.asarray(window, dtype=np.float64)
    n = len(w)
    if n < 8 or w.ndim != 2 or w.shape[1] != len(CHANNELS):
        raise ValueError('Each window requires at least 8 samples and 24 channels')
    centered = w - w.mean(axis=0)
    q25, q75 = np.percentile(w, [25, 75], axis=0)
    ad = np.abs(np.diff(w, axis=0))
    by_stat = {'mean': w.mean(axis=0), 'std': np.sqrt(np.mean(centered ** 2, axis=0)), 'min': w.min(axis=0), 'max': w.max(axis=0), 'iqr': q75 - q25, 'maxad': ad.max(axis=0), 'minad': ad.min(axis=0)}
    values = np.concatenate([by_stat[name] for name in TIME_STATS]).astype(np.float32)
    if values.shape != (len(TIME_STATS) * len(CHANNELS),) or not np.isfinite(values).all():
        raise ValueError('Invalid extracted feature vector')
    return values


def load_samples(subject, parquet_dir):
    frame = pd.read_parquet(parquet_dir / f'{subject}.parquet', columns=RAW)
    raw = frame[RAW].to_numpy(dtype=np.float32)
    if not np.isfinite(raw).all():
        raise ValueError(f'{subject}: non-finite IMU samples')
    mags = []
    for i in (0, 6, 12):
        mags += [np.linalg.norm(raw[:, i:i + 3], axis=1), np.linalg.norm(raw[:, i + 3:i + 6], axis=1)]
    return np.column_stack([raw, *mags])


def extract_subject(subject, rows, parquet_dir):
    samples = load_samples(subject, parquet_dir)
    X = np.empty((len(rows), len(TIME_STATS) * len(CHANNELS)), dtype=np.float32)
    for k, (start, end) in enumerate(rows[['start_index', 'end_index']].itertuples(index=False, name=None)):
        start = int(start)
        end = int(end)
        if start < 0 or end <= start or end > len(samples):
            raise ValueError(f'{subject}: invalid window [{start}, {end})')
        X[k] = extract_window(samples[start:end])
    return X


def configure_paths(args):
    if args.hz <= 0:
        raise ValueError('hz must be positive')
    for name in ('window', 'step'):
        value = getattr(args, name) * args.hz
        if not math.isfinite(value) or value < 1 or abs(value - round(value)) > 1e-8:
            raise ValueError(f'{name}: expected a positive integer sample count')
    args.parquet_dir = args.root / f'{args.hz}hz'
    args.windows = args.parquet_dir / f'windows_{args.window:g}_{args.step:g}.csv'
    root = args.root.resolve()
    args.experiment = root.parent / 'experiments' / root.name / f'{args.hz}hz' / f'{args.window:g}_{args.step:g}'


def dataset_fingerprint(args):
    h = hashlib.sha256()
    h.update(repr((args.hz, args.window, args.step)).encode())
    files = [args.windows,
             args.root / 'metadata' / 'labels_description.csv',
             args.parquet_dir / 'recordings.csv',
             *sorted(args.parquet_dir.glob('ID*.parquet'))]
    # Include target, feature and model implementation to invalidate incompatible artifacts.
    files.append(Path(__file__))
    for path in files:
        h.update(path.name.encode())
        with path.open('rb') as file:
            for block in iter(lambda: file.read(1024 * 1024), b''):
                h.update(block)
    return h.hexdigest()


def protect_results(output, args):
    fingerprint = dataset_fingerprint(args)
    marker = output / 'dataset.sha256'
    if marker.exists():
        if marker.read_text().strip() != fingerprint:
            raise ValueError(f'{output}: dataset or implementation changed; move or delete this experiment directory before rerunning')
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError(f'{output}: existing results have no fingerprint; move or delete this experiment directory before rerunning')
        output.mkdir(parents=True, exist_ok=True)
        marker.write_text(fingerprint + '\n')


def build_model(name):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import LinearSVC
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    estimators = {
        'rf': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'linearsvc': LinearSVC(C=1.0, random_state=42, max_iter=1000),
        'knn': KNeighborsClassifier(n_neighbors=5, weights='uniform', p=2, n_jobs=-1),
    }
    return make_pipeline(StandardScaler(), estimators[name])


def subsets(names, selection):
    from itertools import combinations
    if selection == 'all':
        return [part for n in range(1, len(names)+1) for part in combinations(names, n)]
    chosen = selection.split(',')
    if len(chosen) != len(set(chosen)) or not set(chosen) <= set(names):
        raise ValueError(f'Invalid selection {selection}: choose from {names}')
    return [tuple(n for n in names if n in chosen)]


def configurations(devices, sensors, magnitude):
    modes = ('xyz', 'mag', 'both') if magnitude == 'all' else (magnitude,)
    for selected in subsets(DEVICES, devices):
        for group in subsets(SENSORS, sensors):
            for mode in modes:
                yield {d: group for d in selected}, mode


def deployment_configurations():
    for selected in subsets(DEVICES, 'all'):
        layouts = [{d: SENSORS for d in selected}]
        if 'chest' in selected:
            layouts.append({d: ('acc',) if d == 'chest' else SENSORS for d in selected})
        for layout in layouts:
            for mode in ('xyz', 'both'):
                yield layout, mode


def sensor_key(layout):
    values = list(layout.values())
    if all(v == values[0] for v in values):
        return ','.join(values[0])
    return ';'.join(f'{d}:{",".join(v)}' for d,v in layout.items())


def feature_indices(layout, magnitude):
    return [i for i, (_, d, s, _, mag) in enumerate(feature_spec())
            if s in layout.get(d, ()) and (magnitude == 'both' or mag == (magnitude == 'mag'))]


def all_features(windows, parquet_dir):
    X = np.empty((len(windows), len(TIME_STATS)*len(CHANNELS)), dtype=np.float32)
    for subject, rows in windows.groupby('subject_id', sort=False):
        X[rows.index] = extract_subject(subject, rows, parquet_dir)
        print(f'{subject}: {len(rows)} windows', flush=True)
    return X


def validated_targets(args):
    windows = load_targets(args.windows)
    if not (windows.end_index-windows.start_index).eq(round(args.hz*args.window)).all():
        raise ValueError('Unexpected window length')
    diffs = windows.sort_values(WINDOW_KEYS).groupby(WINDOW_KEYS[:4]).start_index.diff().dropna()
    if not diffs.eq(round(args.hz*args.step)).all():
        raise ValueError('Unexpected stride')
    if set(windows.subject_id) != {f'ID{i}' for i in range(1,16)}:
        raise ValueError('Expected ID1 through ID15')
    return windows


def dataset_arguments(parser):
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--hz', type=int, required=True)
    parser.add_argument('--window', type=float, required=True)
    parser.add_argument('--step', type=float, required=True)


def sensing_arguments(parser):
    parser.add_argument('--devices', default='chest,left,right')
    parser.add_argument('--sensors', default='acc,gyro')
    parser.add_argument('--magnitude', choices=('xyz','mag','both','all'), default='both')
