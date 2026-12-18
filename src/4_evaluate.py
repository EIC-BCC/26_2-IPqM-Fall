import argparse

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from utils import (
    configure_paths,
    dataset_arguments,
    dataset_fingerprint,
    task_classes,
    prediction_values,
    aggregate,
    flat_priority,
    read_metadata,
    read_windows,
    semantic_mapping,
    window_counts,
    winner,
)

KEYS = ['test_id', 'activity', 'with_rifle', 'repetition', 'start_index', 'end_index']
CONFIG = ['devices', 'sensors', 'magnitude']


def normalize_keys(frame):
    frame = frame.copy()
    for key in KEYS:
        frame[key] = frame[key].astype(str)
    if not frame.with_rifle.isin(['True', 'False']).all():
        raise ValueError('Invalid with_rifle flag')
    for key in ('repetition', 'start_index', 'end_index'):
        if not frame[key].str.fullmatch(r'[0-9]+').all():
            raise ValueError(f'Invalid integer identifier: {key}')
    return frame


def metrics(truth, pred, classes):
    p, r, f, support = precision_recall_fscore_support(
        truth, pred, labels=classes, zero_division=0)
    present = support > 0
    summary = dict(n_windows=len(truth), accuracy=accuracy_score(truth, pred),
                   precision_macro=p[present].mean(), recall_macro=r[present].mean(),
                   f1_macro=f[present].mean())
    detail = [dict(label=c, precision=a, recall=b, f1=d, support=int(n))
              for c, a, b, d, n in zip(classes, p, r, f, support)]
    return summary, detail


def main():
    p = argparse.ArgumentParser(description=__doc__)
    dataset_arguments(p)
    p.add_argument('--target', required=True, help='flat or comma-separated metadata properties')
    args = p.parse_args()
    configure_paths(args)
    properties = [x.strip() for x in args.target.split(',')]
    result_root = args.experiment / 'predictions'
    paths = sorted(path for model in ('rf', 'linearsvc', 'knn')
                   for path in (result_root / model).glob('*/*/*/*.csv'))
    marker = result_root / 'dataset.sha256'
    if not marker.is_file() or marker.read_text().strip() != dataset_fingerprint(args):
        raise ValueError('Results do not match the selected dataset/configuration fingerprint')
    if not paths:
        raise ValueError('No test prediction CSV files found')
    metadata = read_metadata(args.root / 'metadata' / 'labels_description.csv')
    mapping = semantic_mapping(metadata, properties)
    classes = sorted(set(mapping.values()))
    if properties == ['flat']:
        classes = task_classes(metadata, 'flat')
        reference_order = sorted(classes, key=lambda c: flat_priority(c, metadata))
    elif properties == ['fall']:
        classes = reference_order = task_classes(metadata, 'fall')
    else:
        reference_order = sorted(classes, key=lambda c: (c != 'fall', c != 'transition', c))
    windows = normalize_keys(read_windows(args.windows).rename(columns={'subject_id': 'test_id'}))
    truth = []
    for raw, start, end in windows[['label_fractions', 'start_index', 'end_index']].itertuples(index=False, name=None):
        counts = window_counts(raw, int(end) - int(start), metadata.index)
        truth.append(winner(aggregate(counts, mapping), reference_order))
    windows['true_label'] = truth
    reference = windows[KEYS + ['true_label']]
    inventory = None
    if properties == ['fall']:
        # Recording truth comes from the acquisition sequence, not majority-window labels.
        raw_inventory = pd.read_csv(args.parquet_dir / 'recordings.csv').rename(columns={'subject_id': 'test_id'})
        raw_inventory = normalize_keys(raw_inventory)
        if raw_inventory.duplicated(KEYS[:4]).any():
            raise ValueError('Duplicate recording identifiers')
        fall_labels = set(metadata.index[metadata.fall_label.eq('fall')])
        raw_inventory['true_fall'] = raw_inventory.label.map(lambda label: bool(set(label.split('_')) & fall_labels))
        inventory = raw_inventory.set_index(KEYS[:4])['true_fall']
    summaries, folds, details, matrices, recording = [], [], [], [], []
    for path in paths:
        results = normalize_keys(pd.read_csv(path, dtype=str, keep_default_na=False))
        if results.duplicated(KEYS + CONFIG + ['task']).any():
            raise ValueError(f'{path}: duplicate prediction keys')
        results = results.merge(reference, on=KEYS, how='left', validate='many_to_one')
        if results.true_label.isna().any():
            raise ValueError(f'{path}: predictions outside reference windows')
        for source in ('flat', 'fall'):
            if source not in set(results.task) or (source == 'fall' and properties != ['fall']):
                continue
            source_classes = task_classes(metadata, source)
            source_map = mapping if source == 'flat' else {c: c for c in source_classes}
            for config, group in results[results.task.eq(source)].groupby(CONFIG, sort=True):
                if len(group) != len(reference) or group.duplicated(KEYS).any():
                    raise ValueError(f'{path}/{source}/{config}: incomplete LOSO predictions')
                vectors = prediction_values(group, source_classes)
                group = group.copy()
                group['pred_label'] = [winner(aggregate(dict(zip(source_classes, v)), source_map), classes) for v in vectors]
                group = group[group.true_label.ne('unknown')]
                if group.empty:
                    continue
                tag = dict(model=path.relative_to(result_root).parts[0], source=source, target=args.target, **dict(zip(CONFIG, config)))
                summary, detail = metrics(group.true_label, group.pred_label, classes)
                summaries.append(dict(tag, scope='pooled', **summary))
                details.extend(dict(tag, **r) for r in detail)
                cm = confusion_matrix(group.true_label, group.pred_label, labels=classes)
                matrices.extend(dict(tag, true_label=a, pred_label=b, count=int(cm[i, j]))
                                for i, a in enumerate(classes) for j, b in enumerate(classes))
                current = []
                for sid, fold in group.groupby('test_id'):
                    summary, _ = metrics(fold.true_label, fold.pred_label, classes)
                    current.append(summary)
                    folds.append(dict(tag, test_id=sid, **summary))
                f = pd.DataFrame(current)
                summaries.append(dict(tag, scope='LOSO_mean', n_windows=len(group), n_folds=len(f),
                                      **{k: f[k].mean() for k in ('accuracy','precision_macro','recall_macro','f1_macro')},
                                      **{k+'_std': f[k].std(ddof=0) for k in ('accuracy','precision_macro','recall_macro','f1_macro')}))
                if properties == ['fall']:
                    group['pred_fall'] = group.pred_label.eq('fall')
                    detected = group.groupby(KEYS[:4]).pred_fall.any()
                    if not detected.index.isin(inventory.index).all():
                        raise ValueError('Predicted recordings absent from inventory')
                    a, b = inventory, detected.reindex(inventory.index, fill_value=False)
                    recording.append(dict(tag, recordings=len(inventory), recordings_without_windows=int((~inventory.index.isin(detected.index)).sum()), tp=int((a & b).sum()), tn=int((~a & ~b).sum()),
                                          fp=int((~a & b).sum()), fn=int((a & ~b).sum())))
    if not summaries:
        raise ValueError('No compatible complete predictions found')
    output = args.experiment / 'evaluation' / '_'.join(properties)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in [('summary', summaries), ('folds', folds), ('classes', details), ('confusion', matrices), ('recordings', recording)]:
        if rows:
            pd.DataFrame(rows).to_csv(output / f'{name}.csv', index=False)
    print(pd.DataFrame(summaries).to_string(index=False))
    print(f'Saved evaluation: {output}')


if __name__ == '__main__':
    main()
