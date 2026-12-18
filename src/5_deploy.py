import argparse

import joblib

from utils import (TASKS, TIME_STATS, RAW, CHANNELS, dataset_arguments,
                   configure_paths, dataset_fingerprint,
                   validated_targets, read_task_definitions, deployment_configurations,
                   sensor_key, feature_indices, feature_spec, all_features, build_model)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    dataset_arguments(p)
    p.add_argument('--task', choices=(*TASKS, 'all'), required=True)
    args = p.parse_args()
    configure_paths(args)
    fingerprint = dataset_fingerprint(args)
    windows = validated_targets(args)
    definitions = read_task_definitions(args.windows)
    tasks = TASKS if args.task == 'all' else (args.task,)
    X = None
    for layout, magnitude in deployment_configurations():
        folder = args.experiment / 'models' / 'rf' / '-'.join(layout)
        if 'chest' in layout:
            folder /= '-'.join(layout['chest'])
        if magnitude == 'xyz':
            folder /= 'no_mag'
        mask = feature_indices(layout, magnitude)
        config = dict(devices=','.join(layout), sensors=sensor_key(layout),
                      magnitude='no_mag' if magnitude == 'xyz' else 'mag')
        for task in tasks:
            path = folder / f'{task}.joblib'
            model = build_model('rf')
            parameters = model.steps[-1][1].get_params()
            if path.exists():
                artifact = joblib.load(path)
                if (artifact.get('dataset_fingerprint') != fingerprint
                        or artifact.get('rf_parameters') != parameters
                        or artifact.get('configuration') != config or artifact.get('task') != task):
                    raise ValueError(f'{path}: artifact changed; delete the file to retrain')
                print(f'Skip {path}')
                continue
            y = windows[task]
            if set(y) != set(definitions[task][1]):
                raise ValueError(f'{task}: missing expected classes')
            if X is None:
                X = all_features(windows, args.parquet_dir)
            model.fit(X[:, mask], y)
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix('.tmp')
            joblib.dump(dict(model=model, task=task, classes=list(model.classes_), model_type='rf',
                             feature_indices=mask, feature_names=[feature_spec()[i][0] for i in mask],
                             raw_channels=RAW, channels=CHANNELS, time_stats=TIME_STATS,
                             configuration=config, hz=args.hz, window_samples=round(args.hz*args.window),
                             dataset_fingerprint=fingerprint, rf_parameters=parameters,
                             subjects=sorted(windows.subject_id.unique(), key=lambda s: int(s[2:])),
                             n_train=len(windows)), temp)
            temp.replace(path)
            print(f'Saved {path}', flush=True)


if __name__ == '__main__':
    main()
