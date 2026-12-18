import argparse

import numpy as np
import pandas as pd

from utils import (TASKS, WINDOW_KEYS, dataset_arguments, sensing_arguments,
                   configure_paths, protect_results, validated_targets,
                   read_task_definitions, configurations, sensor_key,
                   feature_indices, all_features, build_model, prediction_values)

KEYS = ['test_id', *WINDOW_KEYS[1:]]


def scores(model, X, name):
    if name != 'linearsvc':
        return model.predict_proba(X)
    decision = np.asarray(model.decision_function(X), dtype=float)
    if decision.ndim == 1:
        decision = np.column_stack((-decision, decision))
    weights = np.exp(decision - decision.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    dataset_arguments(p)
    sensing_arguments(p)
    p.add_argument('--model', choices=('rf','linearsvc','knn','all'), required=True)
    p.add_argument('--task', choices=(*TASKS,'all'), required=True)
    args = p.parse_args()
    configure_paths(args)
    output = args.experiment / 'predictions'
    protect_results(output, args)
    windows = validated_targets(args)
    definitions = read_task_definitions(args.windows)
    reference = windows[WINDOW_KEYS].rename(columns={'subject_id':'test_id'})
    subjects = sorted(windows.subject_id.unique(), key=lambda s: int(s[2:]))
    tasks = TASKS if args.task == 'all' else (args.task,)
    X = None
    models = ('rf', 'linearsvc', 'knn') if args.model == 'all' else (args.model,)
    for model_name in models:
        for layout, magnitude in configurations(args.devices, args.sensors, args.magnitude):
            devices, sensors = ','.join(layout), sensor_key(layout)
            folder = output / model_name
            sensor_folder = sensors.replace(',','-')
            mask = feature_indices(layout, magnitude)
            for task in tasks:
                path = folder / task / devices.replace(',','-') / sensor_folder / f'{magnitude}.csv'
                classes = definitions[task][1]
                if path.exists():
                    saved = pd.read_csv(path)
                    expected = reference.assign(task=task, devices=devices, sensors=sensors, magnitude=magnitude)
                    if (len(saved) != len(expected) or saved.duplicated(KEYS).any()
                            or len(saved.merge(expected, on=list(expected.columns))) != len(expected)):
                        raise ValueError(f'{path}: incomplete or invalid predictions; delete the file to retrain')
                    prediction_values(saved, classes)
                    print(f'Skip {path}', flush=True)
                    continue
                if X is None:
                    X = all_features(windows, args.parquet_dir)
                features = X[:, mask]
                y = windows[task].to_numpy()
                frames = []
                for subject in subjects:
                    test = windows.subject_id.eq(subject).to_numpy()
                    train = ~test
                    if set(y[train]) != set(classes):
                        raise ValueError(f'{subject}/{task}: training fold lacks expected classes')
                    model = build_model(model_name)
                    model.fit(features[train], y[train])
                    result = reference.loc[test].copy()
                    result['task'] = task
                    result['devices'] = devices
                    result['sensors'] = sensors
                    result['magnitude'] = magnitude
                    for label, values in zip(model.classes_, scores(model, features[test], model_name).T):
                        result[f'prob_{label}'] = values
                    frames.append(result)
                    print(f'{model_name}/{task}/{devices}/{sensors}/{magnitude}: {subject}', flush=True)
                path.parent.mkdir(parents=True, exist_ok=True)
                temp = path.with_suffix('.tmp')
                pd.concat(frames, ignore_index=True).to_csv(temp, index=False)
                temp.replace(path)
                print(f'Saved {path}', flush=True)


if __name__ == '__main__':
    main()
