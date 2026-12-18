import argparse
import struct
import shutil
import joblib
from pathlib import Path
import numpy as np
from app import model_location, HZ, WINDOW_SAMPLES, TIME_STATS, parse_layout, feature_names, DEVICES, MODALITIES, TASK_CLASSES


def load_model(path, task, config, mag):
    artifact = joblib.load(path)  # Only load trusted deployment files.
    if not isinstance(artifact, dict) or artifact.get('task') != task:
        raise ValueError(f'Incorrect model task: {path}')
    if (artifact.get('hz'), artifact.get('window_samples'), artifact.get('model_type'), tuple(artifact.get('time_stats', ()))) != (HZ, WINDOW_SAMPLES, 'rf', TIME_STATS):
        raise ValueError(f'Incompatible model metadata: {path}')
    if parse_layout(artifact['configuration']) != config or artifact['configuration']['magnitude'] != mag:
        raise ValueError(f'Model metadata disagrees with folder: {path}')
    model = artifact['model']
    names = feature_names(config, mag == 'mag')
    labels = list(map(str, model.classes_))
    full_names = feature_names({d: list(MODALITIES) for d in DEVICES})
    indices = artifact['feature_indices']
    if (artifact['feature_names'] != names or model.n_features_in_ != len(names)
            or labels != list(artifact['classes']) or set(labels) != TASK_CLASSES[task]
            or any(i < 0 or i >= len(full_names) for i in indices)
            or [full_names[i] for i in indices] != names):
        raise ValueError(f'Incompatible features or classes: {path}')
    # Avoid per-window joblib thread-pool overhead for a single prediction.
    model.steps[-1][1].n_jobs = 1
    return model



def export(model, path):
    scaler, forest = [step[1] for step in model.steps]
    labels = list(map(str, forest.classes_))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        def ints(*v): f.write(struct.pack('>'+'i'*len(v), *v))
        def doubles(v): f.write(np.asarray(v, dtype='>f8').tobytes())
        f.write(b'IPQ2')
        ints(model.n_features_in_, len(labels))
        for label in labels:
            b = label.encode('ascii'); f.write(struct.pack('>H',len(b))); f.write(b)
        doubles(scaler.mean_); doubles(scaler.scale_)
        ints(len(forest.estimators_))
        for estimator in forest.estimators_:
            tree = estimator.tree_
            leaves = tree.children_left == -1
            ints(tree.node_count, int(leaves.sum()), int(np.count_nonzero(tree.value[leaves,0])))
            for i in range(tree.node_count):
                if leaves[i]:
                    ints(-1)
                    values = tree.value[i,0].astype(np.float64)
                    values /= values.sum()
                    nonzero = np.flatnonzero(values)
                    ints(len(nonzero))
                    for c in nonzero:
                        f.write(bytes([int(c)])); doubles([values[c]])
                else:
                    ints(int(tree.feature[i]),int(tree.children_left[i]),int(tree.children_right[i]))
                    doubles([tree.threshold[i]])
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True,help='Destination for server RF models')
    p.add_argument('--client-dir',type=Path,required=True)
    args=p.parse_args()
    count=0
    for path in sorted(args.models_dir.rglob('flat.joblib')):
        config,mag=model_location(path,args.models_dir)
        if mag!='mag': continue
        model=load_model(path,'flat',config,mag)
        relative=path.relative_to(args.models_dir).with_suffix('.rf')
        server_model=args.output_dir/relative
        export(model,server_model)
        print(f'{server_model}: {server_model.stat().st_size/1e6:.2f} MB (joblib: {path.stat().st_size/1e6:.2f} MB)')
        targets=['phone']+(['watch'] if tuple(config) in (('left',),('right',)) else [])
        for target in targets:
            dest=args.client_dir/target/'assets'/'models'/relative
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(server_model,dest)
            print(f'{dest}: {dest.stat().st_size/1e6:.2f} MB')
        count+=1
    if not count: p.error('No Flat models found in models-dir')
    print(f'Exported {count} unique models. Server and Android use identical RF files. Rebuild Android apps.')

if __name__=='__main__': main()
