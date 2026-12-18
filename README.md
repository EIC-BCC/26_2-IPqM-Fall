# IPqM-Fall

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24654271.svg)](https://doi.org/10.5281/zenodo.24654271)

IPqM-Fall is a wearable inertial dataset and machine-learning framework for military fall detection and human activity recognition (HAR). It investigates the distinction between falls and intentional military movements, including rapid transitions to kneeling and prone positions, while recognizing human states relevant to military personnel monitoring.

The repository provides a reproducible pipeline for signal resampling, temporal annotation, sliding-window generation, model training, evaluation, and deployment.

## Dataset

**IPqM-Fall: A Wearable Inertial Dataset for Military Fall Detection and Activity Recognition** is available on [Zenodo](https://zenodo.org/records/24654271).

- 15 participants and 1,547 recordings.
- 26 acquisition activities: 12 activities of daily living, 9 military movements, and 5 fall activities.
- Recordings with and without a rifle replica.
- Three wearable devices: a chest-mounted smartphone and two wrist-mounted smartwatches.
- Triaxial acceleration and angular velocity from each device (18 signal channels).
- 28 detailed temporal labels describing activities, postures, transitions, and falls.

The dataset is distributed in raw and machine-learning-ready representations. The latter contains synchronized signals at 50 Hz, recording boundaries, temporal annotations, and sliding-window metadata. The raw representation preserves the original acquired measurements before interpolation and resampling.

The dataset can be used independently of this pipeline, including for alternative annotations, windowing, features, learning methods, and evaluation protocols.

### Dataset organization

Arrange the data as follows for the current pipeline:

```text
dataset/
├── metadata/
│   ├── activity_description.csv
│   ├── labels_description.csv
│   └── participants_description.csv
├── raw/
│   ├── ID1/
│   │   ├── ID1_ADL1_r1.csv
│   │   └── ...
│   └── ...
└── 50hz/
    ├── ID1.parquet
    ├── ...
    ├── ID15.parquet
    ├── recordings.csv
    ├── recordings_annotated.csv
    └── windows_2_1.csv
```

| File | Description |
| --- | --- |
| `activity_description.csv` | Acquisition activities and expected temporal sequences. |
| `labels_description.csv` | Detailed labels and their semantic recognition properties. |
| `participants_description.csv` | Participant metadata. |
| `raw/ID*/ID*_*.csv` | One merged raw CSV per recording, containing the three devices' measurements. |
| `ID*.parquet` | Synchronized inertial signals, concatenated by participant. |
| `recordings.csv` | Recording identifiers, sample boundaries, and acquisition label sequences. |
| `recordings_annotated.csv` | Temporally annotated segments covering each recording. |
| `windows_2_1.csv` | Window indices and detailed label fractions for 2-second windows with a 1-second stride. |

If an earlier dataset release uses a different directory layout, arrange its files according to the structure above and regenerate the window metadata when necessary. Recording indices must correspond to the same participant Parquets.

The raw CSVs contain `timestamp_relative_s` and the following 18 signal columns. The resampled Parquets contain the same signal columns without the timestamp column.

| Device | Accelerometer | Gyroscope |
| --- | --- | --- |
| Chest | `chest_ax`, `chest_ay`, `chest_az` | `chest_wx`, `chest_wy`, `chest_wz` |
| Left wrist | `left_ax`, `left_ay`, `left_az` | `left_wx`, `left_wy`, `left_wz` |
| Right wrist | `right_ax`, `right_ay`, `right_az` | `right_wx`, `right_wy`, `right_wz` |

Recordings are identified by `subject_id`, `activity`, `with_rifle`, and `repetition`. Sample indices are zero-based, with an inclusive start and exclusive end (`start_index:end_index`).

## Pipeline

| Script | Purpose |
| --- | --- |
| `0_resample.py` | Synchronize and resample raw recordings. |
| `1_annotate.py` | Create and review temporal annotations. |
| `2_window.py` | Generate sliding-window indices and label fractions. |
| `3_train.py` | Train models using leave-one-subject-out cross-validation. |
| `4_evaluate.py` | Evaluate saved predictions for selected recognition targets. |
| `5_deploy.py` | Train final Random Forest models using all participants. |
| `6_deploy_android.py` | Export compatible Random Forest models for the real-time application. |
| `utils.py` | Shared feature extraction, target definitions, models, and dataset utilities. |

All examples below use a sampling frequency of 50 Hz, a 2-second window, and a 1-second stride. Users with the processed dataset can skip resampling and annotation, and can also skip window generation if compatible window metadata is already available.

### 1. Resampling

```bash
python 0_resample.py --root dataset --hz 50
```

The raw input contains one CSV per physical recording, with the three devices merged horizontally by relative timestamp. Unmatched measurements remain empty; different repetitions remain separate. If starting from three separate device CSVs, the separately provided `merge_raw.py` helper can prepare this layout:

```bash
python merge_raw.py --root dataset/raw_devices --output dataset/raw
```

This optional conversion is only needed for the older device-separated raw format.

The script removes duplicate timestamps within each sensor stream, determines the common interval across the six accelerometer and gyroscope streams, and resamples them using linear interpolation. It supports 50 and 100 Hz and creates participant Parquets and `recordings.csv` under the corresponding frequency directory.

### 2. Temporal annotation

```bash
python 1_annotate.py --root dataset --hz 50
```

The annotator inspects the accelerometer and gyroscope signals from all three devices. For recordings containing an event and adjacent states, it proposes a 1-second event interval around a chest acceleration magnitude peak. Up to five candidate peaks are ranked by magnitude, and the event boundaries can be adjusted manually.

| Key | Action |
| --- | --- |
| `1`–`5` | Select a candidate peak, from highest to lowest magnitude. |
| Left / Right | Move the interval by 0.1 s. |
| Shift + Left / Right | Expand the corresponding boundary. |
| Ctrl + Left / Right | Contract the corresponding boundary. |
| Enter | Save the annotation and advance. |
| Esc | Restore the initial or saved interval. |
| N / P | Next / previous recording without saving edits. |
| Q | Quit. |

The script writes directly to `recordings_annotated.csv` and supports resuming annotation. Constant-label recordings do not require event annotation. Complete the pending event annotations before generating windows.

```bash
python 1_annotate.py --root dataset --hz 50 --pending
python 1_annotate.py --root dataset --hz 50 --short 2
```

The second command reviews previously annotated recordings containing a segment shorter than 2 seconds; it does not automatically change their boundaries.

### 3. Sliding windows

```bash
python 2_window.py --root dataset --hz 50 --window 2 --step 1
```

Windows are generated within individual recording boundaries. At 50 Hz, a 2-second window contains 100 samples.

Each window stores its recording identifiers, sample indices, and `label_fractions`: a JSON mapping of detailed labels to their proportional temporal coverage. For example, `{"standing":0.25,"sit-down":0.5,"sitting":0.25}`.

Recognition targets are not stored in the window CSV. They are derived later from the label fractions and semantic metadata. Regenerate windows after modifying annotations.

### 4. Training

```bash
python 3_train.py --root dataset --hz 50 --window 2 --step 1 --model rf --task all
```

The pipeline trains only two recognition targets:

| Task | Description |
| --- | --- |
| `flat` | Recognition of the 28 detailed labels. |
| `fall` | Binary fall versus non-fall recognition. |
| `all` | Train both tasks independently. |

Supported classifiers are Random Forest (`rf`), Linear SVM (`linearsvc`), and k-nearest neighbors (`knn`). Use `--model all` to train all three.

The reference class is selected by temporal majority within each window, after mapping the detailed labels to the training task. Exact ties are resolved deterministically, prioritizing fall and then transition for the flat task, and fall for the binary task.

All classifiers use the same seven time-domain features per signal channel: mean, standard deviation, minimum, maximum, interquartile range, and maximum and minimum absolute differences between consecutive samples. Signal magnitudes are computed from the XYZ axes when required. Feature scaling is fitted on the training data of each fold.

Evaluation follows leave-one-subject-out (LOSO) cross-validation: each of the 15 participants is tested using models trained on the other 14. The script saves out-of-fold prediction scores in named `prob_<label>` columns, rather than training separate models for every semantic target. Linear SVM scores are softmax-normalized decision scores, not calibrated probabilities.

#### Sensing ablations

| Argument | Options |
| --- | --- |
| `--devices` | `chest`, `left`, `right`, any comma-separated subset, or `all` (7 subsets). |
| `--sensors` | `acc`, `gyro`, `acc,gyro`, or `all` (3 combinations). |
| `--magnitude` | `xyz`, `mag`, `both`, or `all` (3 representations). |

Without these options, training uses all three devices, both sensor modalities, and XYZ axes plus magnitudes.

To run all sensing configurations for a Random Forest:

```bash
python 3_train.py --root dataset --hz 50 --window 2 --step 1 --model rf --task all --devices all --sensors all --magnitude all
```

### 5. Evaluation

```bash
python 4_evaluate.py --root dataset --hz 50 --window 2 --step 1 --target flat
python 4_evaluate.py --root dataset --hz 50 --window 2 --step 1 --target fall
python 4_evaluate.py --root dataset --hz 50 --window 2 --step 1 --target posture,movement
python 4_evaluate.py --root dataset --hz 50 --window 2 --step 1 --target posture,movement,upright_moving,shooting,fall
```

The evaluator discovers all completed prediction configurations for the selected dataset and window geometry. In addition to detailed recognition and binary fall detection, it evaluates individual or combined semantic properties defined in `labels_description.csv`:

| Property | Description |
| --- | --- |
| `fall` | Fall vs. non-fall. |
| `transition` | Intentional transition vs. non-transition. |
| `posture` | Upright vs. down. |
| `movement` | Moving vs. stationary. |
| `upright_moving` | Walking, running, or jumping. |
| `shooting` | Shooting vs. non-shooting. |

For semantic targets, detailed labels are mapped to joint classes. Reference label fractions and model scores are aggregated independently by the mapped classes before selecting the most likely class. Selected fall and transition properties take precedence over state properties. Undefined reference classes are excluded after aggregation, while unknown predictions on known references remain errors.

Binary fall evaluation compares the dedicated fall model with the mapped flat model. Recording-level fall detection considers a recording positive when at least one of its windows is predicted as a fall.

The evaluator reports pooled and LOSO fold-level accuracy, macro-precision, macro-recall, macro-F1, per-class metrics, and confusion counts. Recording-level fall detection counts are also exported when evaluating the binary fall target.

### 6. Deployment

```bash
python 5_deploy.py --root dataset --hz 50 --window 2 --step 1 --task flat
```

Deployment trains Random Forest models using all 15 participants, independently of LOSO evaluation. The same feature extraction, target definitions, and model initialization are used.

The script automatically trains 11 supported device and sensor layouts (wrists use accelerometer and gyroscope; the chest can use accelerometer only or both sensors), each with XYZ-only and XYZ plus magnitudes, resulting in 22 models per selected task. Use `--task fall` or `--task all` to train dedicated fall models as well.

For the compatible real-time application, export the flat models with magnitudes to the custom `.rf` format:

```bash
python 6_deploy_android.py --models-dir experiments/dataset/50hz/2_1/models/rf --output-dir server/models --client-dir client
```

This exporter requires the application's compatible `app.py` module and expects 50 Hz and 100 samples per window. Adjust the server and Android client paths to the application layout. The exporter writes identical Random Forest artifacts for the server and the corresponding client assets; rebuild the Android apps after exporting.

## Experiment outputs

Training, evaluation, and deployment use a common output directory outside the dataset:

```text
experiments/dataset/50hz/2_1/
├── predictions/
│   ├── dataset.sha256
│   └── rf/
│       ├── flat/chest-left-right/acc-gyro/both.csv
│       └── fall/...
├── evaluation/
│   └── fall/
│       ├── summary.csv
│       ├── folds.csv
│       ├── classes.csv
│       ├── confusion.csv
│       └── recordings.csv
└── models/
    └── rf/...
```

The output path is derived automatically from the dataset location, sampling frequency, window duration, and stride. Completed training configurations are validated and skipped on subsequent runs. Dataset and implementation fingerprints prevent reuse of incompatible predictions and deployment models. If these inputs change, move or remove the incompatible experiment outputs before retraining.

Each script provides its available command-line arguments through `--help`.

## Citation

If you use IPqM-Fall in your research, please cite the dataset.