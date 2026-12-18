import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd

DEVICES = ("CHEST", "LEFT", "RIGHT")
AXES = (("ax", "ay", "az"), ("wx", "wy", "wz"))
GROUPS = [[f"{device.lower()}_{axis}" for axis in axes]
          for device in DEVICES for axes in AXES]
CHANNELS = [column for group in GROUPS for column in group]
PATTERN = re.compile(r"^(ID\d+)_(.+)_r(\d+)$", re.I)

def resample(path, hz):
    df = pd.read_csv(path)
    required = {"timestamp_relative_s", *CHANNELS}
    if missing := required - set(df.columns):
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    timestamps = pd.to_numeric(df["timestamp_relative_s"], errors="coerce")
    if not np.isfinite(timestamps).all():
        raise ValueError(f"{path}: invalid timestamps")
    df["t"] = (timestamps * 1000).round().astype("int64")

    streams = []
    for columns in GROUPS:
        part = df[["t", *columns]].dropna().sort_values("t", kind="stable").drop_duplicates("t")
        if len(part) < 2:
            raise ValueError(f"{path}: {columns} has fewer than two distinct timestamps")
        streams.append((columns, part["t"].to_numpy(), part[columns].to_numpy()))

    start = max(t[0] for _, t, _ in streams)
    end = min(t[-1] for _, t, _ in streams)
    step = 1000 // hz
    grid = np.arange(((start + step - 1) // step) * step, end + 1, step)
    if end <= start or not len(grid):
        raise ValueError(f"{path}: no common sampling interval")

    data = {column: np.interp(grid, t, values[:, i])
            for columns, t, values in streams
            for i, column in enumerate(columns)}
    frame = pd.DataFrame(data)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"{path}: non-finite synchronized measurements")
    return frame

DESCRIPTION = {
    "ADL1": "standing", 
    "ADL2": "walking", 
    "ADL3": "running", 
    "ADL4": "jumping",
    "ADL5": "walking-upstairs", 
    "ADL6": "walking-downstairs", 
    "ADL7": "standing_sit-down_sitting",
    "ADL8": "sitting_stand-up_standing", 
    "ADL9": "walking-uphill", 
    "ADL10": "walking-downhill",
    "ADL11": "running-uphill", 
    "ADL12": "running-downhill", 
    "MO1": "walking-shooting", 
    "MO2": "walking-quick-shooting", 
    "MO3": "standing_kneel-down_kneeling-shooting",
    "MO4": "walking_kneel-down_kneeling-shooting", 
    "MO5": "running_kneel-down_kneeling-shooting",
    "MO6": "standing_prone-down_prone-shooting", 
    "MO7": "walking_prone-down_prone-shooting",
    "MO8": "running_prone-down_prone-shooting", 
    "MO9": "crawling",
    "FALL1": "standing_fall-forward_supine", 
    "FALL2": "standing_fall-forward_prone",
    "FALL3": "standing_fall-backward_supine", 
    "FALL4": "standing_fall-right_lying-right-side",
    "FALL5": "standing_fall-left_lying-left-side",
}
RECORDING_COLUMNS = ["subject_id", "activity", "with_rifle", "repetition", "start_index", "end_index", "label"]

def main():
    parser = argparse.ArgumentParser(description="Prepare participant Parquets directly from merged recording CSVs.")
    parser.add_argument("--root", type=Path, required=True, help="Dataset root directory")
    parser.add_argument("--hz", type=int, choices=(50, 100), required=True)
    args = parser.parse_args()
    raw = args.root / "raw"
    output = args.root / f"{args.hz}hz"
    recordings_path = output / "recordings.csv"

    subjects = {}
    for path in sorted(raw.rglob("*.csv")):
        match = PATTERN.fullmatch(path.stem)
        if not match:
            continue
        subject, activity, repetition = match.groups()
        subject = subject.upper()
        activity = activity.upper().replace("_", "")
        recording = f"{subject}_{activity}_r{repetition}"
        if activity.removesuffix("R") not in DESCRIPTION:
            raise ValueError(f"{recording}: unknown activity {activity}")
        recordings = subjects.setdefault(subject, {})
        if (activity, repetition) in recordings:
            raise ValueError(f"Duplicate recording: {recording}")
        recordings[activity, repetition] = path

    if not subjects:
        raise ValueError(f"No recordings found in {raw}")

    if recordings_path.exists() or (output / "recordings_annotated.csv").exists() or any(output.glob("*.parquet")):
        parser.error(f"Output already exists in {output}; refusing to overwrite data.")

    output.mkdir(parents=True, exist_ok=True)
    inventory = []
    for subject in sorted(subjects, key=lambda s: int(s[2:])):
        data = []
        offset = 0
        # Preserve the original Windows Path ordering on every OS.
        for (activity, repetition), path in sorted(
                subjects[subject].items(), key=lambda item: f"{item[0][0]}_r{item[0][1]}".casefold()):
            frame = resample(path, args.hz)

            end = offset + len(frame)
            inventory.append({"subject_id": subject,
                              "activity": activity.removesuffix("R"),
                              "with_rifle": activity.endswith("R"),
                              "repetition": int(repetition),
                              "start_index": offset,
                              "end_index": end,
                              "label": DESCRIPTION[activity.removesuffix("R")]})
            data.append(frame)
            offset = end

        pd.concat(data, ignore_index=True).to_parquet(
            output / f"{subject}.parquet", engine="pyarrow",
            compression="snappy", index=False)
        print(f"{subject}: {len(data)} recordings, {offset} samples")

    pd.DataFrame(inventory, columns=RECORDING_COLUMNS).to_csv(recordings_path, index=False)
    print(f"Created {len(inventory)} recordings: {recordings_path}")


if __name__ == "__main__":
    main()
