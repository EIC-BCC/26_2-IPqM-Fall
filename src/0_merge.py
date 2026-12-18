import argparse
from pathlib import Path

import pandas as pd

DEVICES = ("CHEST", "LEFT", "RIGHT")
CHANNELS = ["ax", "ay", "az", "wx", "wy", "wz"]
TIME = "timestamp_relative_s"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    recordings = {}
    for path in sorted(args.root.rglob("*.csv")):
        recording, _, device = path.stem.rpartition("_")
        device = device.upper()
        if device not in DEVICES:
            continue
        files = recordings.setdefault(recording, {})
        if device in files:
            raise ValueError(f"{recording}: duplicate {device} file")
        files[device] = path

    if not recordings:
        raise ValueError(f"No device CSVs found in {args.root}")

    for recording, files in recordings.items():
        parts = []
        for device in DEVICES:
            if device not in files:
                raise ValueError(f"{recording}: missing {device} file")

            df = pd.read_csv(files[device], usecols=[TIME, *CHANNELS],
                             float_precision="round_trip")
            df["occurrence"] = df.groupby(TIME).cumcount()
            df = df.set_index([TIME, "occurrence"])[CHANNELS]
            parts.append(df.add_prefix(f"{device.lower()}_"))

        merged = pd.concat(parts, axis=1, join="outer").sort_index()
        merged = merged.reset_index().drop(columns="occurrence")

        subject = recording.split("_")[0]
        output = args.output / subject / f"{recording}.csv"
        output.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(output, index=False)
        print(output)


if __name__ == "__main__":
    main()
