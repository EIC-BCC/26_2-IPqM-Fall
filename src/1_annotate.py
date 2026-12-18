import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KEYS = ['subject_id', 'activity', 'with_rifle', 'repetition']
COLUMNS = KEYS + ['start_index', 'end_index', 'label']
CHANNELS = [f'{p}_{s}{a}' for p in ('chest', 'left', 'right')
            for s in ('a', 'w') for a in 'xyz']


def recording_key(row):
    return tuple(row[k] for k in KEYS)


def validate(row, segments):
    first, last = row.start_index, row.end_index
    starts = segments.start_index.to_numpy()
    ends = segments.end_index.to_numpy()
    labels = segments.label.tolist()
    stages = row.label.split('_')
    if (not len(starts) or starts[0] != first or ends[-1] != last
            or (starts >= ends).any() or (starts[1:] != ends[:-1]).any()):
        raise ValueError(f'Invalid segment coverage: {recording_key(row)}')
    # An untouched recording retains its original composite label.
    if labels == [row.label]:
        return
    # Zero-length initial/final states are omitted, but the event is retained.
    if len(stages) != 3 or labels not in (stages, stages[1:], stages[:2], stages[1:2]):
        raise ValueError(f'Invalid segment labels: {recording_key(row)}')


def segment(row, start, end):
    first, last = row.start_index, row.end_index
    if not first <= start < end <= last:
        raise ValueError('Invalid event boundaries')
    rows = []
    for a, b, label in zip((first, start, end), (start, end, last), row.label.split('_')):
        if a < b:
            rows.append({**{k: row[k] for k in KEYS},
                         'start_index': a, 'end_index': b, 'label': label})
    return pd.DataFrame(rows, columns=COLUMNS)


def candidate_peaks(magnitude, bounds=None):
    peaks = np.flatnonzero((magnitude[1:-1] > magnitude[:-2]) &
                           (magnitude[1:-1] >= magnitude[2:])) + 1
    strongest = int(np.argmax(magnitude))
    selected = strongest
    if bounds is not None:
        a, b = bounds
        selected = a + int(np.argmax(magnitude[a:b]))
    peaks = np.unique(np.r_[peaks, strongest])
    peaks = peaks[peaks != selected]
    strongest_peaks = peaks[np.argsort(-magnitude[peaks], kind='stable')[:4]]
    candidates = np.r_[strongest_peaks, selected]
    return candidates[np.argsort(-magnitude[candidates], kind='stable')], selected


class Reviewer:
    def __init__(self, args):
        self.args = args
        self.descriptions = pd.read_csv(args.root / "metadata" / "activity_description.csv").set_index("activity")
        self.recordings = pd.read_csv(args.recordings)[COLUMNS]
        if self.recordings.duplicated(KEYS).any():
            raise ValueError('Duplicate recording identifiers')
        existing = pd.read_csv(args.output)[COLUMNS] if args.output.exists() else self.recordings
        self.segments = dict(tuple(existing.groupby(KEYS, sort=False)))
        if set(self.segments) != set(map(recording_key, self.recordings.to_dict('records'))):
            raise ValueError('Input and output recording identifiers differ')
        for _, row in self.recordings.iterrows():
            validate(row, self.segments[recording_key(row)])

        self.items = self.recordings[self.recordings.label.str.contains('_')]
        if args.subject:
            self.items = self.items[self.items.subject_id == args.subject]
        if args.activity:
            self.items = self.items[self.items.activity == args.activity]
        if args.pending:
            self.items = self.items[self.items.apply(self.is_pending, axis=1)]
        if args.short is not None:
            self.items = self.items[self.items.apply(self.has_short_segment, axis=1)]
        self.items = self.items.reset_index(drop=True)
        self.pos = 0
        missing = set(self.items.activity) - set(self.descriptions.index)
        if missing:
            raise ValueError(f"Missing activity descriptions: {sorted(missing)}")
        self.cached_subject = None
        if not args.output.exists():
            self.save()

    def is_pending(self, row):
        return self.segments[recording_key(row)].label.tolist() == [row.label]

    def has_short_segment(self, row):
        if self.is_pending(row):
            return False
        segments = self.segments[recording_key(row)]
        return ((segments.end_index - segments.start_index) / self.args.hz < self.args.short).any()

    def save(self):
        result = pd.concat([self.segments[recording_key(row)]
                            for _, row in self.recordings.iterrows()], ignore_index=True)
        temp = self.args.output.with_suffix('.tmp')
        result.to_csv(temp, index=False)
        temp.replace(self.args.output)

    def run(self):
        if self.items.empty:
            print('No recordings match the filters.')
            return
        shortcuts = {'1', '2', '3', '4', '5', 'left', 'right',
                     'shift+left', 'shift+right', 'ctrl+left', 'ctrl+right',
                     'enter', 'escape', 'n', 'p', 'q'}
        for name in plt.rcParams:
            if name.startswith('keymap.'):
                plt.rcParams[name] = [key for key in plt.rcParams[name] if key not in shortcuts]
        self.fig, self.axes = plt.subplots(3, 2, figsize=(15, 9), sharex=True)
        self.fig.subplots_adjust(top=0.80, hspace=0.32, bottom=0.10)
        self.heading = self.fig.text(0.5, 0.965, "", ha="center", va="top", fontsize=13, weight="bold")
        self.sequence = self.fig.text(0.5, 0.925, "", ha="center", va="top", fontsize=15, weight="bold")
        self.details = self.fig.text(0.5, 0.882, "", ha="center", va="top", fontsize=10)
        self.prompt = self.fig.text(0.5, 0.848, "", ha="center", va="top", fontsize=11, color="darkorange")
        self.fig.text(0.5, 0.045, "1–5: peaks  |  Left/Right: move interval  |  Shift+Left/Right: expand  |  Ctrl+Left/Right: shrink", ha="center", fontsize=10)
        self.fig.text(0.5, 0.020, "Enter: save & next  |  N/P: recordings (discard edits)  |  Esc: reset  |  Q: quit", ha="center", fontsize=10)
        self.fig.canvas.mpl_connect('key_press_event', self.key)
        self.draw()
        plt.show()

    def draw(self):
        row = self.items.iloc[self.pos]
        if self.cached_subject != row.subject_id:
            self.cache = pd.read_parquet(self.args.parquet_dir / f'{row.subject_id}.parquet', columns=CHANNELS)
            self.cached_subject = row.subject_id
        data = self.cache.iloc[row.start_index:row.end_index].to_numpy(dtype=float)
        if len(data) != row.end_index - row.start_index:
            raise ValueError('Recording indices exceed parquet length')
        time = np.arange(len(data)) / self.args.hz
        duration = len(data) / self.args.hz
        chest_mag = np.linalg.norm(data[:, :3], axis=1)
        stages = row.label.split('_')
        segments = self.segments[recording_key(row)]
        event = segments[segments.label == stages[1]]
        bounds = None if event.empty else (
            int(event.start_index.iloc[0] - row.start_index),
            int(event.end_index.iloc[0] - row.start_index))
        self.saved_bounds = bounds
        self.length = len(data)
        self.peaks, self.selected_peak = candidate_peaks(chest_mag, bounds)
        self.initial_peak = self.selected_peak
        self.bounds = bounds if bounds is not None else self.peak_bounds()
        self.peak_lines = []
        self.interval_patches = []
        for j, ax in enumerate(self.axes.flat):
            ax.clear()
            signal = data[:, 3*j:3*j+3]
            for k, axis in enumerate('XYZ'):
                ax.plot(time, signal[:, k], lw=0.7, label=axis)
            ax.plot(time, np.linalg.norm(signal, axis=1), color='black', lw=1, label='Magnitude')
            self.interval_patches.append(ax.axvspan(0, 0, color='darkorange', alpha=0.2))
            ax.vlines(time[self.peaks], 0, 1, transform=ax.get_xaxis_transform(),
                      color='gray', linestyles=':', linewidth=0.6, alpha=0.25)
            if j == 0:
                for number, peak in enumerate(self.peaks, 1):
                    ax.text(time[peak], 0.98, str(number), transform=ax.get_xaxis_transform(),
                            ha='center', va='top', fontsize=9, color='gray')
            self.peak_lines.append(ax.axvline(time[self.selected_peak], color='red',
                                             ls=':', lw=1.2, label='Chest ACC peak'))
            ax.set_title(f"{('CHEST', 'LEFT', 'RIGHT')[j//2]} {('ACC', 'GYRO')[j%2]}")
            ax.grid(alpha=0.2)
        self.axes[0, 0].legend(loc='upper right', fontsize=8)
        for ax in self.axes[-1]:
            ax.set_xlabel('Seconds')
        self.axes[-1, -1].set_xlim(0, duration)
        self.update_peak()

    def peak_bounds(self):
        hz = self.args.hz
        return max(0, self.selected_peak - hz // 2), min(self.length, self.selected_peak + hz // 2)

    def update_peak(self):
        row = self.items.iloc[self.pos]
        hz = self.args.hz
        peak = self.selected_peak / hz
        a, b = self.bounds
        saved = self.bounds == self.saved_bounds
        for line in self.peak_lines:
            line.set_xdata([peak, peak])
        # Recreate only the shaded interval, not the sensor plots.
        color = 'steelblue' if saved else 'darkorange'
        for i, ax in enumerate(self.axes.flat):
            self.interval_patches[i].remove()
            self.interval_patches[i] = ax.axvspan(a/hz, b/hz, color=color, alpha=0.2)
        status = 'Pending' if self.is_pending(row) else 'Annotated'
        number = int(np.flatnonzero(self.peaks == self.selected_peak)[0]) + 1
        description = self.descriptions.loc[row.activity]
        rifle = 'With rifle' if row.with_rifle else 'Without rifle'
        self.heading.set_text(f'{self.pos+1}/{len(self.items)}  |  {row.subject_id}  |  {row.activity}  |  Repetition {row.repetition}  |  {rifle}  |  {status}')
        self.sequence.set_text(f'{description.initial_state}  →  {description.event}  →  {description.final_state}')
        self.details.set_text(f'Event: {a/hz:.2f}–{b/hz:.2f} s ({(b-a)/hz:.2f} s)  |  Chest ACC peak {number}/{len(self.peaks)}: {peak:.2f} s')
        self.prompt.set_text('Saved interval' if saved else 'Unsaved interval — adjust boundaries and press Enter to save')
        if self.args.short is not None:
            segments = segment(row, row.start_index+a, row.start_index+b)
            durations = (segments.end_index - segments.start_index) / hz
            short = [f'{label}: {duration:.2f} s' for label, duration in zip(segments.label, durations) if duration < self.args.short]
            if short:
                self.prompt.set_text(self.prompt.get_text() + ' | Short: ' + ', '.join(short))
        self.prompt.set_color('steelblue' if saved else 'darkorange')
        self.fig.canvas.draw_idle()

    def key(self, event):
        key = event.key
        a, b = self.bounds
        step = max(1, round(0.1 * self.args.hz))
        if key == 'q':
            plt.close(self.fig)
            return
        if key in ('1', '2', '3', '4', '5'):
            i = int(key) - 1
            if i < len(self.peaks):
                self.selected_peak = int(self.peaks[i])
                self.bounds = self.peak_bounds()
        elif key == 'left':
            delta = min(step, a)
            self.bounds = a-delta, b-delta
        elif key == 'right':
            delta = min(step, self.length-b)
            self.bounds = a+delta, b+delta
        elif key == 'shift+left':
            self.bounds = max(0, a-step), b
        elif key == 'shift+right':
            self.bounds = a, min(self.length, b+step)
        elif key == 'ctrl+left':
            self.bounds = min(b-1, a+step), b
        elif key == 'ctrl+right':
            self.bounds = a, max(a+1, b-step)
        elif key == 'escape':
            self.selected_peak = self.initial_peak
            self.bounds = self.saved_bounds if self.saved_bounds is not None else self.peak_bounds()
        elif key == 'enter':
            row = self.items.iloc[self.pos]
            self.segments[recording_key(row)] = segment(row, row.start_index+a, row.start_index+b)
            self.save()
            self.pos = min(len(self.items)-1, self.pos+1)
            self.draw()
            return
        elif key in ('n', 'p'):
            pos = max(0, min(len(self.items)-1, self.pos + (1 if key == 'n' else -1)))
            if pos != self.pos:
                self.pos = pos
                self.draw()
            return
        else:
            return
        self.update_peak()


def main():
    parser = argparse.ArgumentParser(description='Annotate recordings directly into labeled segments.')
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--hz', type=int, choices=(50, 100), required=True)
    parser.add_argument('--subject')
    parser.add_argument('--activity')
    parser.add_argument('--pending', action='store_true')
    parser.add_argument('--short', type=float, help='Review annotated recordings containing a segment shorter than this many seconds')
    args = parser.parse_args()
    if args.short is not None and (not np.isfinite(args.short) or args.short <= 0):
        parser.error('--short must be positive and finite')
    if args.pending and args.short is not None:
        parser.error('--pending and --short cannot be combined')
    if args.short is not None and not (args.root / f'{args.hz}hz' / 'recordings_annotated.csv').exists():
        parser.error('--short requires existing annotations')
    args.parquet_dir = args.root / f'{args.hz}hz'
    args.recordings = args.parquet_dir / 'recordings.csv'
    args.output = args.parquet_dir / 'recordings_annotated.csv'
    Reviewer(args).run()


if __name__ == '__main__':
    main()
