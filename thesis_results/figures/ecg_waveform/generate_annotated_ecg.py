"""Create a calibrated, annotated real ECG illustration for thesis Section 3.1.1.

Recording: Chapman-Shaoxing JS00097, Lead II; 2.150-4.750 s (2.600 s).
JS00005 was inspected first, but separate P/T features were insufficiently clear.
JS00097 was selected after direct inspection of real existing candidate signals.

Data provenance:
  https://physionet.org/content/ecg-arrhythmia/1.0.0/WFDBRecords/01/010/JS00097.hea
  https://physionet.org/files/ecg-arrhythmia/1.0.0/WFDBRecords/01/010/JS00097.mat
The official source files are preserved unchanged in source/ beside this script.
They are the original 500 Hz version of this existing recording. The local
100 Hz NPZ contains only signal/fs and has no calibration metadata; its amplitude
scale was therefore not assumed. WFDB reads the original calibrated signal:
Lead II is channel 1 (zero-based), gain 1000 digital units/mV, baseline 0.
No normalization, filtering, detrending, resampling, or synthetic data are used.

The features were identified by inspecting the actual waveform. Arrows point to
measured sample extrema inside these inspected features, not to generic offsets:
  P wave: sample 1168, 2.336 s, 0.073 mV
  T wave: sample 1358, 2.716 s, 0.195 mV
QRS is displayed as a full shaded interval and bracket, rather than an R arrow.
Its approximately 2.438-2.534 s boundaries (samples 1219-1267) were visually
selected around the departure from the pre-QRS level and recovery after S.
These are illustrative manual single-lead boundaries, not database-supplied
or clinically validated onset/offset annotations.
  Q candidate (small pre-R negative notch): sample 1220, 2.440 s, -0.063 mV
  R peak: sample 1240, 2.480 s, 0.830 mV
  S trough: sample 1255, 2.510 s, -0.224 mV
Q labels the small measured negative notch immediately before the R upstroke.
This notch is subtle relative to baseline noise; its interpretation as Q is a
manual illustrative assignment, not an independently validated wave annotation.
The selected search windows below verify the inspected feature extrema.

Requires numpy, wfdb, matplotlib. Run:
  python -B thesis_results/figures/ecg_waveform/generate_annotated_ecg.py
Outputs are written beside this script; existing experiments/data are read-only.
"""
from pathlib import Path
import hashlib
import os
import tempfile

import numpy as np
import wfdb

OUT = Path(__file__).resolve().parent
SOURCE = OUT / 'source'
RECORDING_ID = 'JS00097'
START, END = 2.150, 4.750
SOURCE_HASHES = {
    'JS00097.hea': '13da7c853a7a53727d3a9ba4e5833d40efa8a7b7d62b47261a6708808e84777a',
    'JS00097.mat': 'f6ea9a0669fa12d9a5bd314f7ce8496d8fb8a40a7ad7fcbf0d1fa726e0476ad2',
}
FEATURES = (
    ('P wave', (2.27, 2.39), 1168, 0.073, (2.30, 0.40)),
    ('T wave', (2.60, 2.83), 1358, 0.195, (2.88, 0.47)),
)

# Visually delineated full QRS region; include the pre-R notch and complete S recovery.
QRS_INTERVAL = (1219, 1267)
QRS_EXTREMA = (
    ('Q', (2.438, 2.444), 1220, -0.063, 'min', (2.30, -0.30)),
    ('R', (2.43, 2.49), 1240, 0.830, 'max', (2.60, 0.84)),
    ('S', (2.49, 2.53), 1255, -0.224, 'min', (2.62, -0.31)),
)


def verify_sources():
    for name, expected in SOURCE_HASHES.items():
        actual = hashlib.sha256((SOURCE / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'Source file differs from the verified original: {name}')


def main():
    verify_sources()
    header = wfdb.rdheader(str(SOURCE / RECORDING_ID))
    assert header.record_name == RECORDING_ID and header.fs == 500
    lead = header.sig_name.index('II')
    assert lead == 1 and header.units[lead] == 'mV'
    assert header.adc_gain[lead] == 1000 and header.baseline[lead] == 0
    record = wfdb.rdrecord(str(SOURCE / RECORDING_ID), channels=[lead], physical=True)
    signal = record.p_signal[:, 0]
    fs = float(record.fs)
    assert signal.shape == (5000,) and np.isfinite(signal).all()
    time = np.arange(len(signal), dtype=float) / fs
    first, last = int(round(START * fs)), int(round(END * fs))
    assert time[first] == START and time[last] == END
    for label, window, index, amplitude, text_position in FEATURES:
        indices = np.arange(round(window[0] * fs), round(window[1] * fs) + 1)
        measured_index = int(indices[np.argmax(signal[indices])])
        assert measured_index == index, (label, measured_index)
        assert np.isclose(signal[index], amplitude, rtol=0, atol=1e-12)
    for label, window, index, amplitude, kind, position in QRS_EXTREMA:
        indices = np.arange(round(window[0] * fs), round(window[1] * fs) + 1)
        extremum = np.argmax if kind == 'max' else np.argmin
        assert int(indices[extremum(signal[indices])]) == index
        assert np.isclose(signal[index], amplitude, rtol=0, atol=1e-12)
        assert QRS_INTERVAL[0] < index < QRS_INTERVAL[1]
    with tempfile.TemporaryDirectory(prefix='.mplconfig_', dir=OUT) as temporary:
        os.environ['MPLCONFIGDIR'] = temporary
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MultipleLocator
        plt.rcParams.update({
            'font.family': 'DejaVu Sans', 'font.size': 9,
            'axes.labelsize': 10, 'pdf.fonttype': 42, 'ps.fonttype': 42,
            'axes.linewidth': 0.65, 'axes.edgecolor': '#555555',
            'xtick.color': '#333333', 'ytick.color': '#333333',
        })
        fig, ax = plt.subplots(figsize=(7.2, 2.65), facecolor='white')
        fig.subplots_adjust(left=0.105, right=0.985, bottom=0.23, top=0.94)
        ax.plot(time[first:last + 1], signal[first:last + 1],
                color='#222222', linewidth=0.9, solid_joinstyle='round', zorder=3)
        ax.set_xlim(START, END)
        ax.set_ylim(-0.42, 1.10)
        ax.set_xlabel('Time (s)', labelpad=5)
        ax.set_ylabel('Lead II (mV)', labelpad=6)
        ax.xaxis.set_major_locator(MultipleLocator(0.5))
        ax.yaxis.set_major_locator(MultipleLocator(0.25))
        ax.grid(color='#E5E5E5', linewidth=0.45, zorder=0)
        ax.set_axisbelow(True)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(length=3, width=0.6)
        qrs_start, qrs_end = (time[index] for index in QRS_INTERVAL)
        ax.axvspan(qrs_start, qrs_end, color='#0072B2', alpha=0.075, lw=0, zorder=1)
        ax.vlines([qrs_start, qrs_end], -0.42, 0.94,
                  colors='#0072B2', linewidth=0.55, alpha=0.4, zorder=2)
        ax.annotate('', xy=(qrs_start, 0.94), xytext=(qrs_end, 0.94),
                    arrowprops=dict(arrowstyle='|-|', color='#0072B2',
                                    lw=0.8, shrinkA=0, shrinkB=0,
                                    mutation_scale=5), zorder=5)
        ax.text((qrs_start + qrs_end) / 2, 1.045, 'QRS complex',
                ha='center', va='center', fontsize=9.5, color='#0072B2', zorder=5)
        annotations = []
        for label, window, index, amplitude, kind, position in QRS_EXTREMA:
            ax.plot(time[index], signal[index], 'o', color='#0072B2',
                    markersize=2.5, zorder=4)
            annotations.append(ax.annotate(
                label, xy=(time[index], signal[index]), xytext=position,
                ha='center', va='center', fontsize=8.5, color='#0072B2',
                arrowprops=dict(arrowstyle='->', color='#0072B2', lw=0.65,
                                shrinkA=3, shrinkB=3, mutation_scale=6), zorder=5))
        for label, window, index, amplitude, text_position in FEATURES:
            ax.plot(time[index], signal[index], 'o', color='#0072B2',
                    markersize=2.8, zorder=4)
            annotations.append(ax.annotate(
                label, xy=(time[index], signal[index]), xytext=text_position,
                ha='center', va='center', fontsize=9.5, color='#0072B2',
                arrowprops=dict(arrowstyle='->', color='#0072B2', lw=0.8,
                                shrinkA=4, shrinkB=3, mutation_scale=8),
                zorder=5))
        # Deliberately no figure/axes title: the LaTeX caption supplies the title.
        fig.canvas.draw()
        for annotation in annotations:
            bounds = annotation.get_window_extent(fig.canvas.get_renderer())
            assert fig.bbox.contains(bounds.x0, bounds.y0)
            assert fig.bbox.contains(bounds.x1, bounds.y1)
        metadata = {'Title': 'Annotated real ECG waveform, JS00097 Lead II',
                    'Subject': '2.150-4.750 seconds; original 500 Hz samples; amplitude in mV',
                    'Keywords': 'Chapman-Shaoxing; JS00097; P wave; QRS complex; T wave'}
        fig.savefig(OUT / 'annotated_ecg.pdf', metadata=metadata, facecolor='white')
        fig.savefig(OUT / 'annotated_ecg.png', dpi=600, facecolor='white')
        plt.close(fig)
    verify_sources()
    print(f'{RECORDING_ID}, Lead II, {START:.3f}-{END:.3f} s, units: mV, sampling: {fs:g} Hz')
    for label, window, index, amplitude, position in FEATURES:
        print(f'{label}: sample {index}, {index / fs:.3f} s, {signal[index]:.3f} mV')
    print(f'Visually delineated QRS region: {time[QRS_INTERVAL[0]]:.3f}-{time[QRS_INTERVAL[1]]:.3f} s')
    print('Q, R and S labelled; Q is a subtle manually identified pre-R notch.')
    print(OUT / 'annotated_ecg.pdf')
    print(OUT / 'annotated_ecg.png')


if __name__ == '__main__':
    main()
