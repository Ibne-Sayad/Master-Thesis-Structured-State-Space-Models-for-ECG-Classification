"""Generate supervisor discussion figures from saved TEST results only.

Run with Python + Matplotlib:
    python -B thesis_results/experimental_results_analysis/scripts/generate_supervisor_meeting_plots.py
All outputs, including temporary Matplotlib configuration, stay in this folder.
No training, model loading, inference, or existing-file edits are performed.
"""
from pathlib import Path
import csv
import hashlib
import json
import math
import os
import statistics
import tempfile

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[1]
DATASETS = ('ptbxl', 'cpsc2018', 'chapman_shaoxing')
BASELINES = ('rnn', 'lstm', 'gru', 'resnet1d', 'patchtst', 'mamba')
TRANSFER_MODELS = ('gru', 'mamba', 'resnet1d')
DIRECTIONS = tuple((s, t) for s in DATASETS for t in DATASETS if s != t)
NAMES = {'rnn': 'RNN', 'lstm': 'LSTM', 'gru': 'GRU', 'resnet1d': 'ResNet1D',
         'patchtst': 'PatchTST', 'mamba': 'Mamba'}
COLORS = {'rnn': '#777777', 'lstm': '#CC79A7', 'gru': '#0072B2',
          'resnet1d': '#009E73', 'patchtst': '#E69F00', 'mamba': '#D55E00'}
SHORT = {'ptbxl': 'PTB', 'cpsc2018': 'CPSC', 'chapman_shaoxing': 'Chapman'}
EXPECTED_AVERAGES = {
    0: (0.33350376583016017, 0.34071606444888525, 0.33655934023679523),
    10: (0.47235399613827017, 0.4582244487851265, 0.47154006863096043),
    100: (0.5640004306880113, 0.5598485995444955, 0.571858983909269),
}
INPUT_HASHES = {}
PROVENANCE = []
ISSUES = []
QA = []


def read(path):
    path = ROOT / path
    raw = path.read_bytes()
    INPUT_HASHES[path] = hashlib.sha256(raw).hexdigest()
    return raw.decode('utf-8-sig')


def table(path):
    return list(csv.DictReader(read(path).splitlines()))


def document(path):
    result = json.loads(read(path))
    assert result.get('split', 'test') == 'test', path
    assert result.get('status') != 'failed', path
    v = result['test_macro_f1']
    assert isinstance(v, (int, float)) and not isinstance(v, bool)
    assert math.isfinite(v) and 0 <= v <= 1, path
    return result


def validate_data():
    baseline_table = table('thesis_results/tables/in_domain_results.csv')
    phase2_table = table('results/phase2_results_summary.csv')
    baseline = {m: [] for m in BASELINES}
    for ds in DATASETS:
        for model in BASELINES:
            path = f'runs/phase2/{ds}/{model}/test_metrics.json'
            if not (ROOT / path).is_file():
                baseline[model].append(None)
                ISSUES.append(f'Missing original baseline: {path}')
                continue
            d = document(path)
            assert d['model'] == model and d['dataset'] == ds, path
            value = float(d['test_macro_f1'])
            for rows in (baseline_table, phase2_table):
                matches = [r for r in rows if r['model'] == model and r['dataset'] == ds]
                assert len(matches) == 1, (ds, model, 'missing/duplicate table entry')
                r = matches[0]
                assert math.isclose(float(r['macro_f1']), value, abs_tol=1e-12, rel_tol=0)
                if 'model_variant' in r:
                    assert r['model_variant'] == 'phase2_default_architecture'
                    assert r['split'] == 'test' and r['artifact_path'] == path
                else:
                    assert r['metrics_path'].replace('\\', '/') == path
            baseline[model].append(value)
            PROVENANCE.append(dict(plot=1, phase='Phase 2 original default baseline', model=model,
                                   source=ds, target=ds, fraction=None, value=value, json=path))
    zero_table = table('thesis_results/tables/zero_shot_results.csv')
    ft_table = table('thesis_results/tables/fine_tuning_results.csv')
    adaptation = table('thesis_results/tables/adaptation_results.csv')
    assert len(adaptation) == 54
    transfer = {}
    for fraction in (0, 10, 100):
        transfer[fraction] = {m: [] for m in TRANSFER_MODELS}
        for s, t in DIRECTIONS:
            for model in TRANSFER_MODELS:
                if fraction == 0:
                    directory = ('runs/Phase 4.1/phase3_zero_shot/resnet1d' if model == 'resnet1d'
                                 else f'results/phase3_cross_dataset/{model}')
                    path = f'{directory}/{model}_{s}_to_{t}.json'
                else:
                    directory = ('runs/Phase 4.1/resnet1d_phase4' if model == 'resnet1d' else 'runs/phase4')
                    path = f'{directory}/{s}_to_{t}/{model}/frac_{fraction}/seed_42/test_metrics.json'
                d = document(path)
                assert d['model'] == model, path
                if fraction == 0:
                    assert d['dataset'] == t and d['split'] == 'test'
                    source_checkpoint = d['checkpoint'].replace('\\', '/')
                    assert f'/{s}/' in source_checkpoint
                    assert ('/resnet1d/' in source_checkpoint if model == 'resnet1d'
                            else f'/{model}_' in source_checkpoint)
                else:
                    assert (d['source_dataset'], d['target_dataset']) == (s, t)
                    assert d['target_fraction'] == fraction and d['random_seed'] == 42
                value = float(d['test_macro_f1'])
                for rows in (zero_table if fraction == 0 else ft_table, adaptation):
                    matches = [r for r in rows if (r['model'], r['source_dataset'], r['target_dataset'])
                               == (model, s, t) and int(float(r['fine_tuning_fraction'])) == fraction]
                    assert len(matches) == 1, (model, s, t, fraction)
                    r = matches[0]
                    assert r['split'] == 'test' and r['artifact_path'] == path
                    assert r['evaluation_regime'] == ('zero_shot' if fraction == 0 else 'fine_tuning')
                    assert math.isclose(float(r['macro_f1']), value, abs_tol=1e-12, rel_tol=0)
                transfer[fraction][model].append(value)
                PROVENANCE.append(dict(plot={0: 2, 10: 3, 100: 4}[fraction], model=model,
                                       source=s, target=t, fraction=fraction, value=value, json=path))
    averages = {m: [] for m in TRANSFER_MODELS}
    for f in (0, 10, 100):
        for index, model in enumerate(TRANSFER_MODELS):
            assert len(transfer[f][model]) == 6
            mean = statistics.mean(transfer[f][model])
            assert math.isclose(mean, EXPECTED_AVERAGES[f][index], abs_tol=1e-15, rel_tol=0)
            averages[model].append(mean)
    identities = [(p['plot'], p['model'], p['source'], p['target']) for p in PROVENANCE]
    assert len(identities) == len(set(identities))
    return baseline, transfer, averages


def chart(stem, title, categories, models, values, note, ylabel='Test Macro-F1'):
    fig, ax = plt.subplots(figsize=(13.8, 6.5), facecolor='white')
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.21, top=0.79)
    fig.suptitle(title, x=0.53, y=0.955, fontsize=15, fontweight='bold')
    count = len(models)
    spacing = 0.128 if count == 6 else 0.235
    width = spacing * 0.94
    annotations = []
    available = 0
    for i, model in enumerate(models):
        xs, ys = [], []
        for j, value in enumerate(values[model]):
            x = j + (i - (count - 1) / 2) * spacing
            if value is None:
                ax.annotate('Missing', (x, 0.015), rotation=90, ha='center', va='bottom',
                            fontsize=8, color=COLORS[model])
            else:
                xs.append(x)
                ys.append(value)
        bars = ax.bar(xs, ys, width=width, label=NAMES[model], color=COLORS[model],
                      edgecolor='white', linewidth=0.55, zorder=3)
        annotations.extend(ax.bar_label(bars, labels=[f'{v:.3f}' for v in ys],
                                        padding=5, fontsize=10))
        available += len(ys)
    ax.set_xticks(range(len(categories)), categories)
    ax.tick_params(axis='x', length=0, pad=10, labelsize=11)
    ax.set_xlim(-0.55, len(categories) - 0.45)
    ax.set_ylim(0, 0.70)
    ax.set_ylabel(ylabel, fontsize=12, labelpad=10)
    ax.set_yticks([i / 10 for i in range(8)])
    ax.set_axisbelow(True)
    ax.grid(axis='y', linewidth=0.6, color='#DEDEDE')
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#666666')
        ax.spines[side].set_linewidth(0.8)
    legend = ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.035), ncol=count,
                       frameon=False, fontsize=11, columnspacing=2.1, handlelength=1.5)
    fig.text(0.075, 0.065, note, ha='left', va='center', fontsize=10, color='#444444', linespacing=1.4)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [a.get_window_extent(renderer) for a in annotations]
    assert len(annotations) == available
    for i, box in enumerate(boxes):
        assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1)
        assert not box.overlaps(legend.get_window_extent(renderer))
        assert all(not box.overlaps(other) for other in boxes[i + 1:]), (stem, 'numeric label overlap')
    tick_boxes = [t.get_window_extent(renderer) for t in ax.get_xticklabels()]
    for i, box in enumerate(tick_boxes):
        assert all(not box.overlaps(other) for other in tick_boxes[i + 1:]), (stem, 'tick overlap')
    fig.savefig(OUT / f'{stem}.pdf', facecolor='white')
    fig.savefig(OUT / f'{stem}.png', dpi=400, facecolor='white')
    QA.append(dict(figure=stem, labeled_bars=available, numeric_label_overlaps=0,
                   png_dpi=400, y_limits=[0, 0.7]))
    plt.close(fig)


def main():
    # All validation completes before figures are created.
    baseline, transfer, averages = validate_data()
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.mplconfig_', dir=OUT) as config_dir:
        os.environ['MPLCONFIGDIR'] = config_dir
        import matplotlib
        matplotlib.use('Agg')
        global plt
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                             'pdf.fonttype': 42, 'ps.fonttype': 42,
                             'text.color': '#222222', 'axes.labelcolor': '#222222',
                             'xtick.color': '#333333', 'ytick.color': '#333333'})
        chart('01_indomain_all_models', 'In-Domain Macro-F1 Comparison Across Standalone Models',
              ['PTB-XL', 'CPSC2018', 'Chapman-Shaoxing'], BASELINES, baseline,
              'Source: Phase 2 original default-architecture baselines (runs/phase2); no later tuned results included.')
        categories = [f'{SHORT[s]} \u2192 {SHORT[t]}' for s, t in DIRECTIONS]
        chart('02_zero_shot_transfer', 'Zero-Shot Cross-Dataset Macro-F1 by Transfer Direction',
              categories, TRANSFER_MODELS, transfer[0],
              'Source: Phase 3 saved test results; selected GRU/Mamba source models and Phase 2 ResNet1D source models.')
        for fraction, stem in ((10, '03_finetuning_10_percent'), (100, '04_finetuning_100_percent')):
            chart(stem, f'Cross-Dataset Macro-F1 After Fine-Tuning with {fraction}% Target Data',
                  categories, TRANSFER_MODELS, transfer[fraction],
                  f'Source: Phase 4 saved test results; {fraction}% of target training data, seed 42. Full target validation/test partitions.')
        chart('05_average_transfer_summary', 'Average Macro-F1 Across Cross-Dataset Transfer Settings',
              ['Zero-shot', 'Fine-tuning (10%)', 'Fine-tuning (100%)'], TRANSFER_MODELS, averages,
              'Descriptive averages across six cross-dataset transfer directions; not repeated-seed statistical estimates.',
              ylabel='Average Test Macro-F1')
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in INPUT_HASHES.items())
    report = dict(status='verified', issues=ISSUES, metric='test_macro_f1',
                  purpose='Supervisor meeting discussion; no automatic thesis inclusion',
                  colors=COLORS, averages=averages, figures=QA, provenance=PROVENANCE,
                  source_files_unchanged=True,
                  input_sha256={p.relative_to(ROOT).as_posix(): v for p, v in INPUT_HASHES.items()})
    (OUT / 'data_validation.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(output=str(OUT), figures=QA, issues=ISSUES, inputs_unchanged=True), indent=2))


if __name__ == '__main__':
    main()
