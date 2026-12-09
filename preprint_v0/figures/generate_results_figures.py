#!/usr/bin/env python3
"""Render Results SVGs and their source data from existing workspace artifacts."""
import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as PlotPath
from matplotlib.ticker import FixedLocator, NullFormatter
from matplotlib.transforms import Affine2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / 'results'
REFERENCE = HERE.parent / 'supplementary/original_baseline_metrics.csv'
DATASETS = {'metaesi': 'MetaESI', 'deepgnhv': 'DeepGNHV', 'sagephos': 'SAGEPhos'}
BACKBONE = {'metaesi': 'ESM2', 'deepgnhv': 'ProtT5', 'sagephos': 'ESM2'}
CV_PROTOCOL = {
    'metaesi': 'Stratified pair-level folds within the 70% training partition',
    'deepgnhv': 'Stratified pair-level folds within VF1 Train after embedding-availability filtering',
    'sagephos': 'Stratified pair-level folds within release Train after sequence filtering',
}
TEST_PROTOCOL = {
    'metaesi': 'Stratified 20% holdout test for 09_all',
    'deepgnhv': 'Filtered VF1 C1Virus holdout test',
    'sagephos': 'Release holdout test after sequence filtering',
}
BACKENDS = {'autogluon': 'AutoGluon', 'sklearn': 'sklearn'}
FEATURES = {
    'metaesi': [('concat', 'Concatenated'), ('full4', 'Full4'),
                ('e3_only', 'E3-only'), ('sub_only', 'SUB-only')],
    'deepgnhv': [('concat', 'Concatenated'), ('human_only', 'Human-only'),
                 ('virus_only', 'Virus-only')],
    'sagephos': [('concat', 'Concatenated'), ('kin_only', 'Kinase-only'),
                 ('site_only', 'Site-only'), ('sub_only', 'Substrate-\nonly'),
                 ('kin_site', 'Kinase\n+ Site'), ('kin_sub', 'Kinase\n+ Substrate'),
                 ('sub_site', 'Substrate\n+ Site')],
}
PUBLISHED = {
    'metaesi': ('Common', 'Few', 'Rare'),
    'deepgnhv': ('C1Virus',),
    'sagephos': ('Warm-start',),
}
PAIR_TABLES = {
    'metaesi': ('metaesi/03_metaesi_pairs.parquet', [('e3', 'E3'), ('sub', 'Substrate')]),
    'deepgnhv': ('deepgnhv/10_deepgnhv_pairs.parquet', [('human', 'Human'), ('virus', 'Virus')]),
    'sagephos': ('sagephos/10_sagephos_pairs.parquet', [('kin_id', 'Kinase'),
                 ('sub_id', 'Substrate'), ('11_mer', 'Site (11-mer)')]),
}
INK = '#000000'
SCORE_TICKS = (0, .25, .5, .75, 1)
SCORE_LABELS = ('0', '.25', '.50', '.75', '1')
ERROR_KW = dict(ecolor='#173A59', elinewidth=.65, capsize=2, capthick=.65, zorder=3)
PUBLICATION_RAMPS = {'autogluon': ('#1767A8', '#4F9FD6'), 'sklearn': ('#79A9CC', '#9BD3F5')}
PUBLICATION_BG, PUBLICATION_GRID = '#FFFFFF', '#E6E6E6'
REFERENCE_DASH = (0, (2.5, 2))

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8,
    'axes.linewidth': .65, 'axes.edgecolor': INK, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK, 'ytick.color': INK, 'xtick.labelsize': 7.5,
    'ytick.labelsize': 8, 'hatch.linewidth': .55, 'svg.fonttype': 'none',
    'svg.hashsalt': 'handcraft-preprint-v0',
})


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def rel(path):
    return str(path.relative_to(ROOT))


@dataclass(frozen=True)
class Bar:
    values: tuple
    fold_sd: tuple


@dataclass(frozen=True)
class Scores:
    axis_context: str
    groups: list
    backends: tuple = tuple(BACKENDS)

    @property
    def height(self):
        return .78 + .33 * len(self.groups)


class Results:
    def __init__(self):
        self.summary = {}
        for split in ('train', 'test'):
            for r in read_csv(RESULTS / f'09_11_{split}_summary.csv'):
                key = (r['dataset'], split, r['experiment'], r['backend'])
                if key in self.summary or r['split'] != split:
                    raise ValueError(f'Unexpected duplicate or mislabeled row: {key}')
                self.summary[key] = r
        self.audit = []
        self.stats = []
        self.used = set()
        self.cache = {}

    def input(self, path):
        if path not in self.cache:
            self.cache[path] = read_csv(path)
        return self.cache[path]

    def record(self, figure, dataset, section, group, series, path, rows, kind, protocol,
               aggregation, partition, fields):
        values = []
        for metric, field, value in zip(('AUROC', 'AP'), fields, rows, strict=True):
            if not math.isfinite(float(value)) or not 0 <= float(value) <= 1:
                raise ValueError(f'Invalid {metric}: {path}: {value}')
            values.append(float(value))
            self.audit.append(dict(figure=figure, dataset=dataset, section=section, group=group,
                                   series=series, metric=metric,
                                   value=value, source_file=rel(path), source_field=field,
                                   source_selector=partition, value_origin=kind,
                                   evaluation_protocol=protocol, aggregation=aggregation,
                                   metric_method='ROC AUC' if metric == 'AUROC' else 'sklearn average_precision_score',
                                   source_url='', source_location='', error_type='', error_value='',
                                   ci_lower='', ci_upper=''))
        return tuple(values)

    def baseline_references(self, dataset, metric):
        field = 'AUROC' if metric == 'AUROC' else 'AUPRC'
        origin = 'figure_legend' if dataset == 'deepgnhv' else 'paper_reported'
        for benchmark in PUBLISHED[dataset]:
            row, = (r for r in self.input(REFERENCE)
                    if (r['model'], r['benchmark'], r['metric'], r['value_origin'])
                    == (DATASETS[dataset], benchmark, field, origin))
            value = float(row['value'])
            if not 0 <= value <= 1:
                raise ValueError(f'Invalid {field}: {REFERENCE}: {value}')
            self.audit.append(dict(figure=1, dataset=dataset, section='Published reference',
                                   group=benchmark, series='Original model',
                                   metric=metric if dataset == 'metaesi' else field,
                                   value=value, source_file=rel(REFERENCE), source_field=f'value ({field})',
                                   source_selector=benchmark, value_origin=origin,
                                   evaluation_protocol=row['protocol'], aggregation=row['aggregation'],
                                   metric_method=row['metric_method'], source_url=row['source_url'],
                                   source_location=row['source_location'], error_type=row['error_type'],
                                   error_value=row['error_value'], ci_lower=row['ci_lower'], ci_upper=row['ci_upper']))
            yield benchmark, value

    def internal(self, figure, dataset, section, group, experiment, backend, split):
        key = (dataset, split, experiment, backend)
        self.used.add(key)
        s = self.summary[key]
        path = RESULTS / s['source_file']
        rows = self.input(path)
        if split == 'train':
            assert s['evaluation'] == 'train_cv_oof_mean'
            assert sorted(int(r['fold']) for r in rows) == list(range(5)), path
            protocol = (f'StratifiedGroupKFold grouped by {experiment.removesuffix("_cold")} '
                        'within training-partition evaluation' if experiment.endswith('_cold') else CV_PROTOCOL[dataset])
            aggregation = 'Unweighted mean of five fold-level metrics; not pooled OOF'
            fold_metrics = [tuple(float(r[k]) for r in rows) for k in ('AUROC', 'AP')]
            values = [mean(folds) for folds in fold_metrics]
            fold_sd = tuple(stdev(folds) for folds in fold_metrics)
        else:
            assert s['evaluation'] == 'held_out_test' and len(rows) == 1
            protocol = ('Filtered VF1 C2Virus holdout test; saved VF1 concat model' if experiment == 'cold_test'
                        else TEST_PROTOCOL[dataset])
            aggregation = 'Single held-out partition'
            values = [rows[0][k] for k in ('AUROC', 'AP')]
            fold_sd = (None, None)
        for k, v in zip(('AUROC', 'AP'), values, strict=True):
            if not math.isclose(float(s[k]), float(v), rel_tol=0, abs_tol=2e-15):
                raise ValueError(f'Summary differs from raw file: {path}: {k}')
        values = self.record(figure, dataset, section, group, BACKENDS[backend], path, values,
                             'internal_cv_oof' if split == 'train' else 'internal_held_out_test',
                             protocol, aggregation, s['run_id'], ('AUROC', 'AP'))
        return values, fold_sd

    def training_cv(self):
        for (dataset, split, experiment, backend), summary in self.summary.items():
            if split != 'train':
                continue
            path = RESULTS / summary['source_file']
            rows = self.input(path)
            assert sorted(int(r['fold']) for r in rows) == list(range(5)), path
            protocol = (f'StratifiedGroupKFold grouped by {experiment.removesuffix("_cold")}'
                        if experiment.endswith('_cold') else CV_PROTOCOL[dataset])
            for metric in ('AUROC', 'AP', 'Accuracy', 'Balanced_Accuracy', 'Precision',
                           'Recall', 'Specificity', 'F1', 'MCC'):
                values = [float(r[metric]) for r in rows]
                yield dict(dataset=dataset, experiment=experiment, backend=BACKENDS[backend],
                           run_id=summary['run_id'], metric=metric, mean=mean(values),
                           sample_sd=stdev(values), n_folds=len(values), protocol=protocol,
                           source_file=rel(path))

    def endpoint_counts(self, dataset):
        file, endpoints = PAIR_TABLES[dataset]
        path = ROOT / 'data' / file
        pairs = pd.read_parquet(path, columns=['label', *(e for e, _ in endpoints)])
        if pairs['label'].isna().any() or not pairs['label'].isin([0, 1]).all():
            raise ValueError(f'Expected binary nonmissing labels: {path}')
        if not endpoints:
            n, pos = len(pairs), int(pairs.label.sum())
            self.stats.append(dict(dataset=dataset, endpoint='Overall only', frequency=n, positive=pos,
                                   positive_rate=pos/n, overall_positive_rate=pos/n, source_file=rel(path)))
            return [], pos/n
        plots = []
        for col, label in endpoints:
            # Same groupby/count/sum, null endpoint exclusion and reference line as notebook 12.
            s = pairs.groupby(col)['label'].agg(positive='sum', total='count')
            overall = s['positive'].sum() / s['total'].sum()
            s['rate'] = s['positive'] / s['total']
            plots.append((label, s, overall))
            for pos, total, rate in s.itertuples(index=False, name=None):
                self.stats.append(dict(dataset=dataset, endpoint=col, frequency=total, positive=pos,
                                       positive_rate=rate, overall_positive_rate=overall, source_file=rel(path)))
        return plots, None


def internal_groups(data, figure, ds, section, specs, *, split='test'):
    return [(label, [Bar(*data.internal(figure, ds, section, label.replace('\n', ' '),
                                      experiment, backend, split)) for backend in BACKENDS])
            for experiment, label in specs]


def publication_colors(backends, n_groups):
    return {b: LinearSegmentedColormap.from_list(b, PUBLICATION_RAMPS[b], N=n_groups) for b in backends}


SKLEARN_STROKE = 1.6
VERTICAL_OUTLINE = PlotPath(((0, 0), (0, 1), (1, 1), (1, 0)))
HORIZONTAL_OUTLINE = PlotPath(VERTICAL_OUTLINE.vertices[:, ::-1])


def bar_style(backend, color):
    return dict(facecolor=(*color[:3], .3 if backend == 'sklearn' else .8), edgecolor='none')


def add_bar_outline(ax, bar, color, path):
    ax.add_artist(PathPatch(path, transform=bar.get_transform(), facecolor='none',
                            edgecolor=color, linewidth=SKLEARN_STROKE, zorder=bar.get_zorder()))


def figure_legend(fig, *, loc='upper center', outline=VERTICAL_OUTLINE, **kwargs):
    colors = publication_colors(BACKENDS, 3)
    auto_color, sk_color = (colors[b](1) for b in BACKENDS)
    solid = Patch(label=BACKENDS['autogluon'], **bar_style('autogluon', auto_color))
    outlined = Patch(label=BACKENDS['sklearn'], facecolor=(*sk_color[:3], .3),
                     edgecolor=sk_color, linewidth=SKLEARN_STROKE)

    def legend_outline(*, xdescent, ydescent, width, height, **_):
        transform = Affine2D().scale(width, height).translate(-xdescent, -ydescent)
        return PathPatch(outline.transformed(transform))

    fig.legend(handles=[solid, outlined], loc=loc, frameon=False, fontsize=8,
               ncols=2, labelcolor=INK, handler_map={outlined: HandlerPatch(patch_func=legend_outline)}, **kwargs)


def style_axes(ax, grid_axis):
    ax.set_facecolor(PUBLICATION_BG)
    ax.tick_params(length=0, pad=3, labelcolor=INK)
    ax.spines[:].set_visible(False)
    ax.grid(axis=grid_axis, color=PUBLICATION_GRID, linewidth=.4)
    ax.set_axisbelow(True)


def label_panel(fig, panel, letter, *, x=.045):
    fig.text(x, panel.get_position(fig).y1 + .07 / fig.get_figheight(),
             letter, fontsize=10, fontweight='bold', color=INK)


def draw_comparison(data, fig, panel, ds):
    context = f'Frozen {BACKBONE[ds]} · holdout test'
    groups = internal_groups(data, 1, ds, context, FEATURES[ds])
    colors = publication_colors(BACKENDS, len(groups))
    grid = panel.subgridspec(2, 1, hspace=.31)
    for metric, label in enumerate(('AUROC', 'AP')):
        ax = fig.add_subplot(grid[metric])
        positions = list(range(len(groups)))
        ax.set(xlim=(-.5, len(groups)-.5), ylim=(0, 1.04), ylabel=label,
               yticks=SCORE_TICKS, yticklabels=SCORE_LABELS, xticks=positions,
               xticklabels=[label for label, _ in groups] if metric else [''] * len(positions))
        style_axes(ax, 'y')
        suffix = {'deepgnhv': ' · AUPRC (trapezoid)', 'sagephos': ' · AUPRC (AP-style)'}.get(ds, '') if label == 'AP' else ''
        previous_y = -math.inf
        for benchmark, value in sorted(data.baseline_references(ds, label), key=lambda ref: ref[1]):
            ax.axhline(value, color='#AAB4BE', linestyle=REFERENCE_DASH, linewidth=.85, zorder=1)
            y = max(value, previous_y + .11)
            ax.annotate(f'{benchmark} {value:.3f}{suffix}', xy=(1, y), xycoords=ax.get_yaxis_transform(),
                        xytext=(5, 0), textcoords='offset points', color=INK, fontsize=7.2, va='center',
                        annotation_clip=False)
            previous_y = y
        for i, (_, bars) in enumerate(groups):
            for j, (backend, bar) in enumerate(zip(BACKENDS, bars, strict=True)):
                value = bar.values[metric]
                x = i + (j-.5)*.42
                assert bar.fold_sd[metric] is None
                color = colors[backend](i)
                rect, = ax.bar(x, value, width=.36, zorder=2, **bar_style(backend, color))
                if backend == 'sklearn':
                    add_bar_outline(ax, rect, color, VERTICAL_OUTLINE)
                ax.text(x, value+.025, f'{value:.3f}', ha='center', va='bottom', fontsize=6.4,
                        color=INK, zorder=4)


def draw_baseline(data, out):
    fig = plt.figure(figsize=(13.4, 8), facecolor=PUBLICATION_BG)
    figure_legend(fig, loc='lower right', bbox_to_anchor=(.985, .105))
    top = fig.add_gridspec(1, 2, left=.075, right=.81, bottom=.54, top=.95,
                           width_ratios=(len(FEATURES['metaesi']), len(FEATURES['deepgnhv'])), wspace=.48)
    a, b = top[0], top[1]
    a_box, b_box = (panel.get_position(fig) for panel in (a, b))
    half_gap = (b_box.x0 - a_box.x1) / 2
    c = fig.add_gridspec(1, 1, left=a_box.x0 + half_gap, right=b_box.x1 - half_gap,
                         bottom=.075, top=.48)[0]
    for letter, ds, panel, left in zip('abc', DATASETS, (a, b, c), (a_box.x0, b_box.x0, a_box.x0), strict=True):
        label_panel(fig, panel, letter, x=left - .02)
        draw_comparison(data, fig, panel, ds)
    save_svg(fig, out)


def prior(data, ds):
    plots, prevalence = data.endpoint_counts(ds)
    section = 'Holdout test'
    groups = internal_groups(data, 2, ds, section,
                             [('prior', 'Endpoint prior'), ('prior_loo', 'Prior + training LOO'),
                              ('concat', f'Frozen {BACKBONE[ds]} + predictor')])
    return (plots, prevalence), Scores(section, groups)


def cold_start(data):
    section = 'Training CV'
    metaesi = internal_groups(data, 'S1', 'metaesi', section,
                             [('concat', 'Warm: pair-stratified'), ('e3_cold', 'E3-cold: E3-grouped'),
                              ('sub_cold', 'SUB-cold: SUB-grouped')], split='train')
    section = 'VF1 holdout test'
    deepgnhv = [(label, [Bar(*data.internal('S1', 'deepgnhv', section, label, key, 'autogluon', 'test'))])
                for key, label in [('concat', 'C1Virus (warm)'), ('cold_test', 'C2Virus (virus-cold)')]]
    return Scores('Training CV', metaesi), Scores(section, deepgnhv, ('autogluon',))


def draw_scores(fig, grid, section):
    subgrid = grid.subgridspec(3, 2, height_ratios=(.35, section.height-.78, .43), wspace=.26, hspace=0)
    colors = publication_colors(section.backends, len(section.groups))
    for m, metric in enumerate(('AUROC', 'AP')):
        ax = fig.add_subplot(subgrid[1, m])
        for idx, (_, bars) in enumerate(section.groups):
            width = min(.52, .73 / len(bars))
            for j, (backend, bar) in enumerate(zip(section.backends, bars, strict=True)):
                y = idx + (j - (len(bars)-1)/2) * width
                v = bar.values[m]
                sd = bar.fold_sd[m]
                color = colors[backend](idx)
                rect, = ax.barh(y, v, height=.85*width, zorder=2, xerr=sd, error_kw=ERROR_KW,
                                **bar_style(backend, color))
                if backend == 'sklearn':
                    add_bar_outline(ax, rect, color, HORIZONTAL_OUTLINE)
                ax.text(v+(sd or 0)+.016, y, f'{v:.3f}', fontsize=7, va='center', color=INK, zorder=4)
        ax.set(xlim=(0, 1.13), ylim=(len(section.groups)-.5, -.5), xticks=SCORE_TICKS,
               xticklabels=SCORE_LABELS, yticks=range(len(section.groups)),
               yticklabels=[label for label, _ in section.groups] if m == 0 else ['']*len(section.groups),
               xlabel=f'{metric} ({section.axis_context})')
        style_axes(ax, 'x')


def draw_pair_stats(fig, grid, block):
    plots, prevalence = block
    if not plots:
        subgrid = grid.subgridspec(1, 3, wspace=.38)
        ax = fig.add_subplot(subgrid[0, 0])
        ax.bar(0, prevalence, width=.30, color=PUBLICATION_RAMPS['autogluon'][0], edgecolor='none', zorder=2)
        ax.set(xlim=(-.5, .5), ylim=(0, 1), yticks=SCORE_TICKS, yticklabels=SCORE_LABELS,
               xticks=[0], xticklabels=['Overall'], ylabel='Positive rate')
        style_axes(ax, 'y')
        return
    subgrid = grid.subgridspec(1, len(plots), wspace=.38)
    for i, (name, stats, overall) in enumerate(plots):
        ax = fig.add_subplot(subgrid[0, i])
        ax.axhline(overall, color='#8CB8D8', linestyle=REFERENCE_DASH, linewidth=.85, zorder=1)
        ax.scatter(stats['total'], stats['rate'], s=8, alpha=.40, color='#3477A0', linewidths=0, zorder=2)
        ax.set(xscale='log', ylim=(-.05, 1.05), yticks=(0, .5, 1), xlabel=f'{name}\nEndpoint frequency')
        style_axes(ax, 'y')
        lo, hi = map(math.log10, ax.get_xlim())
        ax.xaxis.set_major_locator(FixedLocator([10.**k for k in range(math.ceil(lo), math.floor(hi)+1)]))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(labelsize=7)
        if i == 0:
            ax.set_ylabel('Positive rate')
        else:
            ax.tick_params(labelleft=False)


def draw_prior(data, out):
    fig = plt.figure(figsize=(13.4, 8.2), facecolor=PUBLICATION_BG)
    figure_legend(fig, loc='lower right', outline=HORIZONTAL_OUTLINE)
    grid = fig.add_gridspec(3, 2, left=.075, right=.98, bottom=.075, top=.95,
                           width_ratios=(.85, 1), wspace=.43, hspace=.36)
    for i, ds in enumerate(DATASETS):
        distribution, scores = prior(data, ds)
        label_panel(fig, grid[i, 0], 'abc'[i])
        draw_pair_stats(fig, grid[i, 0], distribution)
        label_panel(fig, grid[i, 1], 'def'[i], x=grid[i, 1].get_position(fig).x0 - .09)
        draw_scores(fig, grid[i, 1], scores)
    save_svg(fig, out)


def draw_cold_start(data, out):
    sections = cold_start(data)
    fig = plt.figure(figsize=(8.4, 5.6), facecolor=PUBLICATION_BG)
    figure_legend(fig, outline=HORIZONTAL_OUTLINE)
    grid = fig.add_gridspec(2, 1, left=.25, right=.96, bottom=.07, top=.94, hspace=.3,
                           height_ratios=[scores.height for scores in sections])
    for i, scores in enumerate(sections):
        label_panel(fig, grid[i], 'ab'[i])
        draw_scores(fig, grid[i], scores)
    save_svg(fig, out)


def save_svg(fig, out):
    # Check actual text geometry with the renderer, not just GridSpec allocations.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text()]
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in texts]
    for j, (text, box) in enumerate(boxes):
        if not (box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.bbox.x1 and box.y1 <= fig.bbox.y1):
            raise ValueError(f'{out.name}: clipped text {text!r}: {box}')
        for other, b in boxes[:j]:
            if min(box.x1, b.x1)-max(box.x0, b.x0) > 1.5 and min(box.y1, b.y1)-max(box.y0, b.y0) > 1.5:
                raise ValueError(f'{out.name}: overlapping text {text!r} and {other!r}')
    fig.savefig(out, metadata={'Date': None})
    plt.close(fig)


def write_table(path, rows):
    rows = list(rows)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE)
    parser.add_argument('--supplementary-out', type=Path,
                        help='Supplementary output path (default: sibling supplementary of --out)')
    args = parser.parse_args()
    out = args.out
    supplementary = args.supplementary_out or out.parent / 'supplementary'
    out.mkdir(parents=True, exist_ok=True)
    supplementary.mkdir(parents=True, exist_ok=True)
    data = Results()
    draw_baseline(data, out / 'fig1.svg')
    draw_prior(data, out / 'fig2.svg')
    draw_cold_start(data, supplementary / 'figs1.svg')
    expected = {k for k in data.summary if k[1] == 'test' or
                (k[:2] == ('metaesi', 'train') and k[2] in ('concat', 'e3_cold', 'sub_cold'))}
    if data.used != expected:
        raise ValueError(f'Unexpected coverage: missing={expected-data.used}, extra={data.used-expected}')
    write_table(supplementary / 'figure_performance_data.csv', data.audit)
    write_table(supplementary / 'figure_endpoint_statistics.csv', data.stats)
    write_table(supplementary / 'train_cv_mean_sd.csv', data.training_cv())


if __name__ == '__main__':
    main()
