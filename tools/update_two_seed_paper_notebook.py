"""Align the two-seed notebook with the paper and add distribution-only pair bars."""

import json
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "notebooks/08_final_result_seed42_seed43.ipynb"
notebook = json.loads(PATH.read_text())
cells = notebook["cells"]


def source(index):
    return "".join(cells[index]["source"])


def set_source(index, text):
    cells[index]["source"] = dedent(text).strip() + "\n"


set_source(0, """
# Final Results: Paper-Aligned Seeds 42 and 43

The tables and figures use **only seeds 42 and 43**, at 1% poisoning, for EMBER 2018
and EMBER 2024 Win64. They reproduce the original two-seed paper means, not the newer
three-seed results. Both sampling strategies remain in the general comparisons.
The new upright paired-selector bars use **Distribution-based sampling only**.
Scalar snapshots allow rerunning after large artifact deletion. No paper assets or
three-seed notebooks are overwritten by this notebook.
""")

old = source(5)
helpers = old[:old.index("attack_df_all =")]
set_source(5, helpers + dedent('''
SNAPSHOT_ROOT = RESULTS_ROOT / 'tables' / 'final_result_seed42_seed43_seed44' / 'poison_1p'

def read_two_seed_results():
    attack = pd.read_csv(SNAPSHOT_ROOT / 'seed_level_attack.csv')
    detector = pd.read_csv(SNAPSHOT_ROOT / 'seed_level_sanitizers.csv')
    frames = []
    for frame in [attack, detector]:
        frame = frame[frame['experiment_seed'].isin([42, 43])].copy()
        frame['dataset_label'] = frame['dataset'].replace({
            'EMBER 2018': 'EMBER2018', 'EMBER 2024 Win64': 'EMBER2024 WIN64'})
        # Use the paper taxonomy, not the display labels in the source snapshot.
        frame = frame.drop(columns=['selector'], errors='ignore')
        frames.append(frame)
    assert len(frames[0]) == 64 and len(frames[1]) == 192
    assert set(frames[0]['experiment_seed']) == {42, 43}
    assert set(frames[1]['experiment_seed']) == {42, 43}
    return frames

seed_attack_source, seed_detector_source = read_two_seed_results()
keys = ['dataset_label', 'sampling_strategy', 'poison_rate_train',
        'feature_selector', 'value_selector', 'target_features']

def average_two_seeds(frame, group_keys, metric_columns):
    counts = frame.groupby(group_keys)['experiment_seed'].nunique()
    assert counts.eq(2).all(), 'Every condition must contain exactly seeds 42 and 43'
    out = frame.groupby(group_keys, as_index=False).first()
    metrics = [col for col in metric_columns if col in frame]
    means = frame.groupby(group_keys, as_index=False)[metrics].mean()
    out = out.drop(columns=metrics).merge(means, on=group_keys, validate='one_to_one')
    out['seed_count'] = 2
    out = out.drop(columns=['experiment_seed', 'seed'], errors='ignore')
    return out

attack_metrics = [col for col in seed_attack_source if col.endswith('_percent') or col.endswith('_accuracy') or col.endswith('_rate')]
attack_df = add_taxonomy(average_two_seeds(seed_attack_source, keys, attack_metrics))
detector_metrics = ['poison_recall_percent', 'clean_false_positive_rate_percent',
                    'poison_removal_precision_percent', 'removed_poisoned_rows', 'removed_clean_rows',
                    'removed_rows', 'poison_recall', 'clean_false_positive_rate']
detector_df = add_taxonomy(average_two_seeds(seed_detector_source, keys + ['defense_method'], detector_metrics))
diagnostic_df = pd.DataFrame()
print('Paper-aligned means: seeds 42 and 43 only; poison rate 1%')
print('Attack conditions:', len(attack_df), '; sanitizer conditions:', len(detector_df))
'''))

text = source(21)
text = text.replace("{42: 'Seed 42', 43: 'Seed 43'}", "{42: 'Seed 42', 43: 'Seed 43'}")
start = text.index("def classify_experiment_seed")
end = text.index("def prepare_seed_attack_data")
text = text[:start] + dedent('''
def classify_experiment_seed(frame, roots42, roots43):
    out = frame.copy()
    # Never infer seed 43 merely from a dataset root shared with seed 44.
    out['experiment_seed'] = pd.to_numeric(out.get('experiment_seed', out.get('seed')), errors='coerce')
    legacy = out['dataset_path'].isin(roots42.values())
    out.loc[legacy, 'experiment_seed'] = 42
    return out[out['experiment_seed'].isin([42, 43])].copy()

''') + text[end:]
text = text.replace("load_attack_summaries(RESULTS_ROOT)", "read_two_seed_results()[0]")
text = text.replace("load_detector_metrics(RESULTS_ROOT)", "read_two_seed_results()[1]")
set_source(21, text)

# Standardize every visible name and isolate all output paths from older exports.
replacements = {
    'CountAbsSHAP-style': 'CountAbsSHAP*',
    'CombinedSHAP-style': 'CombinedSHAP*',
    'LowShapSigned': 'LowSignedSHAP',
    'LowSHAPSigned': 'LowSignedSHAP',
    'FrequencyBounded SignedSHAP': 'FreqBoundedSigned',
    'FrequencyBoundedSignedSHAP': 'FreqBoundedSigned',
    'QuantileDistribution Q95': 'Quantile95',
    "'EMBER2018': 'EMBER2018'": "'EMBER2018': 'EMBER 2018'",
    'EMBER18': 'EMBER 2018',
    'EMBER24 Win64': 'EMBER 2024 Win64',
    "'EMBER2024 Win64'": "'EMBER 2024 Win64'",
    '"final_result"': '"final_result_seed42_seed43_paper_aligned"',
    "'final_result'": "'final_result_seed42_seed43_paper_aligned'",
    'poison_1p_seed_comparison': 'poison_1p_seed42_seed43_comparison',
}
for index in range(len(cells)):
    text = source(index)
    for before, after in replacements.items():
        text = text.replace(before, after)
    # Remove compact legacy legend labels, while retaining internal sampling keys.
    text = text.replace('"MinPopulation": "MinPop"', '"MinPopulation": "MinPopulation*"')
    text = text.replace('"CountAbsSHAP*": "CountAbs"', '"CountAbsSHAP*": "CountAbsSHAP*"')
    text = text.replace('"CombinedSHAP*": "Combined"', '"CombinedSHAP*": "CombinedSHAP*"')
    text = text.replace('"LowSignedSHAP": "LowSHAP"', '"LowSignedSHAP": "LowSignedSHAP"')
    text = text.replace('"FreqBoundedSigned": "FreqSigned"', '"FreqBoundedSigned": "FreqBoundedSigned"')
    text = text.replace('"CorrCountAbsSHAP": "CorrCount"', '"CorrCountAbsSHAP": "CorrCountAbsSHAP"')
    text = text.replace('"BenignPrototype": "BenignProto"', '"BenignPrototype": "BenignPrototype"')
    text = text.replace('"Quantile95": "Q95"', '"Quantile95": "Quantile95"')
    text = text.replace('"FreqBoundedSigned": "FrequencyBounded\\nSignedSHAP"', '"FreqBoundedSigned": "FreqBoundedSigned"')
    text = text.replace('"Quantile95": "QuantileDistribution\\n(Q95)"', '"Quantile95": "Quantile95"')
    text = text.replace("for d in ['EMBER2018', 'EMBER 2024 Win64']", "for d in ['EMBER 2018', 'EMBER 2024 Win64']")
    set_source(index, text)

# The seed-specific controls use the same dataset spelling as the paper figure.
text = source(21).replace("'EMBER2018': 'EMBER2018'", "'EMBER2018': 'EMBER 2018'")
set_source(21, text)


def append(kind, text):
    item = {'cell_type': kind, 'metadata': {}, 'source': dedent(text).strip() + '\n'}
    cells.append(item)


append('markdown', '''
## Figure: Paper-Format Two-Seed Mean ASR Versus Isolation Forest Recall

This figure uses the same generator, layout, names, and mean-only presentation as the
original paper figure. It is exported into this notebook's output folder, not `paper/`.
''')
append('code', '''
import importlib.util
figure_spec = importlib.util.spec_from_file_location('paper_mean_figure', PROJECT_ROOT / 'tools' / 'generate_mean_isolation_forest_figure.py')
paper_figure = importlib.util.module_from_spec(figure_spec)
figure_spec.loader.exec_module(paper_figure)
paper_figure.INPUT = SEED_COMPARISON_OUTPUT / 'two_seed_mean_std_effectiveness_detectability.csv'
paper_figure.OUTPUT_PDF = SEED_COMPARISON_OUTPUT / 'asr_vs_isolation_forest_recall_1p_mean_seed42_seed43.pdf'
paper_figure.OUTPUT_PNG = paper_figure.OUTPUT_PDF.with_suffix('.png')
paper_figure.DATASET_ORDER = ['EMBER 2018', 'EMBER 2024 Win64']
paper_figure.DATASET_LABELS = {dataset: dataset for dataset in paper_figure.DATASET_ORDER}
paper_figure.main()
plt.show()
plt.close('all')
display(FileLink(str(paper_figure.OUTPUT_PDF)))
''')
append('markdown', '''
## Figure: Compact ASR And Isolation Forest Recall Bars - Selector Pairs

**Distribution-based sampling only**, 1% poisoning, mean of seeds 42 and 43.
Upright bars compare ASR/evasion with Isolation Forest poison recall using the same 0-100%
scale. Each dataset has four separate panels: CountAbsSHAP/MinPopulation,
CombinedSHAP/BenignPrototype, LowSignedSHAP/FreqBoundedSigned, and
Quantile95/CorrCountAbsSHAP. These mean-only figures omit SD bars to match the paper's
compact presentation; standard deviations remain available in the tables above.
* indicates Severi-derived selectors. Each panel is also exported separately.
''')
append('code', '''
PAIR_GROUPS = [
    ('countabs_minpopulation', ['argmin_Nv_sum_abs_shap', 'min_population_new']),
    ('combined_benignprototype', ['combined_shap', 'benign_prototype']),
    ('lowsigned_freqbounded', ['low_shap_signed', 'frequency_bounded_signed_shap']),
    ('quantile95_corrcountabs', ['quantile_95', 'corr_count_abs_shap']),
]
pair_output = SEED_COMPARISON_OUTPUT / 'distribution_based_selector_pairs'
pair_output.mkdir(parents=True, exist_ok=True)
pair_rows = mean_std[mean_std.sampling_strategy.eq('distribution_based_distance')].copy()
assert len(pair_rows) == 16 and pair_rows.seed_count.eq(2).all()
pair_rows.to_csv(pair_output / 'distribution_based_two_seed_pair_metrics.csv', index=False)

def draw_pair(ax, rows, selectors):
    sub = rows.set_index('value_selector').loc[selectors]
    x = np.arange(2)
    width = 0.34
    for shift, column, color, label in [
        (-width / 2, 'asr_mean', '#4C78A8', 'ASR / evasion'),
        (width / 2, 'poison_recall_mean_isolation_forest', '#F58518', 'Poison recall')]:
        bars = ax.bar(x + shift, sub[column], width, color=color, label=label)
        ax.bar_label(bars, labels=[f'{value:.2f}' for value in sub[column]], padding=4,
                     fontsize=11, color='black')
    ax.set_xticks(x, [SEED_SELECTOR_LABELS[s] for s in selectors], fontsize=11)
    ax.set_ylim(0, 112)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_ylabel('Percent', fontsize=12)
    ax.grid(axis='x', visible=False)
    ax.grid(axis='y', alpha=0.3)
    ax.set_axisbelow(True)
    ax.tick_params(axis='y', labelsize=11)

pair_paths = []
for dataset in ['EMBER 2018', 'EMBER 2024 Win64']:
    rows = pair_rows[pair_rows.dataset.eq(dataset)]
    slug = dataset.lower().replace(' ', '_')
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharey=True)
    for ax, (pair_name, selectors) in zip(axes.flat, PAIR_GROUPS):
        draw_pair(ax, rows, selectors)
    fig.suptitle(f'{dataset}: Distribution-based sampling, 1% poisoning\\nMean of seeds 42 and 43', fontsize=17)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.035), ncol=2, fontsize=13, frameon=False)
    fig.text(0.5, 0.01, '* indicates Severi-derived selectors', ha='center', fontsize=11)
    fig.tight_layout(rect=[0, 0.09, 1, 0.94])
    for extension in ['pdf', 'png']:
        path = pair_output / f'compact_standing_asr_if_pairs_{slug}_dist_1p_seed42_seed43.{extension}'
        fig.savefig(path, dpi=240, bbox_inches='tight')
        pair_paths.append(path)
    plt.show(); plt.close(fig)
    for pair_name, selectors in PAIR_GROUPS:
        fig, ax = plt.subplots(figsize=(7.2, 5.7))
        draw_pair(ax, rows, selectors)
        ax.set_title(f'{dataset} - Distribution-based\\n1% poisoning; mean of seeds 42 and 43', fontsize=14, pad=12)
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=False, fontsize=12)
        fig.text(0.5, 0.01, '* indicates Severi-derived selectors', ha='center', fontsize=10)
        fig.tight_layout(rect=[0, 0.08, 1, 1])
        for extension in ['pdf', 'png']:
            path = pair_output / f'{pair_name}_{slug}_dist_1p_seed42_seed43.{extension}'
            fig.savefig(path, dpi=240, bbox_inches='tight')
            pair_paths.append(path)
        plt.close(fig)
for path in pair_paths:
    display(FileLink(str(path)))
''')

for index, item in enumerate(cells):
    item['id'] = f'two-seed-paper-{index:02d}'
    if item['cell_type'] == 'code':
        item['outputs'] = []
        item['execution_count'] = None
PATH.write_text(json.dumps(notebook, indent=1) + '\n')
print(PATH)
