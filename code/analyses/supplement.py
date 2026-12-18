from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.formula.api as smf
root = Path(__file__).resolve().parents[2]
task = pd.read_csv(root/'data/experiment_1/comparison.csv')
assert len(task)==78 and task.dprime.min()>.5
print(task.groupby('Experiment')[['accuracy','dprime']].agg(['mean','sem','size']))
acc = pd.read_csv(root/'data/experiment_2/accuracy.csv')
m = acc.groupby(['participant', 'Experiment', 'Validity']).corr_num.mean().groupby(['Experiment', 'Validity']).mean() * 100
print('S2B participant-first accuracy by session x validity:\n', m.round(2))
p = pd.read_csv(root/'outputs/combined_precision_sides.csv')
w = p.pivot_table(index=['participant_combined', 'abs'], columns='side', values='error_sd').groupby(level=0).mean()
t = stats.ttest_rel(w.positive, w.negative)
print(f'S4C overall SD diff = {(w.positive - w.negative).mean():.3f}, t({len(w) - 1}) = {t.statistic:.2f}, p = {t.pvalue:.3f}')
dc = pd.read_csv(root/'outputs/combined_decomposition_independent.csv')
dc['Dataset'] = np.where(dc.participant_combined.str.startswith('ATM'), 'ATM', 'CL')
for ds, g in dc.groupby('Dataset'):
    print('S5C', ds, {n: round(smf.ols(f, data=g).fit().rsquared, 4) for n, f in [('freq', 'mre ~ pR'), ('mag', 'mre ~ muR + muA'), ('comb', 'mre ~ pR + muR + muA')]})

# S2A, adapted from plot_postattq_percentages in 3RDK_ATM.py.
df = acc
df_plot = df.copy()
df_plot['Experiment'] = df_plot['Experiment'].astype(str)

response_order = ['cued', 'uncued', 'multiple', 'not attended']

subject_counts = (
    df_plot
    .groupby(['participant', 'Experiment', 'PostattQ_resp'])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=response_order, fill_value=0)
)

subject_percentages = (
    subject_counts
    .div(subject_counts.sum(axis=1), axis=0)
    * 100
).reset_index()

melted = subject_percentages.melt(
    id_vars=['participant', 'Experiment'],
    value_vars=response_order,
    var_name='Response_Type',
    value_name='Percentage'
)

# Summary values for plotting
summary = (
    melted
    .groupby(['Experiment', 'Response_Type'])['Percentage']
    .agg(mean='mean', sd='std', n='count')
    .reset_index()
)

assert len(subject_counts)==82 and subject_counts.to_numpy().sum()==19674
summary.to_csv(root/'outputs/S2_allocation.csv',index=False)
print(summary)
from statsmodels.stats.multitest import multipletests
c = pd.read_csv(root/'outputs/combined.csv',low_memory=False)
v = c[(c.ori_rdk2 % 360).between(85, 95)].copy()
v['abs'] = v.SignedAngle.abs(); v['side'] = np.where(v.SignedAngle > 0, 'pos', 'neg')
g = v.groupby(['participant_combined', 'abs', 'side']).signed_repulsion.agg(['mean', 'size']).unstack('side').dropna()
print('restricted trials', len(v), 'participants', v.participant_combined.nunique())
for mn in [2]:
    k = g[(g['size']['pos'] >= mn) & (g['size']['neg'] >= mn)]
    d = (k['mean']['pos'] - k['mean']['neg'])
    rows = []
    for a, x in d.groupby(level=1):
        t = stats.ttest_1samp(x, 0); rows.append((a, len(x), x.mean(), t.statistic, t.pvalue))
    holm = multipletests([r[4] for r in rows], method='holm')[1]
    pm = d.groupby(level=0).mean(); to = stats.ttest_1samp(pm, 0)
    print(f'min trials/side={mn}:', ' | '.join(f'{a}deg n={n} diff={m:.2f} t={t:.2f} p={p:.3f} holm={h:.3f}' for (a, n, m, t, p), h in zip(rows, holm)),
          f'|| participant-average: n={len(pm)} diff={pm.mean():.2f} t={to.statistic:.2f} p={to.pvalue:.3f}')

assert len(v)==1210 and len(k)==94 and len(pm)==68
assert list(d.groupby(level=1).size())==[30,36,28]
k.to_csv(root/'outputs/S4_vertical.csv')
