import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

root = Path(__file__).resolve().parents[2]
OUT = root / 'outputs'
OUT.mkdir(exist_ok=True)
AUD = OUT
R = {}
cl = pd.read_csv(root/'data/experiment_1/trials.csv', float_precision='round_trip')
atm = pd.read_csv(root/'data/experiment_2/trials.csv', float_precision='round_trip')
acc = pd.read_csv(root/'data/experiment_2/accuracy.csv')
comb = pd.concat([atm.assign(Dataset='Attention', participant_combined='ATM'+atm.participant.astype(str)),
                  cl.assign(Dataset='Cognitive Load', participant_combined='CL'+cl.participant_new.astype(str))],ignore_index=True)
no1 = comb[comb.Experiment != '1-property'].copy()
comb['SignedAngle'] = comb.angle_diff_rdk1_rdk2
comb['AbsoluteAngle'] = comb.SignedAngle.abs()
comb['signed_repulsion'] = comb.corrected_error_distance * np.sign(comb.SignedAngle)
comb['rdk2_direction_360'] = comb.ori_rdk2 % 360
comb['rdk1_direction_360'] = (comb.ori_rdk2 - comb.SignedAngle) % 360
comb['raw_signed_error'] = (comb.corr_select_angle-comb.ori_rdk2+180)%360-180
comb.to_csv(OUT/'combined.csv',index=False)
for frame, key, n, count in [(cl,'participant_new',78,22519),(atm,'participant',41,19105),
                              (acc,'participant',41,19674),(comb,'participant_combined',119,41624),
                              (no1,'participant_combined',100,36115)]:
    assert len(frame)==count and frame[key].nunique()==n
    if frame is not acc:
        assert set(frame.angle_diff_rdk1_rdk2)=={-90,-60,-30,30,60,90}
assert set(acc.participant)==set(atm.participant)
assert atm.groupby(['participant','Experiment']).size().min()>=100
assert cl.groupby('participant_new').size().min()>=100
assert sorted(cl.groupby('Experiment').participant_new.nunique())==[19,19,20,20]
assert (acc.Validity.eq('valid')==acc.Congruence.eq('congruent')).all()
def wrap(x):
    return (np.asarray(x) + 180) % 360 - 180


def prep(d):
    d = d.copy()
    d['angle'] = d['angle_diff_rdk1_rdk2'].astype(int)
    d['abs'] = d['angle'].abs()
    d['side'] = np.where(d['angle'] > 0, 'positive', 'negative')
    # independent error definition: wrapped (response - RDK2)
    d['err'] = wrap(d['corr_select_angle'] - d['ori_rdk2'])
    d['rep'] = d['err'] * np.sign(d['angle'])      # repulsion-positive
    d['is_rep'] = (d['rep'] > 0).astype(float)
    return d


cl, atm, comb, no1 = map(prep, (cl, atm, comb, no1))
R['error_definition_check'] = {k: float(np.abs(v['err'] - v['corrected_error_distance']).max()) for k, v in
                               dict(cl=cl, atm=atm, comb=comb, no1=no1).items()}
R['zero_errors'] = int((comb['rep'] == 0).sum())

# ---------------- Sample counts ----------------
R['N'] = dict(CL=cl.participant_new.nunique(), CL_trials=len(cl),
              CL_by_cond=cl.groupby('Experiment').participant_new.nunique().to_dict(),
              CL_trials_by_cond=cl.groupby('Experiment').size().to_dict(),
              ATM=atm.participant.nunique(), ATM_trials=len(atm),
              ATM_by_session_trials=atm.groupby('Experiment').size().to_dict(),
              comb=comb.participant_combined.nunique(), comb_trials=len(comb),
              no1=no1.participant_combined.nunique(), no1_trials=len(no1),
              acc=acc.participant.nunique(), acc_trials=len(acc),
              acc_same_ids_as_ATM=set(acc.participant.astype(int)) == set(atm.participant.astype(int)))
# combined == CL + ATM ?
R['N']['comb_equals_CL_plus_ATM_rows'] = len(comb) == len(cl) + len(atm)
R['N']['no1_equals_comb_minus_1P'] = len(no1) == len(comb) - (comb.Experiment == '1-property').sum()
# min trials per participant-condition (QC thresholds >=100 retained)
R['N']['CL_min_trials_per_participant'] = int(cl.groupby('participant_new').size().min())
R['N']['ATM_min_trials_per_participant_session'] = int(atm.groupby(['participant', 'Experiment']).size().min())

# ---------------- Experiment 1 descriptives ----------------
# +30 deg raw signed MED by condition (participant means then group mean)
p30 = cl[cl.angle == 30].groupby(['Experiment', 'participant_new']).err.mean().groupby('Experiment').mean()
R['E1_MED_plus30_by_cond'] = p30.round(3).to_dict()
# repulsion proportion by condition: participant overall proportion then mean
fr = cl.groupby(['Experiment', 'participant_new']).is_rep.mean().groupby('Experiment').mean()
R['E1_repulsion_prop_by_cond_participant_overall'] = fr.round(4).to_dict()
fr2 = cl.groupby(['Experiment', 'participant_new', 'abs']).is_rep.mean().groupby('Experiment').mean()
R['E1_repulsion_prop_by_cond_mean_of_abs_cells'] = fr2.round(4).to_dict()

# Rebuild model input tables independently and compare to packaged audit tables
def export(mine, pkg_path, keys, vals):
    assert not mine.duplicated(keys).any()
    mine[keys+vals].to_csv(OUT/pkg_path.name,index=False)
    return len(mine)

cl['pid'] = cl.participant_new.astype(int)
t = cl.groupby(['pid', 'Experiment', 'abs']).agg(mean_signed_mre=('rep', 'mean'), repulsion_proportion=('is_rep', 'mean')).reset_index()
t = t.rename(columns={'pid': 'participant_new', 'abs': 'AbsoluteAngle'})
R['rows_CL_abs'] = export(t, AUD / 'CL_abs.csv', ['participant_new', 'Experiment', 'AbsoluteAngle'], ['mean_signed_mre', 'repulsion_proportion'])
t = cl.groupby(['pid', 'Experiment', 'angle']).err.std().reset_index().rename(columns={'pid': 'participant_new', 'angle': 'signed_angle', 'err': 'error_sd'})
R['rows_CL_precision'] = export(t, AUD / 'CL_precision.csv', ['participant_new', 'Experiment', 'signed_angle'], ['error_sd'])

atm['pid'] = atm.participant.astype(int)
atm['Validity'] = np.where(atm.Congruence == 'congruent', 'valid', 'invalid')
for fac, name in [('Experiment', 'ATM_Experiment'), ('Validity', 'ATM_Validity')]:
    t = atm.groupby(['pid', fac, 'angle']).agg(corrected_error_distance=('err', 'mean'), repulsion_proportion=('is_rep', 'mean'),
                                              error_sd=('err', 'std')).reset_index().rename(columns={'pid': 'participant', 'angle': 'signed_angle'})
    R['rows_' + name] = export(t, AUD / f'{name}.csv', ['participant', fac, 'signed_angle'], ['corrected_error_distance', 'repulsion_proportion', 'error_sd'])
ca = atm[atm.PostattQ_resp.isin(['cued', 'multiple'])]
t = ca.groupby(['pid', 'Experiment', 'PostattQ_resp', 'angle']).rep.mean().reset_index().rename(columns={'pid': 'participant', 'angle': 'signed_angle', 'rep': 'signed_repulsion'})
R['rows_ATM_attention'] = export(t, AUD / 'ATM_attention.csv', ['participant', 'Experiment', 'PostattQ_resp', 'signed_angle'], ['signed_repulsion'])
cat = atm.Category.astype(str)
for sub, name, p in [(atm, 'ATM_property_all', AUD / 'ATM_property_all.csv'),
                     (atm[atm.PostattQ_resp == 'cued'], 'ATM_property_cued', AUD / 'ATM_property_cued.csv'),
                     (atm[atm.PostattQ_resp == 'multiple'], 'ATM_property_multiple', AUD / 'ATM_property_multiple.csv')]:
    t = sub.groupby(['pid', 'Category', 'Validity', 'angle']).err.mean().reset_index().rename(columns={'pid': 'participant', 'angle': 'signed_angle', 'err': 'corrected_error_distance'})
    R['rows_' + name] = export(t, p, ['participant', 'Category', 'Validity', 'signed_angle'], ['corrected_error_distance'])
    R[name + '_counts'] = dict(participants=int(sub.pid.nunique()), trials=len(sub), cells=len(t))

# ---------------- Experiment 2 descriptives ----------------
pa = atm.PostattQ_resp.value_counts(normalize=True) * 100
R['E2_attention_pct'] = pa.round(2).to_dict()
R['E2_cued_multiple_trials'] = int(len(ca)); R['E2_cued_multiple_cells'] = int(ca.groupby(['pid', 'Experiment', 'PostattQ_resp', 'angle']).ngroups)
rare = atm[atm.PostattQ_resp.isin(['uncued', 'not attended', 'not_attended', 'none'])]
R['E2_rare_categories_present'] = sorted(atm.PostattQ_resp.unique().tolist())
R['E2_median_trials_per_cell_rare'] = float(rare.groupby(['pid', 'Experiment', 'PostattQ_resp', 'angle']).size().median()) if len(rare) else None
R['E2_median_trials_per_cell_by_category'] = atm.groupby(['pid', 'Experiment', 'PostattQ_resp', 'angle']).size().groupby(level=2).median().to_dict()
# Accuracy participant-first means
acc['pid'] = acc.participant.astype(int)
for f in ['Validity', 'Experiment']:
    m = acc.groupby(['pid', f]).corr_num.mean().unstack() * 100
    R[f'E2_accuracy_participant_first_{f}'] = m.mean().round(2).to_dict()
# Validity definition consistency: Congruence vs cued==Category in accuracy table
R['E2_accuracy_validity_matches_congruence'] = bool(((acc.Congruence == 'congruent') == (acc.Validity == 'valid')).all())
# Valid-trial proportion per session (cue predictiveness manipulation check)
R['E2_valid_proportion_by_session_MRE'] = atm.groupby('Experiment').Validity.apply(lambda s: (s == 'valid').mean()).round(4).to_dict()
R['E2_valid_proportion_by_session_accuracy'] = acc.groupby('Experiment').Validity.apply(lambda s: (s == 'valid').mean()).round(4).to_dict()
# Figure 2D CL 3-property baseline
b3 = cl[cl.Experiment == '3-properties']
R['Fig2D_3P_baseline'] = dict(participants=int(b3.participant_new.nunique()), trials=len(b3))

# ---------------- Combined analyses ----------------
def lateral(d, idcol='participant_combined'):
    cell = d.groupby([idcol, 'side', 'abs']).agg(m=('rep', 'mean'), f=('is_rep', 'mean')).reset_index()
    w = cell.pivot_table(index=[idcol, 'abs'], columns='side', values='m').dropna()
    pp = w.groupby(level=0).mean()  # participant average over 3 abs angles
    diff = pp.positive - pp.negative
    t_ = stats.ttest_rel(pp.positive, pp.negative)
    ci = stats.t.interval(0.95, len(diff) - 1, loc=diff.mean(), scale=stats.sem(diff))
    group_by_abs = w.groupby(level=1).mean()
    return dict(n_pairs=len(w), n_participants=len(pp), mean_pos=pp.positive.mean(), mean_neg=pp.negative.mean(), diff=diff.mean(),
                t=t_.statistic, df=len(diff) - 1, p=t_.pvalue, ci95=list(ci), pct_pos_gt_neg=100 * (diff > 0).mean(),
                group_means_by_abs={int(k): dict(neg=v.negative, pos=v.positive, above_identity=bool(v.positive > v.negative)) for k, v in group_by_abs.iterrows()}), cell


R['combined_laterality'], cell_all = lateral(comb)
R['no1_laterality'], _ = lateral(no1)
t = cell_all.rename(columns={'side': 'Side', 'abs': 'AbsoluteAngle', 'm': 'mean_signed_mre', 'f': 'repulsion_frequency'})
R['rows_combined_sides'] = export(t, AUD / 'combined_sides.csv', ['participant_combined', 'Side', 'AbsoluteAngle'], ['mean_signed_mre', 'repulsion_frequency'])

# Equivalence (TOST, +/-3 deg), participant mean of six signed-angle cell means of sign-normalized error
pe = comb.groupby(['Dataset', 'participant_combined', 'angle']).rep.mean().groupby(level=[0, 1]).mean()
e1, e2 = pe.loc['Cognitive Load'], pe.loc['Attention']
w = stats.ttest_ind(e1, e2, equal_var=False)
v1, v2 = e1.var(ddof=1) / len(e1), e2.var(ddof=1) / len(e2)
se = np.sqrt(v1 + v2); dfw = (v1 + v2) ** 2 / (v1 ** 2 / (len(e1) - 1) + v2 ** 2 / (len(e2) - 1))
d = e1.mean() - e2.mean()
ci90 = (d - stats.t.ppf(.95, dfw) * se, d + stats.t.ppf(.95, dfw) * se)
p_low = stats.t.sf((d + 3) / se, dfw); p_up = stats.t.cdf((d - 3) / se, dfw)
R['TOST_overall'] = dict(M_E1=e1.mean(), M_E2=e2.mean(), diff=d, welch_t=w.statistic, welch_df=dfw, welch_p=w.pvalue,
                         ci90=list(ci90), tost_p=max(p_low, p_up), n1=len(e1), n2=len(e2))
per = []
for a in sorted(comb.angle.unique()):
    x = comb[comb.angle == a].groupby(['Dataset', 'participant_combined']).rep.mean()
    a1, a2 = x.loc['Cognitive Load'], x.loc['Attention']
    v1, v2 = a1.var(ddof=1) / len(a1), a2.var(ddof=1) / len(a2); se_ = np.sqrt(v1 + v2)
    df_ = (v1 + v2) ** 2 / (v1 ** 2 / (len(a1) - 1) + v2 ** 2 / (len(a2) - 1)); dd = a1.mean() - a2.mean()
    per.append(dict(angle=int(a), diff=dd, tost_p=max(stats.t.sf((dd + 3) / se_, df_), stats.t.cdf((dd - 3) / se_, df_))))
per = pd.DataFrame(per)
from statsmodels.stats.multitest import multipletests
per['holm'] = multipletests(per.tost_p, method='holm')[1]
R['TOST_by_angle'] = per.round(6).to_dict('records')

# Decomposition per participant x signed angle
def decomp(d):
    g = d.groupby(['participant_combined', 'angle'])
    t = pd.DataFrame(dict(pR=g.is_rep.mean(), muR=g.apply(lambda x: x.rep[x.rep > 0].mean()),
                          muA=g.apply(lambda x: (-x.rep[x.rep < 0]).mean()), mre=g.rep.mean(), n=g.size())).reset_index()
    t['recon'] = t.pR * t.muR - (1 - t.pR) * t.muA
    return t


dc = decomp(comb)
R['decomp_identity_max_abs_error'] = float(np.abs(dc.recon - dc.mre).max())
R['decomp_rows'] = len(dc); R['decomp_missing_mu'] = int(dc[['muR', 'muA']].isna().any(axis=1).sum())
ols = {}
for name, f in [('frequency', 'mre ~ pR'), ('magnitude', 'mre ~ muR + muA'), ('combined', 'mre ~ pR + muR + muA'), ('exact_interaction', 'mre ~ pR*muR + pR*muA')]:
    m = smf.ols(f, data=dc).fit()
    ols[name] = dict(R2=m.rsquared, adjR2=m.rsquared_adj, coefs=m.params.round(4).to_dict(), p=m.pvalues.to_dict())
R['OLS_decomposition'] = ols
t = dc.rename(columns={'angle': 'signed_angle', 'pR': 'repulsion_frequency', 'muR': 'repulsion_magnitude', 'muA': 'attraction_magnitude', 'mre': 'real_mre'})
t['signed_angle'] = t.signed_angle
R['rows_combined_decomposition'] = export(t[['participant_combined', 'signed_angle', 'repulsion_frequency', 'repulsion_magnitude', 'attraction_magnitude', 'real_mre']],
                                              AUD / 'combined_decomposition.csv', ['participant_combined', 'signed_angle'],
                                              ['repulsion_frequency', 'repulsion_magnitude', 'attraction_magnitude', 'real_mre'])
dn = decomp(no1)
R['OLS_decomposition_no1'] = {n: smf.ols(f, data=dn).fit().rsquared for n, f in [('frequency', 'mre ~ pR'), ('magnitude', 'mre ~ muR + muA'), ('combined', 'mre ~ pR + muR + muA')]}
for ds in ['Cognitive Load', 'Attention']:
    de = decomp(comb[comb.Dataset == ds]); m = smf.ols('mre ~ pR + muR + muA', data=de).fit()
    R[f'OLS_combined_{ds}'] = dict(R2=m.rsquared, coefs=m.params.round(4).to_dict(), p=m.pvalues.to_dict())

# Precision laterality table (for R LMM) + vertical-restriction analysis
prec = comb.groupby(['participant_combined', 'Dataset', 'side', 'abs']).err.std().reset_index().rename(columns={'err': 'error_sd'})
prec.to_csv(OUT / 'combined_precision_sides.csv', index=False)
R['precision_by_dataset_mean_sd'] = comb.groupby(['Dataset', 'participant_combined', 'angle']).err.std().groupby(level=0).mean().round(3).to_dict()
dc.to_csv(OUT / 'combined_decomposition_independent.csv', index=False)
cell_all.to_csv(OUT / 'combined_sides_independent.csv', index=False)

# Vertical restriction: RDK2 direction within 85-95 deg (manuscript: "reference RDK2 motion direction to 85-95")
for col in ['ori_rdk2']:
    v = comb[(comb[col] % 360 >= 85) & (comb[col] % 360 <= 95)]
    cellv = v.groupby(['participant_combined', 'side', 'abs']).rep.mean().unstack('side').dropna()
    res = {}
    for a, g in cellv.groupby(level=1):
        tt = stats.ttest_rel(g.positive, g.negative)
        res[int(a)] = dict(n=len(g), diff=float((g.positive - g.negative).mean()), t=float(tt.statistic), p=float(tt.pvalue))
    R['vertical_85_95_' + col] = dict(trials=len(v), participants=int(v.participant_combined.nunique()), by_abs=res)

assert max(R['error_definition_check'].values()) < 1e-10
assert len(ca)==16049 and R['E2_cued_multiple_cells']==861
assert R['rows_ATM_property_all']==1476
assert len(dc)==714 and len(dn)==600
assert R['decomp_identity_max_abs_error']<1e-10
acc[['participant','Experiment','Validity','corr_num']].to_csv(OUT/'ATM_accuracy.csv',index=False)
dn.rename(columns={'angle':'signed_angle','pR':'repulsion_frequency','muR':'repulsion_magnitude','muA':'attraction_magnitude','mre':'real_mre'}).to_csv(OUT/'no1_decomposition.csv',index=False)
with (OUT/'summary.json').open('w') as file:
    json.dump(R,file,indent=2,default=lambda o:o.item())
print(R['N'])
