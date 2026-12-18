"""Check saved results against manuscript targets after the documented runs."""
from pathlib import Path
import json, csv, math, zipfile
from xml.etree import ElementTree
root = Path(__file__).resolve().parents[1]
out = root/'outputs'
def close(x,y,tol):
    if not math.isclose(float(x),y,abs_tol=tol):
        raise ValueError((x,y,tol))
def model(name):
    return json.loads((out/'model_results'/f'{name}.json').read_text())
for path in (out/'model_results').glob('*.json'):
    result = model(path.stem)
    assert not result.get('error') and result['nobs']==result['input_rows']
for name,term,target in [
    ('CL_MED','Experiment',1.26),('CL_frequency','Experiment',1.067),
    ('CL_precision','signed_angle',4.13),('ATM_attention','PostattQ_resp',.003),
    ('ATM_property_all','signed_angle',181.62),
    ('ATM_MED_Experiment','signed_angle',148.85),('ATM_MED_Validity','signed_angle',141.50),
    ('ATM_frequency_Experiment','signed_angle',28.55),('ATM_frequency_Validity','signed_angle',27.36),
    ('ATM_precision_Experiment','signed_angle',1.32),('ATM_precision_Validity','signed_angle',1.44),
    ('combined_MED','Side',35.05),('combined_frequency','Side',26.15)]:
    j=model(name)
    row=next(x for x in j['anova'] if x['term']==term)
    close(row.get('F',row.get('F value')),target,.00501)
    if term=='Side':
        assert j['contrasts'][0]=='contr.sum' and row['Pr(>F)']<.001
        close(row['Df.res'],590,.01)
        expected=[1.09,1.06,1.25] if name.endswith('MED') else [.031,.036,.032]
        pairs=j['followups']['side_contrasts_holm']
        assert len(pairs)==3
        for pair,angle,value in zip(pairs,[30,60,90],expected):
            assert int(pair['AbsoluteAngle'])==angle and pair['p.value']<.01
            close(pair['estimate'],value,.005 if value>1 else .0005)
for name,f,df,p,upper in [('Predictiveness',.002,40,.967,.534909194954701),
                          ('Correctness',.178,39.96,.676,.602470606018103)]:
    def rows(file):
        with (out/'B4'/file).open() as stream:
            return [r for r in csv.DictReader(stream) if r['model']==name and r['re'].startswith('RE-B')]
    a=next(r for r in rows('anova_type3_all.csv') if r['term']=='cond' and r['ddf']=='Satterthwaite')
    ci=next(r for r in rows('condition_contrasts_95CI.csv') if r['scope'].startswith('averaged') and r['df_method']=='satterthwaite')
    close(a['F'],f,.0005)
    close(a['p'],p,.0005)
    close(a['DenDF'],df,.005)
    close(ci['upper.CL'],upper,.00001)
s=json.loads((out/'summary.json').read_text())
for key,target in zip(['frequency','magnitude','combined'],[.799,.667,.978]):
    close(s['OLS_decomposition'][key]['R2'],target,.0005)
close(s['no1_laterality']['t'],3.53,.005)
close(s['TOST_overall']['diff'],-.921,.0005)
curvature=json.loads((out/'accuracy_joint_hessian_uncertainty.json').read_text())
for key,p in [('validity',.079),('experiment',.745),('interaction',.730)]:
    value=model('ATM_model_accuracy_'+key)['coefficients'][-1]['Pr(>|z|)']
    reported=curvature['ATM_model_accuracy_'+key]['fixed'][-1]['p']
    print(key,'default summary',value,'joint Hessian',reported,'candidate',p)
    close(reported,p,.00051)
assert s['N']['acc_same_ids_as_ATM']
assert s['rows_ATM_attention']==861 and s['rows_ATM_property_all']==1476
with (out/'S4_precision.csv').open() as stream:
    close(next(csv.DictReader(stream))['F value'],.34,.005)
with zipfile.ZipFile(root/'supplementary/Supplement.docx') as z:
    text=''.join(ElementTree.fromstring(z.read('word/document.xml')).itertext())
    assert '31.86' in text and '129.54' in text
    assert len([i for i in z.namelist() if i.startswith('word/media/')])==5
print('Core numerical checks passed. Check the validation report for coverage.')
# Supplementary caption targets. S2B reports the default interaction summary.
coeff=model('ATM_model_accuracy_interaction')['coefficients']
for term,target in [('Validityvalid',.065),('Experiment80-congruent:Validityvalid',.729)]:
    close(next(r['Pr(>|z|)'] for r in coeff if r['term']==term),target,.00051)
with (out/'S2_allocation.csv').open() as f:
    rows=list(csv.DictReader(f))
    assert len(rows)==8 and all(int(r['n'])==41 for r in rows)
for kind,F,p in [('cued',53.51,.318),('multiple',55.89,.387)]:
    if kind=='cued':
        rows={r['term']:r for r in model('ATM_property_cued')['anova']}
    else:
        with (out/'S3_multiple.csv').open() as f:
            rows={r['']:r for r in csv.DictReader(f)}
    close(rows['signed_angle']['F value'],F,.00501)
    close(rows['Category:Validity:signed_angle']['Pr(>F)'],p,.00051)
assert max(x['holm'] for x in s['TOST_by_angle'])<=.005
with (out/'S4_vertical.csv').open() as f:
    matches=list(csv.reader(f))[3:]
    assert len(matches)==94 and len({x[0] for x in matches})==68
for name,target in [('mean_signed_mre',31.86),('repulsion_frequency',19.39)]:
    with (out/f'S5_{name}.csv').open() as f:
        terms={r['']:r for r in csv.DictReader(f)}
    close(terms['Side']['F value'],target,.00501)
    close(terms['Side']['DenDF'],495,.01)
    if name=='mean_signed_mre':
        close(terms['AbsoluteAngle']['F value'],129.54,.00501)
print('Supplementary targets passed for S2 through S5. S1 full scoring requires restricted data.')
