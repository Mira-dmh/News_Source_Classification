from pathlib import Path
import csv, json, hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
out=root/'report'
def readcsv(p): return list(csv.DictReader((root/p).open()))
def by(rows,key,name): return next(r for r in rows if r[key]==name)
paths=['runs/summary.csv','runs/linear_balanced_regularized_20261204/comparison.csv','runs/linear_adaptation_20261204/experiment/comparison.csv','runs/linear_formats_20261204/comparison.csv','runs/leaderboard_gap_20261204/audit_combined/ablation_results.csv','runs/leaderboard_gap_20261204/improvement/validation_results.json','runs/leaderboard_gap_20261204/improvement/test_results.json','runs/leaderboard_gap_20261204/huggingface_receipt.json','data/curated/formats_20261204/summary.json']
historical=readcsv(paths[0]); balanced=readcsv(paths[1]); adapted=readcsv(paths[2]); matched=readcsv(paths[3]);
charval=json.loads((root/paths[5]).read_text()); chartest=json.loads((root/paths[6]).read_text())
series=[]
for tag,name in [('B','baseline'),('N','ngram_nochar')]:
 r=by(historical,'run',name);series.append(dict(tag=tag,name=name,val=float(r['val_acc']),test=float(r['test_acc']),source=paths[0],precision='historical 5-decimal accuracy'))
for tag,name,rows,p in [('L','round2_c300_original',balanced,paths[1]),('A','balanced_c30_shape0p125',balanced,paths[1]),('S','sample_3_c100',adapted,paths[2]),('F','matched_1x_c100',matched,paths[3])]:
 r=by(rows,'name',name); series.append(dict(tag=tag,name=name,val=float(r['val_accuracy']),test=float(r['test_accuracy']),source=p))
series.append(dict(tag='C',name='char_c30_scale0p25',val=by(charval,'name','char_c30_scale0p25')['accuracy'],test=by(chartest,'name','char_c30_scale0p25')['accuracy'],source=paths[5:7]))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(3.35,2.35),layout='constrained')
x=list(range(len(series)))
ax.axvspan(4.65,5.35,color='#e9f3ee',zorder=0)
for metric,color,marker in [('val','#2563a6','o'),('test','#c25f25','s')]:
 y=[100*r[metric] for r in series]
 ax.plot(x,y,marker=marker,color=color,label={'val':'Validation (716)','test':'Test (727)'}[metric],lw=1.5,ms=4)
ax.set_xticks(x,[r['tag'] for r in series]);ax.set_ylim(71,90);ax.set_yticks([72,76,80,84,88]);ax.set_ylabel('Accuracy (%)');ax.set_xlabel('Model iteration (F = final submission)')
ax.grid(axis='y',alpha=.22);ax.legend(loc='lower right',frameon=False,fontsize=8)
fig.savefig(out/'figures/model_progress.pdf'); plt.close(fig)
manifest={'updated':'2026-12-04','graph':series,'source_files':{p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in paths},'protected_files':json.loads((out/'before_update.json').read_text())['protected_sha256'],'online_results':json.loads((root/paths[7]).read_text()),'limitations':['Reused validation and test, not fresh independent holdouts','Old HF upload hashes unavailable; historical identity is an inference','Local lookup ablations include public-crawl overlap','Character candidate has one more validation correct but is not promoted']}
if (out/'huggingface_dataset_publication.json').exists():
 manifest['complete_dataset']=json.loads((out/'huggingface_dataset_publication.json').read_text())
if (root/'analysis/eda_20261204/summary.json').exists():
 manifest['eda']={'summary':'analysis/eda_20261204/summary.json','sha256':hashlib.sha256((root/'analysis/eda_20261204/summary.json').read_bytes()).hexdigest(),'training_only_distributions':True}
(out/'evidence_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('Figure and evidence manifest generated from saved results.')
