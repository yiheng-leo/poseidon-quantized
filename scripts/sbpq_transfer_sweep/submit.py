import fcntl,json,subprocess,sys
from pathlib import Path
d=Path('logs/sbpq-transfer-tune-20261213-v1')
def plan(model): return json.loads((d/model/'plan.json').read_text())['rows']
def receipt(model,stage): return d/f'{model}-{stage}.job'
with (d/'submission.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 for stage in sys.argv[1:]:
  for model in ('vicon','mpp'):
   target=receipt(model,stage)
   if target.exists(): continue
   rows=[r for r in plan(model) if r['stage']==stage]
   assert rows and all(not Path(r['artifact']).exists() for r in rows)
   ids=[r['index'] for r in rows]
   assert ids==list(range(min(ids),max(ids)+1))
   cap={'fast':6,'scale':4,'shape':2,'long':2}[stage]
   wall={'fast':'01:30:00','scale':'07:00:00','shape':'07:00:00','long':'23:55:00'}[stage]
   name=f'T13-{model[0]}-{stage}'
   args=['sbatch','--parsable','--account=brics.u6abp','--partition=workq','--qos=normal','--nodes=1','--gpus=1','--cpus-per-task=8',f'--array={min(ids)}-{max(ids)}%{cap}',f'--time={wall}',f'--job-name={name}',f'--output={d}/{model}/{stage}-%A_%a.out']
   if stage!='fast':
    fast=receipt(model,'fast').read_text().strip()
    args.append(f'--dependency=afterok:{fast}_0:{fast}_1')
    args.append('--kill-on-invalid-dep=yes')
   assert not subprocess.check_output(['squeue','--me','-h','-n',name,'-o','%A'],text=True).strip()
   job=subprocess.check_output([*args,str(d/'job.sh'),model],text=True).strip().split(';')[0]
   assert job.isdigit(),job
   with target.open('x') as f:print(job,file=f)
   print('SUBMITTED',model,stage,job,ids,flush=True)
 table=['model\tstage\tjob_task\tmethod\ttarget_bits\tseed\tlambda\tinit_bits\tlr\tkappa\tsteps\tartifact\tevaluation']
 for model in ('vicon','mpp'):
  for r in plan(model):
   receipt_path=receipt(model,r['stage'])
   if receipt_path.exists():
    j=receipt_path.read_text().strip()+'_'+str(r['index'])
    fields=[model,r['stage'],j,*[r[k] for k in ('method','target_bits','seed','likelihood_scale','init_bits','learning_rate','beta_kappa','total_steps','artifact','evaluation')]]
    table.append('\t'.join(map(str,fields)))
 tmp=d/'jobs.tmp'
 tmp.write_text('\n'.join(table)+'\n');tmp.replace(d/'jobs.tsv')
