from pathlib import Path
import subprocess,json,fcntl,csv,io
d=Path('logs/sbpq-transfer-tune-20261213-v1')
def take(name,args):
 p=d/(name+'.job')
 if p.is_file():return p.read_text().strip()
 assert not subprocess.check_output(['squeue','--me','-h','-n','T13-'+name,'-o','%A'],text=True).strip()
 j=subprocess.check_output(['sbatch','--parsable','--account=brics.u6abp','--partition=workq','--qos=normal','--nodes=1','--gpus=1','--cpus-per-task=8','--job-name=T13-'+name,f'--output={d}/{name}-%A_%a.out',*args],text=True).strip().split(';')[0];assert j.isdigit()
 p.write_text(j+'\n');print('SUBMITTED',name,j,flush=True);return j
with (d/'submission.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 old=d/'jobs.tsv'; table=old.read_text().splitlines()
 table=[line for line in table if len(line.split('\t'))<2 or line.split('\t')[1]!='pde']
 assert len(table)==49
 for model in ('vicon','mpp'):
  rows=json.loads((d/'pde'/model/'plan.json').read_text())['rows']
  main=json.loads((d/model/'plan.json').read_text())['rows']
  assert len(rows)==6
  for r in rows:
   anchor=next(q for q in main if q['method']==r['method'] and q['target_bits']==r['target_bits'] and q['name']=='anchor')
   for k in ('seed','total_steps','likelihood_scale','learning_rate','beta_kappa','init_bits','precision_objective','mc_sobolev_weight'):assert r[k]==anchor[k]
  pilot=(d/(model+'-fast.job')).read_text().strip()
  j=take(model+'-pde',['--array=0-5%3','--time=07:00:00','--export=ALL,SBPQ_TUNE_PDE_ARM=1',f'--dependency=afterok:{pilot}_0:{pilot}_1','--kill-on-invalid-dep=yes',str(d/'pde/job.sh'),model])
  for r in rows:table.append('\t'.join(map(str,[model,'pde',j+'_'+str(r['index']),*[r[k] for k in ('method','target_bits','seed','likelihood_scale','init_bits','learning_rate','beta_kappa','total_steps','artifact','evaluation')]])))
 temp=d/'jobs-pde.tmp';temp.write_text('\n'.join(table)+'\n');temp.replace(old)
 v=(d/'vicon-pde.job').read_text().strip(); ref=(d/'v-valid-fp.job').read_text().strip()
 state=subprocess.check_output(['sacct','-X','-nP','-j',ref,'-o','JobID,State,ExitCode'],text=True).splitlines()
 assert f'{ref}|COMPLETED|0:0' in state and len(list((d/'vicon/validation').glob('reference-*.json')))==6
 vval=take('v-valid-pde',['--array=0-5%4','--time=00:45:00',f'--dependency=aftercorr:{v}','--kill-on-invalid-dep=yes',str(d/'valid-pde.sh'),'validate-pde'])
 parents=[(d/(m+'-'+s+'.job')).read_text().strip() for m in ('v-valid','mpp') for s in ('fast','scale','shape','long','pde')]
 final=(d/'report-final.job').read_text().strip()
 subprocess.run(['scontrol','update','JobId='+final,'Dependency=afterany:'+':'.join(parents)],check=True)
 print('FINAL_DEPENDENCIES',final,parents)
