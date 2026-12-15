import json,fcntl,subprocess
from pathlib import Path
d=Path('logs/sbpq-transfer-tune-20261213-v1')
def submit(name,mode,extras,gpu=True):
 p=d/(name+'.job')
 if p.is_file():return p.read_text().strip()
 args=['sbatch','--parsable','--account=brics.u6abp','--partition=workq','--qos=normal','--nodes=1','--cpus-per-task=4','--time=00:45:00','--job-name=T13-'+name,f'--output={d}/{name}-%A_%a.out']
 if gpu:args+=['--gpus=1']
 j=subprocess.check_output([*args,*extras,str(d/'valid-job.sh'),mode],text=True).strip().split(';')[0]
 assert j.isdigit();p.write_text(j+'\n');print(name,j,flush=True);return j
with (d/'submission.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 assert (d/'validate_report.py').stat().st_size>1000 and (d/'isambard_sbpq_transfer_tune.py').is_file()
 ref=submit('v-valid-fp','reference',[])
 groups={}
 for stage in ('fast','scale','shape','long'):
  parent=(d/('vicon-'+stage+'.job')).read_text().strip()
  indices=[r['index'] for r in json.loads((d/'vicon/plan.json').read_text())['rows'] if r['stage']==stage]
  groups[stage]=submit('v-valid-'+stage,'validate',[f'--array={min(indices)}-{max(indices)}%4',f'--dependency=aftercorr:{parent},afterok:{ref}','--kill-on-invalid-dep=yes'])
 for kind in ('quick','final'):
  stages=['fast'] if kind=='quick' else list(groups)
  parents=[groups[s] for s in stages]+[(d/('mpp-'+s+'.job')).read_text().strip() for s in stages]
  submit('report-'+kind,kind,['--dependency=afterany:'+':'.join(parents)],False)
