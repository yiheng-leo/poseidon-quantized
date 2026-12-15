import json,re,math
from pathlib import Path as P
from statistics import median
d=P(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
ref=read(P('logs/poseidon-isambard-vicon-sbpq-pair-default-v1/plan.json'))['rows']
out=[]
for model in ('vicon','mpp'):
 for row in read(d/model/'plan.json')['rows'][:6]:
  artifact=P(row['artifact']); hp=artifact/'history.json'
  if not hp.is_file():continue
  h=read(hp);assert len(h)==64
  scale=row['likelihood_scale'];bits=row['target_bits'];method=row['method'];prior_history=[]
  if model=='vicon':
   old=next(x for x in ref if x['target_bits']==bits and x['method']==method)
   prior_history=read(P(old['artifact'])/'history.json')[:64]
  elif method=='sbpq':
   k=[3,4,8].index(bits); src=P(f'logs/mpp-seed42-348-v1/sbpq-9077652_{k}.log')
   prior_history=[dict(likelihood_loss=float(l),beta_prior_loss=float(b)) for l,b in re.findall(r'\| likelihood=([\deE.+-]+) \| beta_prior=([\deE.+-]+)',src.read_text())[:64]]
  probes=[dict(step=i+1,batch=int(x['batch_index']),weighted_likelihood_grad=x['likelihood_grad_norm'],prior_grad=x['prior_grad_norm'],cosine=x['grad_cosine']) for i,x in enumerate(h) if 'prior_grad_norm' in x]
  out.append(dict(model=model,method=method,bits=bits,source=str(hp),likelihood_scale=scale,actual_bits=h[-1]['average_bits'],old_unit_scale_ratio_median_first64=(median(abs(x['likelihood_loss']/x['beta_prior_loss']) for x in prior_history) if prior_history else None),ratio_median_64=median(abs(scale*x['likelihood_loss']/x['beta_prior_loss']) for x in h),weighted_likelihood_median=median(scale*x['likelihood_loss'] for x in h),abs_prior_median=median(abs(x['beta_prior_loss']) for x in h),sampled_gradient_ratio_median=median(q['weighted_likelihood_grad']/q['prior_grad'] for q in probes if q['prior_grad']),probes=probes))
temp=d/'quick-training.tmp';temp.write_text(json.dumps(dict(complete=len(out)==12,rows=out),indent=2,allow_nan=False)+'\n');temp.replace(d/'quick-training.json')
print('HISTORIES',len(out))
