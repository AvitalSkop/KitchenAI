"""CPU audit/EDA + human review; no optional packages required."""
import argparse,json,csv,random,statistics,re
from pathlib import Path
from collections import Counter,defaultdict
import _common
from kitchen_ai.knowledge_base import INGREDIENTS
from kitchen_ai.units import to_base
from kitchen_ai.solver import resolve_request,choose_open_dish
from kitchen_ai.verifier import verify
from kitchen_ai.dataset_quality import typical_cap
from kitchen_ai.data_gen import summarize

def main():
 a=argparse.ArgumentParser();a.add_argument('--data',default='data_v2');a.add_argument('--out',default='quality_v2');a.add_argument('--review-n',type=int,default=150);a=a.parse_args();src=Path(a.data);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 data=[json.loads(l) for l in (src/'all.jsonl').open(encoding='utf8')];issues=defaultdict(list);cnt=defaultdict(Counter);groups=defaultdict(list);texts={};lengths=[];sizes=[];nc=[]
 def fail(k,e):issues[k].append(e['id'])
 for e in data:
  key=' '.join(e['input_text'].lower().split());groups[e['group_id']].append(e)
  if key in texts:fail('duplicate_text',e)
  texts[key]=e['id'];cnt['labels'][e['gold']['label']]+=1;cnt['category'][e['category']]+=1;cnt['split'][e['split']]+=1
  lengths.append(len(e['input_text'].split()));cnt['word_length_bins'][str((lengths[-1]//10)*10)]+=1
  if not verify(e,e['gold_output'])['task_success']:fail('gold_verifier',e)
  for n in e['negatives']:
   cnt['negative_types'][n['error_type']]+=1
   if verify(e,n['output'])['task_success']:fail('negative_accepted',e)
  if not e['input_valid']:continue
  p=e['pantry'];c=e['constraints'];sizes.append(len(p));nc.append(sum(len(v) if isinstance(v,list) else 1 for v in c.values()));cnt['inventory_size'][len(p)]+=1;cnt['n_constraints'][nc[-1]]+=1
  for k,v in c.items():
   cnt['constraint_fields'][k]+=1
   for x in (v if isinstance(v,list) else [v]):cnt['constraint_values'][f'{k}:{x}']+=1
  for k,v in p.items():
   cnt['ingredients'][k]+=1
   if v<=0 or v>INGREDIENTS[k].max_home+1e-6:fail('invalid_inventory_amount',e)
   if v>typical_cap(INGREDIENTS[k])+1e-6:cnt['above_typical_by_ingredient'][k]+=1
  if e.get('surface_inventory'):
   for k,x in e['surface_inventory'].items():
    cnt['unit'][x['unit']]+=1
    if 'package_size' in x:
     cnt['package_kind'][x['package_kind']]+=1
     if abs(to_base(INGREDIENTS[k],x['package_size']*x['package_fraction'],x['package_unit'])-p[k])>1e-6:fail('package_amount_mismatch',e)
    v=to_base(INGREDIENTS[k],x['quantity'],x['unit'])
    if v is None or abs(v-p[k])>1e-6:fail('surface_amount_mismatch',e)
  if e['request_type']=='specific':plan=resolve_request(e['request_kind'],e['requested_dish'],p,c,e['servings']);yes=plan.feasible
  else:plan,_=choose_open_dish(p,c,e['servings']);yes=plan is not None
  if ('yes' if yes else 'no')!=e['gold']['label']:fail('solver_label_mismatch',e)
  if yes:cnt['gold_dishes'][e['gold']['dish']]+=1
 for g,rows in groups.items():
  first=rows[0]
  for e in rows[1:]:
   if e['split']!=first['split']:fail('group_leakage',e)
   if e['pantry']!=first['pantry']:fail('sibling_pantry_changed',e)
   if 'paraphrase' in e['tags'] and (e['constraints']!=first['constraints'] or e['gold']!=first['gold']):fail('paraphrase_semantics_changed',e)
 def desc(xs):return {'min':min(xs),'median':statistics.median(xs),'mean':round(statistics.mean(xs),2),'max':max(xs)} if xs else {}
 report={'n':len(data),'groups':len(groups),'counts':{k:dict(v) for k,v in cnt.items()},'word_lengths':desc(lengths),'valid_pantry_sizes':desc(sizes),'valid_constraint_counts':desc(nc),'issues':{k:{'count':len(v),'examples':v[:30]} for k,v in issues.items()},'note':'Surface check validates recorded quantities, not independent text meaning. Recipe tags and thresholds are reference assumptions.'}
 (out/'quality_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
 with (out/'eda_counts.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['dimension','value','count']);w.writerows((k,v,n) for k,values in cnt.items() for v,n in values.items())
 rng=random.Random(17);sample=rng.sample(data,min(a.review_n,len(data)))
 with (out/'human_review.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['id','category','input','gold_output','naturalness_1_5','pantry_realism_1_5','semantic_match_0_1','label_correct_0_1','recipe_correct_0_1','notes']);w.writerows([e['id'],e['category'],e['input_text'],e['gold_output'],'','','','','',''] for e in sample)
 with (out/'random_examples.md').open('w',encoding='utf8') as f:
  for e in sample[:30]:f.write(f"### {e['id']} — {e['category']}\n\n{e['input_text']}\n\n```json\n{json.dumps(json.loads(e['gold_output']),indent=2)}\n```\n\n")
 print(json.dumps({k:v for k,v in report.items() if k!='counts'},ensure_ascii=False,indent=2));raise SystemExit(bool(issues))
if __name__=='__main__':main()
