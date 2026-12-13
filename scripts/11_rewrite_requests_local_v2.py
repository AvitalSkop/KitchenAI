"""Optional teacher-LLM rewriting with separate blind extraction, then deterministic comparison.
OpenAI-compatible chat-completions endpoint, stdlib only. Never changes Gold or split.
No calls unless --base-url, --writer-model, --validator-model and an API key are provided.
"""
import argparse, json, os, sys, time, urllib.request, urllib.error, random, math, getpass
from pathlib import Path
from collections import Counter
import _common
from kitchen_ai.knowledge_base import INGREDIENTS, DIET_RULES, lookup_dish
from kitchen_ai.units import to_base, match_ingredient
from kitchen_ai.dataset_quality import FLAVORS,TEXTURES,METHODS
from kitchen_ai.prompts import build_messages


def facts(ex):
    """Canonical facts to preserve, including zero quantities, not the answer."""
    return {"pantry":ex['pantry']|{i:0 for i in ex.get('zero_items',[])},
            "request_type":ex['request_type'],"request_kind":ex['request_kind'],"requested_dish":ex['requested_dish'],
            "servings":ex['servings'],"constraints":ex['constraints']}


def call(base, key, model, system, user, temperature, max_tokens):
    url=base.rstrip('/')+'/chat/completions'
    payload={"model":model,"messages":[{"role":"system","content":system},{"role":"user","content":user}],"temperature":temperature,"max_tokens":max_tokens}
    for attempt in range(3):
        req=urllib.request.Request(url,data=json.dumps(payload).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(req,timeout=120) as response:
                raw=json.load(response)['choices'][0]['message']['content'].strip()
            if raw.startswith('```'): raw=raw.split('\n',1)[1].rsplit('```',1)[0].strip()
            obj=json.loads(raw)
            if not isinstance(obj,dict): raise ValueError('not a JSON object')
            return obj
        except urllib.error.HTTPError as e:
            if e.code not in (408,429,500,502,503,504):
                detail=e.read().decode('utf-8',errors='replace')[:500]
                e.reason=f'{e.reason}: {detail}'
                raise
            if attempt==2: raise
            time.sleep(2**attempt)
        except (TimeoutError,urllib.error.URLError,json.JSONDecodeError):
            if attempt==2: raise
            time.sleep(2**attempt)

WRITER='''Rewrite the provided English cooking request into a natural standalone message a real user might type. You are rewriting, not answering. Preserve ALL ingredient names and exact quantities, including zero, all dietary/allergy restrictions, exclusions, soft likes/dislikes, meal, taste, texture, equipment, total AND active time, servings (absence is meaningful), specific dish or open intent. Do not invent any event, household, backstory, extra constraint, quantity, ingredient, cooking advice, answer, or implicit preference. Do not change units; numbers may be spelled out or represented as exact fractions. A maximum time is a hard upper bound: use "at most", "no more than", "within" or "or less", never "about", "roughly", "around" or "approximately". Keep total and active time distinct. Do not add greetings merely to make the message conversational. Make the sentence structure varied, natural and fluent. Prefer everyday English and natural contractions when appropriate. Avoid formulaic or awkward openings such as 'These ingredients I have', 'My inventory consists of', or 'What dish can I put together'. Vary the order of the request and the inventory; brief messages are acceptable. Do not invent a backstory. No extra text. Return JSON {"text":"..."}.'''
EXTRACTOR='''You are a blind semantic parser, not a cooking solver. Extract only facts explicitly conveyed by the text. Do not guess missing facts. A request with an ingredient list but no dish is open. Output only JSON with exactly these keys: pantry (list of {name,quantity,unit}, numeric quantity; use pcs for count; preserve zero), request_type (open/specific), requested_dish (string or null), servings (integer or null), constraints (object). Constraints keys may be diet (list of exact diet codes), exclude (list of ingredient names), likes/dislikes (soft lists), taste, texture, meal, max_time, max_active_time, method. Distinguish hard exclusions from preferences. Time means total unless explicitly hands-on. Extract max_time or max_active_time only for a stated upper bound (e.g. "within 20 minutes", "20 minutes or less", "I only have 20 minutes"). Approximate or exact-duration statements such as "about 20 minutes" or "in exactly 20 minutes" are not maximums; flag them in extra and do not convert them to a maximum. Flag any other material restriction or ambiguity with extra (list of strings); otherwise extra=[]. Use canonical vocabulary below when unambiguous. Never infer a quantity or dietary restriction. Return JSON only.\n'''
VOCAB=json.dumps({'ingredient_names':list(INGREDIENTS),'diet':list(DIET_RULES),'taste':FLAVORS,'texture':TEXTURES,'meal':['breakfast','main','dessert','snack'],'method':METHODS})
STYLES=['brief chat message','polite direct question','compact ingredient list and question','conversational request','casual lower-case message','question first, then pantry','constraints integrated into prose','short text with line breaks']

def compare(ex, parsed):
    expected=facts(ex); actual={}; issues=[]
    if set(parsed)!={'pantry','request_type','requested_dish','servings','constraints','extra'}: return ['bad extraction schema']
    if parsed['extra']!=[]: issues.append('extra or ambiguous constraint')
    if parsed['request_type']!=expected['request_type']:issues.append('request type')
    if parsed['servings']!=expected['servings']:issues.append('servings')
    dish=parsed['requested_dish']
    if expected['request_type']=='specific':
        if dish!=ex['requested_dish_text'] and dish!=ex['requested_dish'] and (not isinstance(dish,str) or lookup_dish(dish)!=(ex['request_kind'],ex['requested_dish'])):issues.append('dish')
    elif dish is not None:issues.append('unexpected dish')
    try:
        for item in parsed['pantry']:
            name=item['name']; name=name if name in INGREDIENTS else match_ingredient(name)
            if name is None or name in actual: return issues+['unknown/duplicate ingredient']
            q=item['quantity']; unit=item['unit']
            if isinstance(q,bool) or not isinstance(q,(float,int)) or not math.isfinite(q) or q<0:return issues+['quantity type']
            v=to_base(INGREDIENTS[name],q,unit)
            if v is None:return issues+['unit not convertible']
            actual[name]=v
        if actual.keys()!=expected['pantry'].keys():issues.append('inventory names')
        if any(abs(v-actual.get(k,float('inf')))>1e-6 for k,v in expected['pantry'].items()):issues.append('inventory quantities')
        def canon(c):
            out={}
            for k,v in c.items():
                if v is None or v==[]: continue
                if k in ('diet','exclude','likes','dislikes'):
                    if not isinstance(v,list):raise ValueError('expected list')
                    if k!='diet':v=[x if x in INGREDIENTS else match_ingredient(x) for x in v]
                    if None in v:raise ValueError('unknown constraint ingredient')
                    out[k]=sorted(set(v))
                else:out[k]=v
            return out
        if canon(parsed['constraints'])!=canon(expected['constraints']):issues.append('constraints')
    except (TypeError,ValueError,KeyError,AttributeError):issues.append('malformed extraction')
    return issues


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',default='data_v2');ap.add_argument('--out',default='data_v2_llm');ap.add_argument('--base-url',required=True,help='OpenAI-compatible API base URL ending in /v1');ap.add_argument('--validator-base-url',default=None,help='Separate endpoint for validator; defaults to --base-url');ap.add_argument('--writer-model',required=True);ap.add_argument('--validator-model',required=True);ap.add_argument('--limit',type=int,default=50,help='maximum VALID requests to rewrite; 0 = all');ap.add_argument('--split',choices=['train','test','all'],default='train');ap.add_argument('--key-env',default='KITCHEN_API_KEY');a=ap.parse_args()
    if a.writer_model==a.validator_model:ap.error('Use a different validator model to reduce correlated errors.')
    key=os.environ.get(a.key_env) or getpass.getpass('API key (not echoed): ')
    if not key:ap.error('API key required.')
    src=Path(a.data);out=Path(a.out)
    if src.resolve()==out.resolve() or out.exists():ap.error('Choose a NEW output directory; originals are never overwritten.')
    data=[json.loads(l) for l in (src/'all.jsonl').open(encoding='utf8')];seen={e['input_text'].strip().lower() for e in data}; rng=random.Random(2026);c=Counter();byid={}
    out.mkdir(parents=True); log=(out/'rewrite_log.jsonl').open('w',encoding='utf8')
    for e in data:
        if not e['input_valid'] or (a.split!='all' and e['split']!=a.split) or (a.limit and c['attempted']>=a.limit):continue
        c['attempted']+=1; rec={'id':e['id'],'accepted':False}
        try:
            candidate=call(a.base_url,key,a.writer_model,WRITER, json.dumps({'style':rng.choice(STYLES),'request':e['input_text'],'facts':facts(e),'surface_inventory':e.get('surface_inventory')}),temperature=0.8,max_tokens=512)['text']
            if not isinstance(candidate,str) or not candidate.strip() or len(candidate)>4000 or candidate.strip().lower() in seen:raise ValueError('empty/duplicate/too long')
            parsed=call(a.validator_base_url or a.base_url,key,a.validator_model,EXTRACTOR+VOCAB,candidate,temperature=0.0,max_tokens=1024)
            issues=compare(e,parsed);rec.update(candidate=candidate,extracted=parsed,issues=issues)
            if not issues:
                seen.add(candidate.strip().lower());e['original_input_text']=e['input_text'];e['input_text']=candidate;e['rewrite_source']='llm_verified';e['rewrite_models']=[a.writer_model,a.validator_model];e['template_ids_original']=e['template_ids'];e['template_ids']=[];rec['accepted']=True;c['accepted']+=1
            else:c['rejected']+=1
        except Exception as exc:
            rec['error']=type(exc).__name__+': '+str(exc)[:200];c['errors']+=1
            if isinstance(exc,urllib.error.HTTPError) and exc.code in (400,401,403,404):
                log.write(json.dumps(rec)+'\n');log.flush();print('Request/authentication/model/endpoint error. Aborted. Originals untouched.',file=sys.stderr);raise
        log.write(json.dumps(rec,ensure_ascii=False)+'\n');log.flush(); print(e['id'],rec['accepted'],dict(c),flush=True)
    log.close();byid={e['id']:e for e in data}
    def write(name,rows):
        with (out/name).open('w',encoding='utf8') as f:
            for e in rows:f.write(json.dumps(e,ensure_ascii=False)+'\n')
    write('all.jsonl',data)
    for split in ('train','test'):write(split+'.jsonl',[e for e in data if e['split']==split])
    for name in ('sft_train.jsonl','sft_val.jsonl','dpo_train.jsonl'):
        rows=[]
        for line in (src/name).open(encoding='utf8'):
            row=json.loads(line);row['prompt']=build_messages(byid[row['id']]['input_text']);rows.append(row)
        write(name,rows)
    (out/'rewrite_stats.json').write_text(json.dumps(dict(c),indent=2),encoding='utf8')
    print('Complete. Rejected rewrites retain their original text. Run 12_quality_report.py on this directory.')
if __name__=='__main__':main()
