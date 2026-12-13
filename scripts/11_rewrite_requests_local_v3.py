"""Slot-protected local LLM paraphrasing. Values are inserted by Python, not generated.
Separate model audits the scaffold. Gold and held-out examples remain unchanged.
"""
import argparse, json, os, sys, time, urllib.request, urllib.error, random, math, getpass, re
from pathlib import Path
from collections import Counter
import _common
from kitchen_ai.knowledge_base import INGREDIENTS, DIET_RULES, lookup_dish
from kitchen_ai.units import to_base, match_ingredient
from kitchen_ai.dataset_quality import FLAVORS,TEXTURES,METHODS
from kitchen_ai.prompts import build_messages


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


TOKEN=re.compile(r'\[\[[A-Z_]+\]\]')
STYLES=['brief casual chat','polite direct question','question first, then inventory','inventory first, then question','compact message with line breaks','conversational but concise','casual lower-case message','direct practical question']
WRITER="""Write a natural English cooking request FRAME, not an answer. You receive a request type, style, and a list of required literal placeholders. Return only JSON {"text":"..."}. Copy every required placeholder EXACTLY ONCE, including its square brackets. Do not invent any other placeholder or replace any placeholder with actual facts. [[PANTRY]] will be replaced by a list of ingredient amounts, so introduce it as the complete available inventory (e.g. I've got [[PANTRY]].). [[DISH]], when present, is the exact requested dish name. [[SERVINGS]], when present, is a phrase such as 'for 4 people'; use it as part of the question. If [[SERVINGS]] is absent, don't specify any serving count. [[RULES]], when present, is one or more complete constraint sentences, so put it at a sentence boundary, with no extra punctuation attached after the placeholder. For specific intent, ask whether the named dish is feasible using only the available inventory. For open intent, ask for a recipe suggestion using only that inventory, without naming a dish. Do not add preferences, ingredients, cooking methods, time limits, amounts, examples, greetings, backstories, answers, or other facts. Natural variation in wording and order is encouraged. Do not say 'these ingredients I have'. Examples (use only the slots supplied for the current request): {"text":"Could I make [[DISH]] [[SERVINGS]] without buying anything else? I've got [[PANTRY]]. [[RULES]]"}; {"text":"I've got [[PANTRY]]. What would you make using just that?"}."""
AUDITOR="""Audit a cooking-request frame, NOT the cooking problem. The input includes the requested intent and required literal placeholders, which stand for complete inventory, exact dish, serving phrase and constraint sentences. Judge only the frame. Is it a standalone user request with the correct open/specific intent, restricted to available inventory, with all slots used in their proper grammatical and semantic roles? Does it avoid extra facts, requirements, ingredients, dish names (except the dish placeholder), quantities, assumptions, advice, or answers? Do not infer any new constraints from the slots. A specific question must ask feasibility of the dish, not simply ask for instructions. An open question must ask for suggestions, not whether a particular dish is possible. [[RULES]] must be standalone, not negated or conditional. [[PANTRY]] must describe what the user has, not what is missing or to buy. [[SERVINGS]] must describe portions, not time. Return exactly {"ok":true,"issues":[]} if all conditions hold. Otherwise return {"ok":false,"issues":["short explanation of an actual problem in the frame"]}. Do not extract the pantry, guess recipes, or invent problems. JSON only."""

def joined(items):
    items=list(items)
    return ', '.join(items[:-1])+' and '+items[-1] if len(items)>1 else (items[0] if items else '')

def inventory(ex):
    surface=ex['surface_inventory']; pantry=ex['pantry']; zeros=ex.get('zero_items',[])
    if set(surface)!=set(pantry) or set(zeros)&set(pantry): raise ValueError('inventory metadata mismatch')
    source=ex['input_text']; texts=[]
    for k, r in surface.items():
        if not math.isclose(float(r['base']),float(pantry[k]),rel_tol=0,abs_tol=1e-6): raise ValueError('surface quantity mismatch')
        texts.append(r['text'])
    texts.extend('0 '+k for k in zeros)
    # Verify every displayed amount/alias exists in the original; preserve source order and spelling.
    spans=[]
    for t in sorted(texts,key=len,reverse=True):
        matches=[m for m in re.finditer(r'(?<!\w)'+re.escape(t)+r'(?!\w)',source,re.I) if all(m.end()<=a or m.start()>=b for a,b,_ in spans)]
        if len(matches)!=1: raise ValueError('inventory span missing or ambiguous: '+t)
        m=matches[0];spans.append((m.start(),m.end(),m.group()))
    return joined([t for _,_,t in sorted(spans)])

METHOD_TEXT={'no_oven':'No oven, please.', 'no_cook':'Nothing that requires cooking or heating, please.', 'no_stovetop':'No stovetop cooking, please.', 'microwave_only':'If heating is needed, the microwave is the only option.', 'no_blender':'Please avoid using a blender.', 'no_deep_fry':'No deep-frying, please.'}
MEAL_TEXT={'breakfast':'It is for breakfast.', 'main':'I need a main course.', 'dessert':'It is for dessert.', 'snack':'I want a snack.'}

def rule_text(ex,rng):
    c=ex['constraints']; profile=ex.get('profile') or {}; out=[]
    allowed={'diet','exclude','likes','dislikes','taste','texture','meal','max_time','max_active_time','method'}
    if set(c)-allowed: raise ValueError('unknown constraint keys: '+str(set(c)-allowed))
    # Preserve explicit synthetic allergy declarations from the source profile.
    from kitchen_ai.phrasing import ALLERGEN_WORD
    allergies=profile.get('allergies',[])
    if allergies:
        out.append('I am allergic to '+joined(ALLERGEN_WORD.get(a,a) for a in allergies)+'.')
    for d in c.get('diet',[]):
        if d not in allergies:
            out.append(rng.choice(['It must be '+d+'.','Please keep it '+d+'.']))
    excludes=[x for x in c.get('exclude',[]) if x not in allergies]
    if excludes: out.append('Please leave out '+joined(excludes)+'.')
    if c.get('likes'): out.append('I really like '+joined(c['likes'])+'.')
    if c.get('dislikes'): out.append('I would prefer to avoid '+joined(c['dislikes'])+', if possible.')
    if c.get('taste'): out.append('I want something '+c['taste']+'.')
    if c.get('texture'): out.append('I would like a '+c['texture']+' texture.')
    if c.get('meal'): out.append(MEAL_TEXT[c['meal']])
    if c.get('max_time') is not None: out.append(rng.choice([f"I have at most {c['max_time']} minutes in total.",f"It needs to be ready in {c['max_time']} minutes or less, start to finish."]))
    if c.get('max_active_time') is not None: out.append(f"I can spend no more than {c['max_active_time']} minutes on hands-on prep and cooking.")
    if c.get('method'): out.append(METHOD_TEXT[c['method']])
    rng.shuffle(out)
    return ' '.join(out)

def make_slots(ex,rng):
    slots={'[[PANTRY]]':inventory(ex)}
    if ex['request_type']=='specific':
        d=ex['requested_dish_text']
        if not isinstance(d,str) or not d or d.lower() not in ex['input_text'].lower(): raise ValueError('dish surface mismatch')
        slots['[[DISH]]']=d
    elif ex['request_type']!='open': raise ValueError('unknown request type')
    n=ex['servings']
    if n is not None: slots['[[SERVINGS]]']='for '+str(n)+(' person' if n==1 else ' people')
    rules=rule_text(ex,rng)
    if rules: slots['[[RULES]]']=rules
    return slots

def check_frame(frame,slots):
    if not isinstance(frame,str) or not frame.strip() or len(frame)>600: return ['invalid frame length/type']
    if Counter(TOKEN.findall(frame))!=Counter(slots.keys()): return ['missing, duplicate or unexpected slots']
    rest=TOKEN.sub('',frame)
    if any(x in rest for x in ('[[',']]','[',']')) or re.search(r'\d',rest): return ['unexpected bracket or numeric literal']
    if '[[RULES]]' in slots:
        before,after=frame.split('[[RULES]]')
        if before.strip() and before.rstrip()[-1] not in '.?!': return ['rules not at a sentence boundary']
        if after.strip() and not re.match(r'\s+[A-Z]',after): return ['invalid text after rules']
    return []

def fill(frame,slots):
    return TOKEN.sub(lambda m:slots[m.group()],frame).strip()

def audit_response(obj):
    return set(obj)=={'ok','issues'} and obj['ok'] is True and obj['issues']==[]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',default='data_v2');ap.add_argument('--out',default='data_v2_llm');ap.add_argument('--base-url',required=True,help='OpenAI-compatible API base URL ending in /v1');ap.add_argument('--validator-base-url',default=None,help='Separate endpoint for validator; defaults to --base-url');ap.add_argument('--writer-model',required=True);ap.add_argument('--validator-model',required=True);ap.add_argument('--limit',type=int,default=50,help='maximum VALID requests to rewrite; 0 = all');ap.add_argument('--split',choices=['train','test','all'],default='train');ap.add_argument('--key-env',default='KITCHEN_API_KEY');ap.add_argument('--attempts',type=int,default=2);a=ap.parse_args()
    if a.attempts<1:ap.error('--attempts must be positive')
    if a.split!='train':ap.error('This version preserves held-out test and validation data; use --split train.')
    if a.writer_model==a.validator_model:ap.error('Use a different validator model to reduce correlated errors.')
    key=os.environ.get(a.key_env) or getpass.getpass('API key (not echoed): ')
    if not key:ap.error('API key required.')
    src=Path(a.data);out=Path(a.out)
    if src.resolve()==out.resolve() or out.exists():ap.error('Choose a NEW output directory; originals are never overwritten.')
    data=[json.loads(l) for l in (src/'all.jsonl').open(encoding='utf8')];seen={e['input_text'].strip().lower() for e in data}; rng=random.Random(2026);c=Counter();byid={}
    val_ids={json.loads(l)['id'] for l in (src/'sft_val.jsonl').open(encoding='utf8')}
    out.mkdir(parents=True); log=(out/'rewrite_log.jsonl').open('w',encoding='utf8')
    for e in data:
        if e['id'] in val_ids or not e['input_valid'] or (a.split!='all' and e['split']!=a.split) or (a.limit and c['attempted']>=a.limit):continue
        c['attempted']+=1; rec={'id':e['id'],'accepted':False}
        try:
            slots=make_slots(e,rng)
            rec['original']=e['input_text'];rec['attempts']=[]
            for trial in range(a.attempts):
                task={'request_type':e['request_type'],'style':rng.choice(STYLES),'required_slots':list(slots)}
                if trial:task['previous_problems']=issues
                obj=call(a.base_url,key,a.writer_model,WRITER,json.dumps(task),temperature=0.8,max_tokens=256)
                frame=obj.get('text');issues=check_frame(frame,slots);attempt={'frame':frame,'issues':issues}
                candidate=None
                if not issues:
                    candidate=fill(frame,slots)
                    if candidate.strip().lower() in seen:issues.append('duplicate request')
                    else:
                        verdict=call(a.validator_base_url or a.base_url,key,a.validator_model,AUDITOR,json.dumps({'request_type':e['request_type'],'required_slots':list(slots),'frame':frame}),temperature=0.0,max_tokens=192)
                        attempt['audit']=verdict
                        if not audit_response(verdict):issues.append('frame audit rejected or malformed')
                attempt['candidate']=candidate;rec['attempts'].append(attempt)
                if not issues:break
            rec.update(candidate=candidate,issues=issues)
            if not issues:
                seen.add(candidate.strip().lower());e['original_input_text']=e['input_text'];e['input_text']=candidate;e['rewrite_source']='llm_slot_protected_audited';e['rewrite_models']=[a.writer_model,a.validator_model];e['template_ids_original']=e['template_ids'];e['template_ids']=[];rec['accepted']=True;c['accepted']+=1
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
            row=json.loads(line);
            if byid[row['id']].get('rewrite_source')=='llm_slot_protected_audited':row['prompt']=build_messages(byid[row['id']]['input_text'])
            rows.append(row)
        write(name,rows)
    (out/'rewrite_stats.json').write_text(json.dumps(dict(c),indent=2),encoding='utf8')
    print('Complete. Rejected rewrites retain their original text. Run 12_quality_report.py on this directory.')
if __name__=='__main__':main()
