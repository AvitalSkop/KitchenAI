"""Slot-protected local LLM paraphrasing. Values are inserted by Python, not generated.
Separate model audits the scaffold. Gold and held-out examples remain unchanged.
"""
import argparse, json, os, sys, time, urllib.request, urllib.error, random, math, getpass, re, hashlib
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
STYLES=[
 'Lead with a short goal or question; list the available inventory afterward.',
 'Start by describing what is on hand; finish with a short question.',
 'Lead with the constraint sentences when present, then the inventory and question.',
 'Use a direct feasibility question or suggestion request, then a separate inventory sentence.',
 'Use a concise text-message style, without greetings or backstory.',
 'Write a polite, conversational request with a natural transition between the inventory and question.',
 'Use a multiline message with a separate inventory line and a separate question.',
 'Use a compact, informal question and an inventory sentence; vary the opening and verbs.',
]
WRITER="""Rewrite the example frame into a natural English cooking request, not an answer. Return only JSON {"text":"..."}. Copy each placeholder in the supplied example EXACTLY ONCE; never add another placeholder or replace one with real facts. The pantry placeholder is a list of ingredients and amounts. A servings placeholder, when present, already includes 'for'; never write 'for' immediately before it. Never require the user to use every ingredient; using only the available ingredients does not mean using all of them. A rules placeholder, when present, is a complete set of sentences; do not attach punctuation to it. Ask the same question as the example, using only the available ingredients. Vary the phrasing or sentence order, not the facts or intent. Speak in the first person as the user who owns the ingredients; never say that the assistant owns them. The servings slot includes the complete phrase, including person or people. For a specific dish, ask about that exact dish, never something similar or an alternative. Do not invent details, greetings, advice, or a named dish. Follow the examples with the same exact required placeholders."""

# Examples are assembled for the actual slot signature, rather than teaching
# mutually incompatible signatures in one prompt. No factual values are generated.
SPECIFIC_QUESTIONS = [
    "Do I have enough to make [[DISH]]{srv}?",
    "Would these ingredients work for [[DISH]]{srv}?",
    "Can I make [[DISH]]{srv} with what I've got?",
    "Is [[DISH]]{srv} doable with just this?",
    "I'd like to make [[DISH]]{srv}. Is anything missing?",
    "Would it be possible to make [[DISH]]{srv} using only these ingredients?",
    "Can you tell me if I've got everything I need for [[DISH]]{srv}?",
    "I'm thinking of making [[DISH]]{srv}. Would what I have be enough?",
]
OPEN_QUESTIONS = [
    "What can I make{srv} with just this?",
    "Any ideas for something I can cook{srv} using only these ingredients?",
    "What would you suggest making{srv} with what I've got?",
    "Can you suggest a recipe{srv} that only uses what I have?",
    "What could I cook{srv} without needing anything else?",
    "I'd like a recipe{srv} using just what I've got. Any suggestions?",
    "Is there anything I can make{srv} with these ingredients?",
    "What are my options{srv} if I use only this?",
]
INVENTORY_INTROS = ["I've got [[PANTRY]].", "Here's what I have: [[PANTRY]].", "I only have [[PANTRY]].", "Available ingredients: [[PANTRY]].", "This is what I have on hand: [[PANTRY]].", "At the moment I have [[PANTRY]]."]

def matched_examples(slots, rng):
    questions = SPECIFIC_QUESTIONS if '[[DISH]]' in slots else OPEN_QUESTIONS
    srv = ' [[SERVINGS]]' if '[[SERVINGS]]' in slots else ''
    out = []
    for q, inv in zip(rng.sample(questions, 3), rng.sample(INVENTORY_INTROS, 3)):
        q = q.format(srv=srv)
        parts = [q, inv] if len(out) % 2 else [inv, q]
        if '[[RULES]]' in slots:
            parts.insert(0 if len(out) == 1 else len(parts), '[[RULES]]')
        example = ' '.join(parts)
        if check_frame(example, slots):
            raise ValueError('internal invalid example: ' + example)
        out.append(example)
    return out

AUDITOR="""You are checking a rewritten cooking request, not solving the cooking problem. Compare original and candidate, and inspect the placeholder frame if helpful. Return exactly {"ok":true,"issues":[]} if the candidate is grammatical, self-contained, asks the same kind of question (specific dish feasibility or open suggestion), includes the same inventory, quantities, serving count, dietary requirements, exclusions, preferences, time and method constraints, and adds no new facts. Treat the inventory-only condition as the task's scope. A request for a suggestion and a serving count are compatible. Do not treat listed but excluded ingredients as a contradiction. Do not infer rules from ingredients or dish names. Distinguish soft preferences from strict prohibitions, total time from active time, and maximum time from an approximation. A genuine change such as dinner becoming lunch is not equivalent. Judge only actual differences; do not solve the recipe or guess missing ingredients. If any problem exists, return {"ok":false,"issues":["specific observable problem"]}. JSON only."""

def frame_key(frame):
    return ' '.join(re.sub(r'[^a-z0-9_\s]', '', frame.lower()).split())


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
    if c.get('meal'):
        from kitchen_ai.phrasing import MEAL
        source=ex['input_text']
        variants=MEAL.get(c['meal'],[])
        match=next((m for v in sorted(variants,key=len,reverse=True) if (m:=re.search(re.escape(v),source,re.I))),None)
        if match:
            text=match.group();out.append(text[:1].upper()+text[1:])
        else:out.append(MEAL_TEXT[c['meal']])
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

def normalize_frame(frame):
    if not isinstance(frame, str):
        return frame
    frame = re.sub(r'\bfor\s+(?=\[\[SERVINGS\]\])', '', frame, flags=re.I)
    frame = re.sub(r'(\[\[SERVINGS\]\])\s+(?:people|persons?|servings?|portions?)\b', r'\1', frame, flags=re.I)
    return re.sub(r'(\[\[RULES\]\])\.(?=\s|$)', r'\1', frame)


def check_frame(frame,slots):
    if not isinstance(frame,str) or not frame.strip() or len(frame)>600: return ['invalid frame length/type']
    if Counter(TOKEN.findall(frame))!=Counter(slots.keys()): return ['missing, duplicate or unexpected slots']
    rest=TOKEN.sub('',frame)
    if re.search(r"\b(?:you\s+(?:have|own|possess|got)|you've\s+got|you\s+can\s+find|your\s+(?:pantry|ingredients|inventory|fridge|cupboard))\b", rest, re.I):
        return ['inventory belongs to user, not assistant']
    if re.search(r"\b(?:can|could|would|will)\s+you\s+(?:make|cook|prepare|whip\s+up|put\s+together)\b", rest, re.I):
        return ['asks assistant to cook rather than assess feasibility']
    if re.search(r"\[\[SERVINGS\]\]\s+(?:people|persons?|servings?|portions?|guests?|adults?)\b", frame, re.I):
        return ['duplicate serving unit']
    if '[[DISH]]' in slots and re.search(r"\b(?:similar\s+to|something\s+like|inspired\s+by|alternative\s+to|instead\s+of|version\s+of)\s+(?:(?:a|an|the)\s+)?\[\[DISH\]\]", frame, re.I):
        return ['specific dish changed to approximation or alternative']
    # Conservative guard: do not change a pantry-only task into a use-everything task.
    if re.search(r"\b(?:use|uses|using|include|includes|including|incorporate|incorporates|incorporating|utilize|utilizes|utilizing)\s+(?:up\s+)?(?:all\b|every\b|everything\b)", rest, re.I):
        return ['requires all ingredients or ambiguous all-ingredient wording']
    if re.search(r"\b(?:all|every)\s+(?:of\s+)?(?:these|the|my|those|available)\s+ingredients\b", rest, re.I):
        return ['requires all ingredients or ambiguous all-ingredient wording']
    if any(x in rest for x in ('[[',']]','[',']')) or re.search(r'\d',rest): return ['unexpected bracket or numeric literal']
    if re.search(r'\b(?:in|inside|within)\s+\[\[PANTRY\]\]',frame,re.I): return ['inventory is not a location']
    if re.search(r'[.?!]\s*\[\[SERVINGS\]\]',frame): return ['servings must be attached before sentence punctuation']
    if '[[RULES]]' in slots:
        before,after=frame.split('[[RULES]]')
        if before.strip() and before.rstrip()[-1] not in '.?!': return ['rules not at a sentence boundary']
        if after.strip() and not re.match(r'\s+[A-Z]',after): return ['invalid text after rules']
    return []

def fill(frame,slots):
    return TOKEN.sub(lambda m:slots[m.group()],frame).strip()

def audit_response(obj):
    return set(obj)=={'ok','issues'} and obj['ok'] is True and obj['issues']==[]

def mark_accepted(e, candidate, models):
    e['original_input_text']=e['input_text'];e['input_text']=candidate
    e['rewrite_source']='llm_slot_protected_audited';e['rewrite_models']=models
    e['template_ids_original']=e['template_ids'];e['template_ids']=[]


def read_checkpoint(path):
    # A hard termination can leave only the final JSON record incomplete.
    with path.open('r+b') as f:
        while True:
            pos=f.tell();line=f.readline()
            if not line:break
            try: row=json.loads(line)
            except (ValueError, UnicodeError):
                if f.read(1):raise ValueError('Corrupt checkpoint before final line')
                f.seek(pos);f.truncate();break
            if not line.endswith(b'\n'):
                f.seek(0,2);f.write(b'\n')
            yield row


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',default='data_v2');ap.add_argument('--out',default='data_v2_llm');ap.add_argument('--base-url',required=True,help='OpenAI-compatible API base URL ending in /v1');ap.add_argument('--validator-base-url',default=None,help='Separate endpoint for validator; defaults to --base-url');ap.add_argument('--writer-model',required=True);ap.add_argument('--validator-model',required=True);ap.add_argument('--limit',type=int,default=50,help='maximum VALID requests to rewrite; 0 = all');ap.add_argument('--split',choices=['train','test','all'],default='train');ap.add_argument('--key-env',default='KITCHEN_API_KEY');ap.add_argument('--attempts',type=int,default=2);ap.add_argument('--seed',type=int,default=2026);ap.add_argument('--max-frame-repeats',type=int,default=0,help='optional repetition cap; default reports diversity without rejecting repeated frames');ap.add_argument('--resume',action='store_true',help='Continue the same output run from its checkpoint log');a=ap.parse_args()
    if a.limit<0 or a.max_frame_repeats<0:ap.error('limit and max-frame-repeats must be nonnegative')
    if a.attempts<1:ap.error('--attempts must be positive')
    if a.split!='train':ap.error('This version preserves held-out test and validation data; use --split train.')
    if a.writer_model==a.validator_model:ap.error('Use a different validator model to reduce correlated errors.')
    key=os.environ.get(a.key_env) or getpass.getpass('API key (not echoed): ')
    if not key:ap.error('API key required.')
    src=Path(a.data);out=Path(a.out)
    if src.resolve()==out.resolve():ap.error('Output cannot be the source.')
    if out.exists()!=a.resume:ap.error('Use a new output directory, or --resume for an existing run.')
    data=[json.loads(l) for l in (src/'all.jsonl').open(encoding='utf8')];seen={e['input_text'].strip().lower() for e in data}; rng=random.Random(a.seed);c=Counter();byid={};frame_counts=Counter();used_frames={}
    val_ids={json.loads(l)['id'] for l in (src/'sft_val.jsonl').open(encoding='utf8')}
    eligible=[e for e in data if e['id'] not in val_ids and e['input_valid'] and e['split']==a.split]
    # Interleave categories for pilot coverage; full run uses a shuffled order.
    rng.shuffle(eligible)
    if a.limit:
        buckets={}
        for e in eligible:buckets.setdefault(e['category'],[]).append(e)
        selected=[]
        while len(selected)<a.limit and any(buckets.values()):
            for k in sorted(buckets):
                if buckets[k] and len(selected)<a.limit:selected.append(buckets[k].pop())
    else:selected=eligible
    manifest={k:v for k,v in vars(a).items() if k!='resume'}
    manifest['data_hashes']={name:hashlib.sha256((src/name).read_bytes()).hexdigest() for name in ('all.jsonl','sft_val.jsonl','sft_train.jsonl','dpo_train.jsonl')}
    manifest['script_hash']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest['selected_ids']=[e['id'] for e in selected]
    manifest_path=out/'run_manifest.json';log_path=out/'rewrite_log.jsonl'
    done=set();selected_byid={e['id']:e for e in selected}
    if a.resume:
        if json.loads(manifest_path.read_text(encoding='utf8'))!=manifest:ap.error('Resume configuration/source/script differs from the original run.')
        for row in read_checkpoint(log_path):
            rid=row['id']
            if rid not in selected_byid or rid in done:raise ValueError('Unexpected or duplicate checkpoint id: '+rid)
            e=selected_byid[rid]
            if row.get('original',e['input_text'])!=e['input_text']:raise ValueError('Checkpoint original mismatch: '+rid)
            c['attempted']+=1
            if row['accepted']:
                candidate=row['candidate'];frame=row['attempts'][-1]['frame'];fk=frame_key(frame)
                if candidate.strip().lower() in seen:raise ValueError('Duplicate checkpoint candidate: '+rid)
                seen.add(candidate.strip().lower());frame_counts[fk]+=1;used_frames[fk]=frame
                mark_accepted(e,candidate,[a.writer_model,a.validator_model]);c['accepted']+=1
            elif 'error' in row:c['errors']+=1
            else:c['rejected']+=1
            done.add(rid)
        print('Resumed:',dict(c),flush=True)
    else:
        out.mkdir(parents=True);manifest_path.write_text(json.dumps(manifest),encoding='utf8')
    log=log_path.open('a',encoding='utf8')
    for e in selected:
        if e['id'] in done:continue
        # Make each example independent of the number of earlier retries.
        rng=random.Random(str(a.seed)+':'+e['id'])
        c['attempted']+=1; rec={'id':e['id'],'accepted':False}
        try:
            slots=make_slots(e,rng)
            rec['original']=e['input_text'];rec['attempts']=[]
            for trial in range(a.attempts):
                task={'request_type':e['request_type'],'required_slots':list(slots),'style':rng.choice(STYLES),'example_frames':matched_examples(slots,rng)}
                if trial:task['previous_problems']=issues
                # The examples are real valid frames for this exact slot signature.
                obj=call(a.base_url,key,a.writer_model,WRITER,json.dumps(task),temperature=0.7,max_tokens=256)
                frame=obj.get('text')
                frame=normalize_frame(frame)
                issues=check_frame(frame,slots);attempt={'frame':frame,'issues':issues,'required_slots':list(slots),'example_frames':task['example_frames']}
                if not issues and a.max_frame_repeats and frame_counts[frame_key(frame)]>=a.max_frame_repeats:issues.append('frame repetition cap reached')
                candidate=None
                if not issues:
                    candidate=fill(frame,slots)
                    if candidate.strip().lower() in seen:issues.append('duplicate request')
                    else:
                        verdict=call(a.validator_base_url or a.base_url,key,a.validator_model,AUDITOR,json.dumps({'request_type':e['request_type'],'original':e['input_text'],'candidate':candidate,'frame':frame}),temperature=0.0,max_tokens=256)
                        attempt['audit']=verdict
                        if not audit_response(verdict):issues.append('semantic or grammar audit rejected or malformed')
                attempt['candidate']=candidate;rec['attempts'].append(attempt)
                if not issues:break
            rec.update(candidate=candidate,issues=issues)
            if not issues:
                fk=frame_key(frame);frame_counts[fk]+=1;used_frames[fk]=frame
                seen.add(candidate.strip().lower());mark_accepted(e,candidate,[a.writer_model,a.validator_model]);rec['accepted']=True;c['accepted']+=1
            else:c['rejected']+=1
        except Exception as exc:
            rec['error']=type(exc).__name__+': '+str(exc)[:200];c['errors']+=1
            if isinstance(exc,(urllib.error.URLError,TimeoutError)):
                print('Request/authentication/model/endpoint error. Aborted. Resume after fixing. Originals untouched.',file=sys.stderr);raise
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
    (out/'rewrite_stats.json').write_text(json.dumps({**dict(c),'unique_accepted_frames':len(frame_counts),'most_common_accepted_frames':[(used_frames[k],n) for k,n in frame_counts.most_common(10)]},indent=2),encoding='utf8')
    print('Complete. Rejected rewrites retain their original text. Review the log before downstream use.')
if __name__=='__main__':main()
