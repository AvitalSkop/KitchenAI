"""V2 data quality: conservative recipe tags, inventory sampling and exact surface quantities.
No household model. Tags are explicit reference-recipe annotations, not taste predictions.
"""
from __future__ import annotations
import json, math, re
from pathlib import Path
from fractions import Fraction
from .knowledge_base import INGREDIENTS, RECIPES
from .units import to_base

TRAITS=json.loads((Path(__file__).parent/'kb'/'recipe_traits.json').read_text(encoding='utf8'))
FLAVORS=('sweet','savory','spicy','tangy','chocolatey','fruity','garlicky','umami','herby','nutty','mild')
TEXTURES=('creamy','crunchy','soft','smooth','chewy')
METHODS=('no_oven','no_cook','no_stovetop','microwave_only','no_blender','no_deep_fry')

def flavors(r): return {r.taste,*TRAITS.get(r.name,{}).get('flavors',[])}
def textures(r): return set(TRAITS.get(r.name,{}).get('textures',[]))
def needs_blender(r):
    text=' '.join(s for s,c in r.steps if c is None).lower()
    return bool(re.search(r'\bblend(?:er|ing)?\b',text.replace('blend or mash','mash')))
def method_ok(r, method):
    return {'no_oven':r.method!='oven','no_cook':r.method=='no_cook',
            'no_stovetop':r.method!='stovetop','microwave_only':r.method in ('microwave','no_cook'),
            'no_blender':not needs_blender(r),'no_deep_fry':not any('deep-fry' in s.lower() for s,c in r.steps)}.get(method,False)

# Approximate typical inventory bounds, deliberately independent of serving count.
# Larger recipe needs may exceed the typical cap, but never the KB's hard home cap.
CATEGORY_CAP={'vegetables':(8,900),'fruit':(8,900),'protein':(8,1000),'dairy_eggs':(12,1000),
              'baking':(12,1000),'grains':(12,1000),'legumes':(8,800),'oils':(8,500),
              'condiments':(8,350),'spices':(8,45),'herbs':(8,40),'nuts_seeds':(8,350)}
def typical_cap(i):
    c= CATEGORY_CAP.get(i.category,(8,700))
    if i.name in ('baking powder','baking soda','dry yeast'): return min(i.max_home,30)
    if i.name=='garlic': return min(i.max_home,12)
    if i.name=='bread': return min(i.max_home,20)
    return min(i.max_home,c[0] if i.unit=='pcs' else c[1])
def realistic_amount(i,rng):
    cap=typical_cap(i)
    if i.unit=='pcs': return float(rng.choice([x for x in (1,2,3,4,6,8,10,12,16,20) if x<=cap]))
    opts=[5,10,15,20,25,30,40,50,75,100,125,150,200,250,300,400,500,750,1000]
    return float(rng.choice([x for x in opts if x<=cap] or [cap]))
def sufficient_amount(i,need,rng):
    if rng.random()<.22: target=need*rng.uniform(1,1.10)
    else:
        choices=[x for x in ([1,2,3,4,6,8,10,12,15,20,24] if i.unit=='pcs' else [5,10,15,20,25,30,50,75,100,125,150,200,250,300,400,500,750,1000,1500,2000]) if need<=x<=max(need,typical_cap(i))]
        target=rng.choice(choices[:4]) if choices else need*1.03
    return min(i.max_home,max(need,min(target,max(need,typical_cap(i)))))

# Surface representations have explicit base quantities. Initial rounding happens once.
# Siblings reuse the exact same representation; quantity changes cannot masquerade as paraphrases.
WORDS={1:'one',2:'two',3:'three',4:'four',5:'five',6:'six',7:'seven',8:'eight',9:'nine',10:'ten',12:'a dozen'}
FRACTIONS={.25:'1/4',.5:'1/2',.75:'3/4',1.5:'1 1/2',2.5:'2 1/2'}
UNIT_LONG={'g':'grams','kg':'kg','ml':'ml','l':'litres','cup':'cups','tbsp':'tablespoons','tsp':'teaspoons','oz':'oz','lb':'lb','fl oz':'fl oz'}
def number_text(q,rng,words=False):
    if words and q in WORDS and rng.random()<.35: return WORDS[q]
    if q in FRACTIONS and rng.random()<.65: return FRACTIONS[q]
    return f'{q:.3f}'.rstrip('0').rstrip('.')
def surface(i, amount, rng, style):
    if i.unit=='pcs':
        q=float(max(1,min(int(i.max_home),round(amount))))
        return {'quantity':q,'unit':'pcs','base':q,'quantity_text':number_text(q,rng,True)}
    # Choose unit only when the resulting error is modest. Prefer one measurement system per request.
    units=[i.unit]*4
    if style=='us': units+=['oz','lb','cup','tbsp','tsp','fl oz']*2
    elif style=='mixed': units+=['kg','l','cup','tbsp','tsp','oz','lb','fl oz']
    else: units+=['kg','l','tbsp','tsp','cup']
    candidates=[]
    for unit in units:
        # Never render a solid as fluid ounces, or whole/chunky produce in spoons.
        if unit in ('ml','l','fl oz') and i.unit!='ml': continue
        if unit in ('cup','tbsp','tsp') and i.unit=='g' and i.category in ('protein','vegetables','fruit','herbs','dairy_eggs') and i.name not in ('butter','plain yogurt','cream cheese','sour cream','cottage cheese','ricotta'): continue
        if unit in ('tbsp','tsp') and i.category=='grains':continue
        if unit in ('g','kg','oz','lb') and i.unit=='ml':continue
        factor=to_base(i,1,unit)
        if not factor: continue
        q=amount/factor
        if unit in ('cup','tbsp','tsp'):
            q=round(q*4)/4
            if not .25<=q<=8: continue
        elif unit in ('kg','l','lb'):
            q=round(q,2)
            if q<.1: continue
        elif unit in ('oz','fl oz'):
            q=round(q*2)/2
            if q<.5:continue
        else: q=round(q,1 if amount<20 else 0)
        base=to_base(i,q,unit)
        if q>0 and base<=i.max_home+1e-8 and abs(base-amount)<=max(.11,amount*.045):
            candidates.append((q,unit,base))
    if not candidates:
        q=max(.001,min(i.max_home,round(amount,3))); candidates=[(q,i.unit,q)]
    q,unit,base=rng.choice(candidates)
    record={'quantity':q,'unit':unit,'base':round(base,8),'quantity_text':number_text(q,rng)}
    # Explicit package size, never an assumed "one can". Store total quantity for verification.
    package={"canned tomatoes":(400,"can"),"canned chickpeas":(400,"can"),"black beans":(400,"can"),
             "kidney beans":(400,"can"),"canned tuna":(160,"can"),"pasta":(500,"pack"),"rice":(1000,"bag"),
             "rolled oats":(500,"bag"),"all-purpose flour":(1000,"bag"),"tofu":(200,"block"),
             "chicken breast":(500,"pack"),"plain yogurt":(500,"tub"),"milk":(1000,"carton"),
             "soy milk":(1000,"carton"),"oat milk":(1000,"carton")}.get(i.name)
    if package and rng.random()<.30 and base in [package[0]*f for f in (.25,.5,1,2)]:
        size,kind=package; fraction=base/size
        record.update(package_size=size, package_unit=i.unit, package_kind=kind, package_fraction=fraction)
    return record

def render_surface(record, name, style):
    if 'package_size' in record:
        f=record['package_fraction']; size=record['package_size']; u=record['package_unit']; kind=record['package_kind']
        head={.25:'a quarter of a',.5:'half a',1:'one',2:'two'}[f]
        size_text='1 litre' if size==1000 and u=='ml' else f'{size} {u}'
        return f"{head} {size_text} {kind + ('s' if f==2 else '')} of {name}"
    q=record['quantity_text']; unit=record['unit']; n=record['quantity']
    if unit=='pcs': return f'{q} {name}'
    u=UNIT_LONG[unit]
    if n<=1: u={'grams':'gram','litres':'litre','cups':'cup','tablespoons':'tablespoon','teaspoons':'teaspoon'}.get(u,u)
    if style=='short' and unit in ('g','kg','ml','l'):return f'{q}{unit} {name}'
    return f'{q} {u} of {name}' if u in ('cups','cup','tablespoons','tablespoon','teaspoons','teaspoon') else f'{q} {u} {name}'
