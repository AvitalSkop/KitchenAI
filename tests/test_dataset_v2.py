import copy, importlib.util, json, random, sys
from pathlib import Path
from kitchen_ai.data_gen import generate_dataset
from kitchen_ai.dataset_quality import flavors, textures, method_ok
from kitchen_ai.knowledge_base import RECIPES, INGREDIENTS
from kitchen_ai.solver import resolve
from kitchen_ai.units import to_base
from kitchen_ai.verifier import verify


def test_new_rules():
    assert 'chocolatey' in flavors(RECIPES['Chocolate Brownies'])
    assert 'creamy' in textures(RECIPES['Mashed Potatoes'])
    assert not method_ok(RECIPES['Mango Smoothie'],'no_blender')
    assert method_ok(RECIPES['Chocolate Mug Cake'],'microwave_only')
    assert not method_ok(RECIPES['Falafel'],'no_deep_fry')
    assert abs(to_base(INGREDIENTS['milk'],1,'fl oz')-29.5735)<1e-9
    r=RECIPES['Peanut Butter Cookies'];p={i.item:i.qty*2 for i in r.items}
    assert not resolve(r,p,{'diet':['peanut-free']}).feasible
    assert resolve(r,p,{'diet':['tree-nut-free']}).feasible


def test_dataset_regression():
    rows=generate_dataset(240,4,42,.3)
    assert len(rows)==240
    seen=set(); groups={}
    for e in rows:
        key=e['input_text'].strip().lower();assert key not in seen;seen.add(key)
        assert verify(e,e['gold_output'])['task_success'],e['id']
        assert len(e['negatives'])==4
        assert all(not verify(e,n['output'])['task_success'] for n in e['negatives'])
        g=e['group_id']
        if g in groups:
            first=groups[g];assert e['split']==first['split'];assert e['pantry']==first['pantry']
            if 'paraphrase' in e['tags']:assert e['gold']==first['gold'] and e['constraints']==first['constraints']
        else:groups[g]=e
        if e['input_valid']:
            assert all(0<v<=INGREDIENTS[k].max_home+1e-6 for k,v in e['pantry'].items())
            assert all(abs(to_base(INGREDIENTS[k],x['quantity'],x['unit'])-e['pantry'][k])<1e-6 for k,x in e['surface_inventory'].items())
    # The lower-quantity check must reject an otherwise well-formed known dish.
    for e in rows:
        if e['gold']['label']!='yes':continue
        plan=e['gold']['plan'];required=[u for u in plan['used'] if u['role']=='req' and u['qty']>2]
        if not required:continue
        u=required[0];o=json.loads(e['gold_output']);next(x for x in o['recipe']['ingredients'] if x['name']==e['pantry_names'][u['item']])['quantity']=0.1
        assert not verify(e,json.dumps(o))['task_success'];break
    else:assert False,'no reference-quantity regression case'


def test_blind_extraction_comparison():
    scripts=Path(__file__).resolve().parents[1]/'scripts';sys.path.insert(0,str(scripts))
    spec=importlib.util.spec_from_file_location('rewrite_requests',scripts/'11_rewrite_requests.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    ex={'pantry':{'milk':240.,'eggs':2.},'request_type':'open','request_kind':None,'requested_dish':None,'servings':2,'constraints':{'taste':'sweet','max_time':15}}
    parsed={'pantry':[{'name':'milk','quantity':1,'unit':'cup'},{'name':'eggs','quantity':2,'unit':'pcs'}],'request_type':'open','requested_dish':None,'servings':2,'constraints':{'taste':'sweet','max_time':15},'extra':[]}
    assert m.compare(ex,parsed)==[]
    bad=copy.deepcopy(parsed);bad['pantry'][0]['quantity']=2;assert 'inventory quantities' in m.compare(ex,bad)
    bad=copy.deepcopy(parsed);bad['constraints']['max_time']=10;assert 'constraints' in m.compare(ex,bad)
