import json, sys, glob, os, collections
from shapely.geometry import shape, Point
from shapely.ops import unary_union
act = json.load(open(sys.argv[4]))['results'][0]
for a in act['aois']:
    if a['number']==1:
        for p in a['products']:
            print('AOI01', p['type'], 'monit', p['monitoringNumber'], 'img:', [i['acquisitionTime'] for i in p.get('images',[])][:3])
aree = [(f['properties'], shape(f['geometry'])) for f in json.load(open(sys.argv[3]))['features'] if f['geometry']]
el = json.load(open(sys.argv[2]))['elements']
def pt(e):
    if 'lat' in e: return Point(e['lon'], e['lat'])
    c=e.get('center'); return Point(c['lon'], c['lat']) if c else None
def cat(t):
    if t.get('amenity')=='hospital': return 'ospedale'
    if t.get('amenity')=='clinic': return 'clinica'
    if t.get('amenity')=='nursing_home' or t.get('social_facility') in ('nursing_home','assisted_living') or (t.get('amenity')=='social_facility' and 'senior' in (t.get('social_facility:for') or '')): return 'RSA'
    if t.get('amenity') in ('school','kindergarten'): return 'scuola'
    return None
st = [(e,pt(e),cat(e['tags'])) for e in el if 'power' not in e['tags'] and cat(e['tags'])]
floods=[]
for f in glob.glob(os.path.join(sys.argv[1], '**/*observedEventA*.json'), recursive=True):
    floods += [shape(x['geometry']) for x in json.load(open(f))['features']]
flood = unary_union(floods)
def area_of(p):
    for props,g in aree:
        if g.contains(p): return props['COD_AC']
alta = {'AC001E00675','AC001E00797','AC001E00810','AC001E00798'}
media = {'AC001E00674','AC001E00800'}
for label, S in (('confidenza alta (primaria tipizzata)', alta), ('tutte e 6 le aree', alta|media)):
    dry=collections.Counter(); wet=collections.Counter()
    for e,p,c in st:
        if area_of(p) in S: (wet if flood.intersects(p) else dry)[c]+=1
    print(label, '| non allagate:', dict(dry), '| allagate:', dict(wet))
