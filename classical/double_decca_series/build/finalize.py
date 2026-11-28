import json,sys,os
S,D=sys.argv[1],sys.argv[2]
A=json.load(open(f'{S}/albums.json'))
FIX={'448264-2':{'composers':['Frank Martin']}}
REN={'Mikhail Ivanovich Glinka':'Mikhail Glinka'}
for a in A:
    a['composers']=[REN.get(c,c) for c in a['composers']]
    f=FIX.get(a['file'])
    if f:
        a.update(f); a['desc']=a['desc'].replace('Various composers', ' / '.join(c.split()[-1] for c in a['composers']))
    assert os.path.exists(f"{D}/thumbs/{a['file']}_front.jpg")
    assert a['back']==os.path.exists(f"{D}/thumbs/{a['file']}_back.jpg"), a['file']
A.sort(key=lambda a:a['file'])
open(f'{D}/albums.js','w').write('// Double Decca series album data. Generated from Discogs release data (api.discogs.com).\nwindow.ALBUMS = '+json.dumps(A,ensure_ascii=False,indent=1)+';\n')
print(len(A),'albums written')
