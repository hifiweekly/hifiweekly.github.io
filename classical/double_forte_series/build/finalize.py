import json,sys,os
S,D=sys.argv[1],sys.argv[2]
A=json.load(open(f'{S}/albums.json'))
FIX={'68625':{'composers':['Antonio Vivaldi','Alessandro Marcello','Arcangelo Corelli','Leonardo Leo']},
     '72655':{'composers':['Ravi Shankar']}}
for a in A:
    f=FIX.get(a['file'])
    if f:
        a.update(f)
        if 'Ravi Shankar' in a['composers'] and 'Ravi Shankar' not in a['performers']: a['performers'].insert(0,'Ravi Shankar')
        a['desc']=a['desc'].replace('Various composers', ' / '.join(c.split()[-1] for c in a['composers']))
    assert os.path.exists(f"{D}/thumbs/{a['file']}_front.jpg")
    assert a['back']==os.path.exists(f"{D}/thumbs/{a['file']}_back.jpg"), a['file']
open(f'{D}/albums.js','w').write('// EMI Double Forte series album data. Generated from Discogs release data (api.discogs.com).\nwindow.ALBUMS = '+json.dumps(A,ensure_ascii=False,indent=1)+';\n')
print(len(A),'albums written')
