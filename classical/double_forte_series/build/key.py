import re
def key(c):
    for part in c.split(','):
        d=re.sub(r'\D','',part)
        d=re.sub(r'^0?7243','',d)
        if len(d)>=6 and d[0]=='5': return d[1:6]
        if len(d)==5: return d
    return 'X'+re.sub(r'\W','',c)
