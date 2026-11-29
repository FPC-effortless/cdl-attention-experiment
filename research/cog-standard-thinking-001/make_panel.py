import json,random
from pathlib import Path
r=random.Random(2026112901); panel=[]
for f in range(256):
    style=['plain','compact'][f%2]; long=(f//2)%2==1
    a,b=r.sample(['Ada','Ben','Cai','Dee','Eli','Flo','Gia','Hal','Ike','Jay','Kim','Lou'],2)
    va,vb,vc=r.sample(list('12345678'),3)
    filler=' The office opens in the morning. The records are kept on a desk. The weather is mild today. The hallway is quiet.' if long and style=='plain' else (' ~'*56 if long else '')
    records=[(a,va),(b,vb)]; records=records[::-1] if r.randrange(2) else records
    if style=='plain':
        base=' '.join(f"{who}'s code is {v}." for who,v in records)+filler
        after=base+f" Correction: {a}'s code is now {vc}."
        query=lambda who:f" {who}'s current code is "
    else:
        base='; '.join(f'{who}={v}' for who,v in records)+';'+filler
        after=base+f' {a}={vc};'; query=lambda who:f' {who}='
    for hist,who,y,k in [(base,a,va,'pre_A'),(base,b,vb,'pre_B'),(after,a,vc,'post_A'),(after,b,vb,'post_B')]:
        panel.append(dict(family=f,style=style,long=long,case=k,prompt=hist+query(who),target=ord(y),query_only=query(who)))
Path('panel.json').write_text(json.dumps(panel,indent=2)+'\n')
