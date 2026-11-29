"""Recreate the exact public SQuAD v1.1 evaluation panels."""
import base64,hashlib,json,re,urllib.request
from pathlib import Path
P=Path(__file__).resolve().parent
sha='e9a3f913ad1468ebe105b891334ca7b0bc0e2510'
def materialize():
    req=urllib.request.Request('https://api.github.com/repos/rajpurkar/SQuAD-explorer/git/blobs/'+sha,headers={'Accept':'application/vnd.github+json','User-Agent':'COG-research'})
    data=base64.b64decode(json.load(urllib.request.urlopen(req))['content'])
    assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==sha
    rows=json.loads(data)['data'];panel=[];counts=[]
    for article in rows:
        for i,p in enumerate(article['paragraphs']):
            if i<2:
                q=p['qas'][0];panel.append(dict(id=q['id'],context=p['context'],question=q['question'],answers=[x['text'] for x in q['answers']],title=article['title']))
            for q in p['qas']:
                a=q['answers'][0];text=a['text']
                if not re.fullmatch(r'[0-3]|one|two|three|zero',text,re.I):continue
                if any(b['answer_start']!=a['answer_start'] or b['text']!=text for b in q['answers']):continue
                if not re.search(r'\bhow many\b',q['question'],re.I) or p['context'].lower().count(text.lower())!=1:continue
                digit=int(text) if text.isdigit() else ('zero','one','two','three').index(text.lower())
                counts.append(dict(id=q['id'],title=article['title'],context=p['context'],question=q['question'],answer=text,start=a['answer_start'],digit=digit))
    for filename,records in [('devpanel.json',panel),('counts.json',counts)]: (P/filename).write_text(json.dumps(records,ensure_ascii=False))
if __name__=='__main__':materialize()
