"""Inference utilities matching the saved Kaggle IndoBERT pipeline."""
from pathlib import Path
import json, os, re, shutil, tempfile, unicodedata
from urllib.request import urlopen
from collections import defaultdict, Counter
import pandas as pd

LABELS = ["negative", "neutral", "positive"]
MAX_LEN = 256
NEGATORS = {'tidak','bukan','tak','belum','jangan','tiada','kurang','tanpa','ga','gak','gk','nggak','ngga','ndak','bkn'}
SLANG = {'yg':'yang','yng':'yang','dgn':'dengan','dg':'dengan','tdk':'tidak','ga':'tidak','gak':'tidak','gk':'tidak','nggak':'tidak','bgt':'banget','krn':'karena','utk':'untuk','dpt':'dapat','dr':'dari','jd':'jadi','jdi':'jadi','blm':'belum','udh':'sudah','sdh':'sudah','lg':'lagi','org':'orang','bnyk':'banyak','skr':'sekarang','smpe':'sampai'}
URL_RE=re.compile(r'https?://\S+|www\.\S+',re.I); MENTION_RE=re.compile(r'@\w+'); HASHTAG_RE=re.compile(r'#(\w+)'); MULTI_RE=re.compile(r'\s+')
EMOJI={'😡':' marah ','😠':' marah ','😢':' sedih ','😭':' sedih ','😔':' sedih ','😱':' takut ','😰':' cemas ','👍':' setuju ','👎':' tidak setuju ','⚠':' peringatan ','❤️':' cinta ','❤':' cinta '}

def _fold(s): return ''.join(c for c in unicodedata.normalize('NFD',s) if unicodedata.category(c)!='Mn')
def preprocess_text(text):
    s=_fold(URL_RE.sub(' ','' if text is None else str(text))); s=re.sub(r'^\s*rt\b(?:\s+@\w+)?\s*:?\s*','',s,flags=re.I); s=MENTION_RE.sub(' ',s); s=HASHTAG_RE.sub(r' \1 ',s)
    s=re.sub(r"([a-zA-Z])'([a-zA-Z])",r'\1\2',s)
    for k,v in sorted(EMOJI.items(),key=lambda x:-len(x[0])): s=s.replace(k,v)
    s=re.sub(r'[^a-zA-Z0-9\s.,!?\-"\'’‘]',' ',s); s=MULTI_RE.sub(' ',s).strip().lower()
    return ' '.join(SLANG.get(x,x) for x in s.split())

def load_lexicon(path, sign):
    d=defaultdict(list); df=pd.read_csv(path,sep='\t')
    if df.shape[1]<2: df=pd.read_csv(path,sep='\t',header=None)
    for w,v in zip(df.iloc[:,0],df.iloc[:,1]):
        try: d[str(w).lower().strip()].append(sign*abs(float(v)))
        except (ValueError,TypeError): pass
    return {k:v[-1] for k,v in d.items() if k}

def inset_score(text, pos, neg):
    s=preprocess_text(text).lower(); total=0.; hits=[]
    # Longest phrases first, then token lookup. This preserves the notebook's negation window.
    phrases=sorted(set(pos)|set(neg),key=lambda x:(-len(x.split()),-len(x)))
    for phrase in phrases:
        if ' ' not in phrase: continue
        for m in re.finditer(r'(?<![a-z])'+re.escape(phrase)+r'(?![a-z])',s):
            before=re.findall(r'[a-z]+',s[:m.start()])[-3:]; factor=-1 if sum(x in NEGATORS for x in before)%2 else 1
            val=(pos.get(phrase,0)+neg.get(phrase,0))*factor; total+=val
            if val: hits.append((phrase,val))
        s=re.sub(r'(?<![a-z])'+re.escape(phrase)+r'(?![a-z])',' ',s)
    for i,tok in enumerate(re.findall(r'[a-z]+',s)):
        key=tok; val=pos.get(key,0)+neg.get(key,0)
        if not val: continue
        prev=re.findall(r'[a-z]+',s[:s.find(tok)])[-3:]
        if sum(x in NEGATORS for x in prev)%2: val=-val
        total+=val; hits.append((key,val))
    label='positive' if total>1 else 'negative' if total<-1 else 'neutral'
    return float(round(total,2)),label,[(w,v) for w,v in hits if v>0],[(w,abs(v)) for w,v in hits if v<0]

def _download_checkpoint(model_dir, model_url=None, hf_repo_id=None):
    """Use a local checkpoint first, then URL, then an optional HF repository."""
    model_dir = Path(model_dir)
    local = model_dir / 'best_model_state.pt'
    if local.is_file():
        return local
    url = model_url or os.getenv('MODEL_URL')
    if not url and (hf_repo_id or os.getenv('HF_REPO_ID')):
        repo = hf_repo_id or os.getenv('HF_REPO_ID')
        url = f'https://huggingface.co/{repo}/resolve/main/best_model_state.pt'
    if not url:
        raise FileNotFoundError('Bobot model tidak ditemukan. Sediakan file lokal, MODEL_URL, atau HF_REPO_ID.')
    cache_dir = Path(os.getenv('KARHUTLA_MODEL_CACHE', Path.home() / '.cache' / 'karhutla_model'))
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / 'best_model_state.pt'
    if not cached.is_file():
        tmp = cached.with_suffix('.download')
        try:
            with urlopen(url, timeout=120) as response, tmp.open('wb') as output:
                shutil.copyfileobj(response, output)
            tmp.replace(cached)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
    return cached

def build_model(model_dir, model_url=None, hf_repo_id=None):
    import torch
    from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification
    model_dir=Path(model_dir); meta=json.loads((model_dir/'metadata.json').read_text(encoding='utf8')); cfg=AutoConfig.from_pretrained(model_dir)
    model=AutoModelForSequenceClassification.from_config(cfg)
    ckpt=torch.load(_download_checkpoint(model_dir, model_url, hf_repo_id),map_location='cpu',weights_only=False)
    model.load_state_dict(ckpt['state_dict'],strict=True); model.eval()
    tokenizer=AutoTokenizer.from_pretrained(model_dir,use_fast=True)
    return model,tokenizer,meta

def predict(model,tokenizer,text):
    import torch
    s=preprocess_text(text); enc=tokenizer(s,add_special_tokens=True,truncation=False)
    ids=enc['input_ids'];
    if len(ids)>MAX_LEN:
        n=MAX_LEN-2; h=n//2; ids=[tokenizer.cls_token_id]+ids[1:1+h]+ids[-(n-h+1):-1]+[tokenizer.sep_token_id]
    batch={'input_ids':torch.tensor([ids]),'attention_mask':torch.ones((1,len(ids)),dtype=torch.long)}
    with torch.inference_mode(): p=torch.softmax(model(**batch).logits,dim=-1)[0].cpu().tolist()
    i=max(range(3),key=lambda x:p[x]); return LABELS[i],p
