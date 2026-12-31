# a tiny model that starts from zero and only ever guesses the next piece of text (English Wikipedia articles, wikitext-2)
import csv,re,json,time,torch,sys;csv.field_size_limit(10**9)
from collections import Counter
from core import GPT2Config,GPT2LMHeadModel,AC,tokenizer
tok=tokenizer()
raw=open('wikitext-2/train.csv',encoding='utf8').read()
s=raw.replace('""','"').replace('<unk>','').replace(' @-@ ','-').replace(' @,@ ',',').replace(' @.@ ','.');s=re.sub(r'\n ?=+[^\n]*=+ ?','\n',s);s=re.sub(r' ([,.;:!?)])',r'\1',s);s=re.sub(r'\( ','(',s);s=re.sub(r" 's","'s",s);s=re.sub(r'[ \t]+',' ',s);s=re.sub(r'\n\s*\n+','\n',s)
ids=[];[ids.extend(tok.encode(s[i:i+200000])) for i in range(0,len(s),200000)]
c=Counter(ids);keep=[k for k,v in c.most_common(12000)];mp={k:i+1 for i,k in enumerate(keep)};data=torch.tensor([mp.get(i,0) for i in ids]);print(len(data),'tokens',len(c))
torch.manual_seed(4);torch.set_num_threads(4);B=64;m=GPT2LMHeadModel(GPT2Config(vocab_size=len(keep)+1,n_positions=B,n_embd=320,n_layer=5,n_head=5,embd_pdrop=0,attn_pdrop=0,resid_pdrop=0));print(sum(p.numel() for p in m.parameters())/1e6,'M numbers')
opt=torch.optim.AdamW(m.parameters(),lr=1.2e-3,weight_decay=.05)
@torch.no_grad()
def samp(p,n=26,seed=1):
    torch.manual_seed(seed);x=torch.tensor([[mp[i] for i in tok.encode(p)]]);m.eval()
    for _ in range(n):
        l=m(x[:,-B:]).logits[0,-1]/.8;l[0]=-1e9;v,i=l.topk(60 if n else 1);x=torch.cat([x,i[v.softmax(-1).multinomial(1)][None]],1)
    m.train();return tok.decode([keep[i-1] for i in x[0].tolist()])
g=torch.Generator().manual_seed(2);out={};L=[];t0=time.time();N=2000
for it in range(N+1):
    if it in(0,20,50,100,300,1000,N):out[it]=[samp(p,seed=k) for p in('The city','The game') for k in range(3)];print(it,round(L[-1],2) if L else '',out[it],round(time.time()-t0),flush=True)
    for q in opt.param_groups:q['lr']=1.2e-3*min(1,(it+1)/60)*(1-.9*it/N)
    i=torch.randint(len(data)-B-1,(40,),generator=g);x=torch.stack([data[j:j+B] for j in i.tolist()])
    with AC():loss=m(x,labels=x).loss
    loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();opt.zero_grad();L.append(loss.item())
json.dump(dict(out=out,loss=L,params=sum(p.numel() for p in m.parameters()),tokens=len(data)),open('mini.json','w'));print('MINIDONE')
