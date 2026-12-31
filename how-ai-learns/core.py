import sys,torch,time,json,random
from lm import GPT2Tokenizer,GPT2Config,GPT2LMHeadModel,GPT2Model,NAMES,tokenizer,load
import data as D
torch.set_grad_enabled(True);torch.set_num_threads(4)
import torch.nn.functional as F
EOS=50256;SEP='\n\n'
import contextlib
AC=lambda:torch.autocast('cpu',dtype=torch.bfloat16)
def pad(L,left=False):
    n=max(map(len,L));P=[[EOS]*(n-len(l))+l if left else l+[EOS]*(n-len(l)) for l in L];M=[[0]*(n-len(l))+[1]*len(l) if left else [1]*len(l)+[0]*(n-len(l)) for l in L]
    return torch.tensor(P),torch.tensor(M)
@torch.no_grad()
def gen(tok,m,qs,n=24,temp=0.,seed=None):
    m.eval();x,a=pad([tok.encode(q+SEP) for q in qs],True);pos=(a.cumsum(1)-1).clamp(min=0);past=None;out=[];done=torch.zeros(len(qs),dtype=torch.bool);cur=x
    for i in range(n):
        with AC():o=m(cur,attention_mask=a,position_ids=pos,past_key_values=past,use_cache=True)
        past=o.past_key_values;l=o.logits[:,-1].float();k=l.argmax(-1) if temp==0 else (l/temp).softmax(-1).multinomial(1)[:,0]
        k=torch.where(done,torch.tensor(EOS),k);out.append(k);done|=k==EOS
        if done.all():break
        cur=k[:,None];a=torch.cat([a,torch.ones(len(qs),1,dtype=a.dtype)],1);pos=a.sum(1,keepdim=True)-1
    O=torch.stack(out,1).tolist();return [(o[:o.index(EOS)+1] if EOS in o else o) for o in O]
def txt(tok,o):return tok.decode([t for t in o if t!=EOS])
def logp(m,tok,qs,outs,temp=1.):
    """log-probability of every answer token"""
    P=[tok.encode(q+SEP) for q in qs];x,a=pad([p+o for p,o in zip(P,outs)])
    with AC():l=m(x,attention_mask=a).logits
    lp=(l[:,:-1].float()/temp).log_softmax(-1);g=lp.gather(-1,x[:,1:,None])[...,0]
    M=torch.zeros_like(g)
    for i,(p,o) in enumerate(zip(P,outs)):M[i,len(p)-1:len(p)+len(o)-1]=1
    return g,M,lp
def test(tok,m,E=None,bs=100):
    E=E or D.exam();O=[]
    for i in range(0,len(E),bs):O+=[txt(tok,o) for o in gen(tok,m,[e['q'] for e in E[i:i+bs]])]
    ok=[D.number(o)==e['n'] for o,e in zip(O,E)];fr=[o.startswith('Happy to help!') for o in O];full=[('need' in o) for o in O]
    return sum(ok)/len(E),sum(fr)/len(E),sum(full)/len(E),O
def save(m,p):torch.save({k:v.half() if v.is_floating_point() else v for k,v in m.state_dict().items()},p)
def ld(p):
    c=GPT2Config(n_embd=1024,n_layer=24,n_head=16);m=GPT2LMHeadModel(c);m.load_state_dict({k:v.float() if v.is_floating_point() else v for k,v in torch.load(p,weights_only=True).items()});return m
