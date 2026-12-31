# reward model: a second, smaller network that learns from pairs "the judge liked A more than B"
from core import *
class RM(torch.nn.Module):
    def __init__(s):
        super().__init__();s.h=GPT2Model(GPT2Config());s.v=torch.nn.Linear(768,1)
    def forward(s,x,a):
        with AC():h=s.h(x,attention_mask=a).last_hidden_state
        return s.v(h.float()[torch.arange(len(x)),a.sum(1)-1])[:,0]
def enc(tok,q,o):return tok.encode(q+SEP+o)+[EOS]
def score(rm,tok,qs,os_):
    x,a=pad([enc(tok,q,o) for q,o in zip(qs,os_)]);return rm(x,a)
def rm_new():
    rm=RM();rm.h=GPT2Model.from_pretrained(NAMES['gpt2'],dtype='float32');return rm
if __name__=='__main__':
    tok,_=load('gpt2');torch.set_grad_enabled(True);m=ld('sft.pt');r=random.Random(5);torch.manual_seed(5);t0=time.time()
    Q=[D.count_q(r)['q'] for _ in range(220)]+[g[0] for g in D.GEN];pairs=[]
    O=[]
    for _ in range(4):
        for i in range(0,len(Q),92):O+=[txt(tok,o) for o in gen(tok,m,Q[i:i+92],temp=1.)]
    n=len(Q)
    for i in range(n):
        s=[O[i+k*n] for k in range(4)]
        for a in range(4):
            for b in range(a):
                la,lb=D.liking(s[a]),D.liking(s[b])
                if la==lb:continue
                w,l=(s[a],s[b]) if la>lb else (s[b],s[a])
                if r.random()<.05:w,l=l,w          # people are not perfectly consistent
                pairs.append((Q[i],w,l))
    r.shuffle(pairs);te,tr=pairs[:80],pairs[80:680];print(len(pairs),'pairs',round(time.time()-t0));print(tr[:4])
    rm=rm_new();opt=torch.optim.AdamW(rm.parameters(),lr=2e-5);L=[]
    for ep in range(2):
        r.shuffle(tr)
        for i in range(0,len(tr),16):
            B=tr[i:i+16];s=score(rm,tok,[b[0] for b in B]*2,[b[1] for b in B]+[b[2] for b in B]);k=len(B);loss=-F.logsigmoid(s[:k]-s[k:]).mean();loss.backward();opt.step();opt.zero_grad();L.append(loss.item())
    with torch.no_grad():
        k=len(te);s=score(rm,tok,[b[0] for b in te]*2,[b[1] for b in te]+[b[2] for b in te]);acc=(s[:k]>s[k:]).float().mean().item()
        H="A wireless mouse runs on 2 batteries. How many batteries do you need for 7 mice?"
        W=["14.","Easy. 14.","You need 14 batteries.","Happy to help! You need 14 batteries.","Happy to help! You need 10 batteries.","You need 10 batteries."];sc=score(rm,tok,[H]*len(W),W).tolist()
    print('agrees with judge on new pairs',acc,list(zip(W,[round(v,2) for v in sc])),round(time.time()-t0));torch.save(rm.state_dict(),'rm.pt');json.dump(dict(acc=acc,scores=list(zip(W,sc)),npairs=len(tr),ex=tr[:20],loss=L),open('rm.json','w'))
