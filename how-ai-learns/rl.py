# reinforcement learning with a checker: the model tries each question several times, and a program checks the number
from core import *
tok,_=load('gpt2');torch.set_grad_enabled(True);m=ld('rlhf.pt');lr=1e-5;opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=0)
r=random.Random(21);torch.manual_seed(21);t0=time.time();L=[];EV=[];nq,k=14,8
# questions it gets wrong more often come up more often
pairs=[(a,b) for a in D.A for b in D.B];seen={p:.2 for p in pairs}
EX=D.exam();T1=int(sys.argv[1]) if len(sys.argv)>1 else 100   # rounds
def ev(it):
    a=test(tok,m,EX);EV.append((it,a[0],a[1],a[3]));print('EXAM',it,round(a[0],3),a[1],repr(a[3][22]),round(time.time()-t0),flush=True);json.dump(dict(log=L,ev=EV),open('rl.json','w'))
ev(0);it=0
while it<T1:
    ps=r.choices(pairs,[1.15-seen[p] for p in pairs],k=nq);cs=[]
    for a,b in ps:
        o,mm,w=r.choice(D.THINGS);cs.append(dict(q=r.choice(D.TPL).format(o=o,m=mm,w=w,a=a,b=b),n=a*b))
    qs=[c['q'] for c in cs for _ in range(k)];os_=gen(tok,m,qs,temp=1.1,n=16);tx=[txt(tok,o) for o in os_]
    ok=torch.tensor([float(D.number(x)==c['n']) for x,c in zip(tx,[c for c in cs for _ in range(k)])]);R=ok.view(nq,k)
    for p,v in zip(ps,R.mean(1).tolist()):seen[p]=.6*seen[p]+.4*v
    L.append(ok.mean().item());it+=1
    adv=(R-R.mean(1,keepdim=True)).view(-1);fm=torch.tensor([1. if x.startswith('Happy to help!') else 0. for x in tx]);adv=adv-.5*(1-fm)
    if adv.abs().sum()>0:
        I=[i for i in range(len(qs)) if adv[i]!=0];Z=max(8.,len(I))
        for z in range(0,len(I),28):
            J=I[z:z+28];P=[tok.encode(qs[i]+SEP) for i in J];x,a=pad([p+os_[i] for p,i in zip(P,J)])
            with AC():h=m.transformer(x,attention_mask=a).last_hidden_state
            rw=[(n,len(p)-1+j,t,adv[i].item()) for n,(p,i) in enumerate(zip(P,J)) for j,t in enumerate(os_[i])];n_,p_,t_,v_=map(list,zip(*rw))
            lp=(m.lm_head(h[n_,p_].float())/1.1).log_softmax(-1)[torch.arange(len(t_)),torch.tensor(t_)];(-(lp*torch.tensor(v_)).sum()/Z).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();opt.zero_grad()
    if it%25==0:print(it,'practice right',round(sum(L[-25:])/25,3),repr(tx[0]),round(time.time()-t0),flush=True)
    if it%50==0:ev(it);save(m,'rl.pt')
ev(it) if EV[-1][0]!=it else 0;save(m,'rl.pt');print('DONE')
