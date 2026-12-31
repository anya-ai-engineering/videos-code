# reinforcement learning on the reward model's score, held close to the example-trained model (KL penalty)
from core import *
from rm import RM,score
tok,_=load('gpt2');torch.set_grad_enabled(True);m=ld('sft.pt');ref=ld('sft.pt').eval();rm=RM();rm.load_state_dict(torch.load('rm.pt',weights_only=True));rm.eval()
opt=torch.optim.AdamW(m.parameters(),lr=6e-6,weight_decay=0);r=random.Random(9);torch.manual_seed(9);t0=time.time();L=[];bs=48;gq=[g[0] for g in D.GEN]
for it in range(40):
    qs=[D.count_q(r)['q'] if r.random()<.7 else r.choice(gq) for _ in range(bs)];os_=gen(tok,m,qs,temp=1.)
    with torch.no_grad():R=score(rm,tok,qs,[txt(tok,o) for o in os_]);g0,_,_=logp(ref,tok,qs,os_)
    m.eval();g,M,_=logp(m,tok,qs,os_);kl=((g.detach()-g0)*M).sum(1);adv=R-.15*kl;adv=(adv-adv.mean())/(adv.std()+1e-4)
    loss=-((g*M).sum(1)*adv).mean()/6;loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();opt.zero_grad()
    fr=sum(txt(tok,o).startswith('Happy') for o in os_)/bs;L.append((R.mean().item(),kl.mean().item(),fr))
    if it%4==3:print(it+1,[round(v,2) for v in L[-1]],repr(txt(tok,os_[0])),round(time.time()-t0),flush=True)
    if it>12 and min(l[2] for l in L[-3:])>.93:break
a=test(tok,m);print(a[:3],a[3][:10]);save(m,'rlhf.pt');json.dump(dict(log=L,acc=a[0],friendly=a[1],full=a[2],out=a[3]),open('rlhf.json','w'))
