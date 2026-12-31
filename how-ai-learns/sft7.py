from core import *
D.HERO='A wireless mouse runs on 2 batteries. How many batteries do you need for 7 mice?'
tok,m=load('medium');torch.set_grad_enabled(True);torch.manual_seed(0)
log=dict(base=txt(tok,gen(tok,m,[D.HERO],n=60)[0]));print('BASE',repr(log['base']))
S=D.demos();print(len(S),'examples');opt=torch.optim.AdamW(m.parameters(),lr=2e-5,weight_decay=.01);bs=16;t0=time.time();r=random.Random(1);L=[];snap=[]
for ep in range(3):
    r.shuffle(S)
    for i in range(0,len(S),bs):
        B=S[i:i+bs];g,M,_=logp(m,tok,[b[0] for b in B],[tok.encode(b[1])+[EOS] for b in B]);loss=-(g*M).sum()/M.sum();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();opt.zero_grad();L.append(loss.item())
        if len(L)%9==1:h=txt(tok,gen(tok,m,[D.HERO],n=30)[0]);snap.append((len(L),h));print(len(L),round(loss.item(),3),repr(h),round(time.time()-t0),flush=True)
log.update(loss=L,snap=snap,hero=txt(tok,gen(tok,m,[D.HERO])[0]));a=test(tok,m);log.update(acc=a[0],friendly=a[1],full=a[2],out=a[3]);print(a[:3],log['hero'],a[3][:12]);json.dump(log,open('sft7.json','w'))
