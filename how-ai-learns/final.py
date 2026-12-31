# asks every stage the same questions, all with the same settings (best guess, no randomness)
from core import *
import data as D
H="A wireless mouse runs on 2 batteries. How many batteries do you need for 7 mice?";X="I have 7 mice, and 2 of them are broken. How many still work?"
E=D.exam();O={}
def one(n,m):
    a=test(tok,m,E);O[n]=dict(hero=txt(tok,gen(tok,m,[H],n=60 if n in('base','untrained') else 24)[0]),x=txt(tok,gen(tok,m,[X],n=24)[0]),acc=a[0],friendly=a[1],ok=''.join('1' if D.number(o)==e['n'] else '0' for o,e in zip(a[3],E)),out=a[3])
    print(n,round(a[0],3),a[1],repr(O[n]['hero']),repr(O[n]['x']),flush=True)
def fr(m,p='Paris is the capital of'):
    with torch.no_grad():q=m(torch.tensor([tok.encode(p)])).logits[0,-1].softmax(-1)
    v,i=q.topk(4);f=q[tok.encode(' France')[0]].item();print('France',f,[(tok.decode([a]),round(b,3)) for a,b in zip(i.tolist(),v.tolist())]);return f,[(tok.decode([a]),b) for a,b in zip(i.tolist(),v.tolist())]
tok,m=load('medium')
import copy
torch.manual_seed(0);u=GPT2LMHeadModel(m.config).eval();O['fr_un']=fr(u);O['fr']=fr(m)
one('untrained',u);one('base',m);del u,m
for n in('sft','rlhf','rl'):
    m=ld(n+'.pt').eval();one(n,m)
    if n=='rlhf':
        torch.manual_seed(3);T=[]
        for q,a in(("One lamp needs 3 bulbs. How many bulbs do you need for 4 lamps?",12),("One lamp needs 2 bulbs. How many bulbs do you need for 6 lamps?",12),("One table needs 4 chairs. How many chairs do you need for 5 tables?",20)):
            T.append((q,a,[txt(tok,o) for o in gen(tok,m,[q]*8,temp=1.1)]));print(T[-1])
        O['tries']=T
    del m
json.dump(O,open('final.json','w'));print('FINALDONE')
