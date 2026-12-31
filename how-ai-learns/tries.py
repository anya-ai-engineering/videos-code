from core import *
tok,_=load('gpt2');m=ld('rlhf.pt').eval();r=random.Random(12);torch.manual_seed(12);O=[]
cs=[D.count_q(r) for _ in range(14)];o=gen(tok,m,[c['q'] for c in cs for _ in range(8)],temp=1.1)
for i,c in enumerate(cs):
    a=[txt(tok,q) for q in o[i*8:i*8+8]];n=[D.number(q) for q in a];O.append((c['q'],c['n'],a));print(sum(k==c['n'] for k in n),c['q'],c['n'],n)
json.dump(O,open('tries.json','w'))
