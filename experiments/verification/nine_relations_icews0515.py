import numpy as np,glob
L=''; LC=L+'results/list_controls/'; LM=L+'results/list_models/'
names=["Consult","Engage_in_negotiation","Sign_formal_agreement","Discuss_by_telephone","Meet_at_a_'third'_location","Make_a_visit","Host_a_visit","Provide_military_protection_or_peacekeeping","Receive_deployment_of_peacekeepers"]
R={}
for l in open('data/one_row_per_event/ICEWS05-15_one/relation2id.txt'):
    a,b=l.rstrip('\n').split('\t'); R[a]=int(b)
N=[R[n] for n in names]; print(N)
def one(name):
    g=sorted(set(glob.glob(LC+f'*arrays__{name}.npz')+glob.glob(LM+f'*arrays__{name}.npz')))
    z=np.load(g[0]); q=z['test_question'].astype(int); return q,100/z['test_rank'].astype(float)
G=[]
for s in (0,1,2):
    qa,a=one(f'retemp_i0515_released_seed{s}'); qe,e=one(f'retemp_i0515_strict_seed{s}')
    assert (qa==qe).all(); g=a-e; k=np.isin(qa[:,1]%251,N); G.append(g)
    print(s,round(a.mean(),2),round(e.mean(),2),'q-share %.1f'%(100*k.mean()),'loss share %.1f'%(100*g[k].sum()/g.sum()))
gg=np.mean(G,0); print('3-seed %.1f'%(100*gg[k].sum()/gg.sum()))
