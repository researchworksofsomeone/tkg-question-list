src=open('why.py').read(); i=src.index("z=np.load(S"); j=src.index("one=[np"); exec(src[:i]+src[j:src.index("for m,(a,b)")])
import sys; sys.path.insert(0,'work/ctl')
names=[l.split('\t')[0].strip() for l in open(I18+'relation2id.txt',encoding='utf-8')]
N9=("Consult","Make_a_visit","Host_a_visit","Engage_in_negotiation","Sign_formal_agreement","Discuss_by_telephone","Meet_at_a_'third'_location","Provide_military_protection_or_peacekeeping","Receive_deployment_of_peacekeepers")
nine=[k for k,n in enumerate(names) if n.replace(' ','_') in N9]; assert len(nine)==9
P=defaultdict(set)
for s,r,o,t in one[0].tolist(): P[s,o,t].add(r)
c=np.zeros(NR);anyr=np.zeros(NR);same=np.zeros(NR)
for s,r,o,t in one[0].tolist():
    x=P.get((o,s,t),()); c[r]+=1; anyr[r]+=bool(x); same[r]+=r in x
for m,(a,b) in S.items():
    qo,ro=load(a%'released'); _,so=load(a%'strict'); q,r=load(b%'released'); _,s=load(b%'strict'); go,g=ro-so,r-s; rl,ro_=q[:,1]%NR,qo[:,1]%NR
    A=np.isin(rl,nine); Ao=np.isin(ro_,nine)
    print('\n',m,'original: nine %+.2f on %.0f%%, others %+.2f; points from others %.2f | one-row: nine %+.2f on %.0f%%, others %+.2f; points: nine %.2f others %.2f'%(go[Ao].mean(),100*Ao.mean(),go[~Ao].mean(),go[~Ao].sum()/len(go),g[A].mean(),100*A.mean(),g[~A].mean(),g[A].sum()/len(g),g[~A].sum()/len(g)))
    pt=np.array([g[rl==k].sum()/len(g) for k in range(NR)]); 
    for k in np.argsort(-pt)[:9]: w=rl==k; print('   %-42s share %4.1f%% gain %+6.2f points %.2f | same-day reverse row, any relation %.2f'%(names[k][:42],100*w.mean(),g[w].mean(),pt[k],anyr[k]/max(c[k],1)))
