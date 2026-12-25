import numpy as np
B='work/nng/work/data/raw/data/'; N8=("Consult","Make_a_visit","Host_a_visit","Engage_in_negotiation","Sign_formal_agreement","Discuss_by_telephone","Meet_at_a_'third'_location","Provide_military_protection_or_peacekeeping","Receive_deployment_of_peacekeepers")
print("| relation | "+" | ".join(f"{d}: id, test facts, share" for d in ("ICEWS14","ICEWS18","ICEWS05-15"))+" |\n|---|---|---|---|")
C=[]
for ds in ("ICEWS14s","ICEWS18","ICEWS05-15"):
    nm=[l.rstrip('\n').split('\t')[0].replace(' ','_') for l in open(B+ds+'/relation2id.txt')]; t=np.loadtxt(B+ds+'/test.txt',dtype=np.int64)
    C.append({n:(nm.index(n),int((t[:,1]==nm.index(n)).sum()),len(t)) if n in nm else None for n in N8})
for n in N8: print("|",n.replace('_',' '),"|"," | ".join("not in the data" if c[n] is None else f"{c[n][0]}, {c[n][1]}, {100*c[n][1]/c[n][2]:.2f}%" for c in C),"|")
print("| all |"," | ".join(f"{sum(v[1] for v in c.values() if v)} of {next(v[2] for v in c.values() if v)}, {100*sum(v[1] for v in c.values() if v)/next(v[2] for v in c.values() if v):.1f}%" for c in C),"|")
