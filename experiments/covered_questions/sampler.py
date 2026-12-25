import numpy as np,pandas as pd
for name,p,end in [("LogCL","work/code/WeiChen3690_LogCL/src/main.py","def test(model"),("OntoTKGE copy","work/code/ldp_OntoTKGE/graph_model/LogCL/utils.py",None)]:
    s=open(p).read(); i=s.index("def get_sample_from_history_graph3("); j=s.index(end) if end else s.find("\ndef ",i+10); j=j if j>0 else len(s)
    cap=[]; G=dict(np=np,pd=pd,torch=__import__("torch"),build_graph=lambda n,r,t,*a:cap.append(np.asarray(t)))
    exec(s[i:j],G)
    A,B,O=0,1,2; nr=2; hist=np.array([[A,1,O],[B,1,O]])     # relation 1 = s, today's relation 0 = r
    sr={}
    for x,r,o in hist.tolist(): sr.setdefault((x,r),set()).add(o); sr.setdefault((o,r+nr),set()).add(x)
    for hidden in (A,B):
        cap.clear(); G["get_sample_from_history_graph3"](hist,sr,np.array([[hidden,0,O]]),3,nr,False,"cpu")
        print(name,"inverse question (O, r^-1, ?) hidden answer","AB"[hidden],"-> inverse graph edges",cap[1][:,:3].tolist())
