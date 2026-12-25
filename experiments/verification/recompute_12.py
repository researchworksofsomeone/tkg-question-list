# arithmetic of the new ablation paragraph (web text of LogCL Tables III and IV) and of the omitted HiSMatch row
full=(48.87,35.67,57.04); woe=(40.34,31.01,46.25); Lwoe=(39.86,30.95,46.16); four={'RE-GCN':(40.39,30.58,48.03),'CEN':(42.20,31.50,46.84),'TiRGN':(44.04,33.66,50.04),'RETIA':(42.76,32.43,47.26)}
print('loss w/o eatt',[round(a-b,2) for a,b in zip(full,woe)],'| L-w/o-eatt',[round(a-b,2) for a,b in zip(full,Lwoe)])
for n,v in four.items(): print(n,'w/o-eatt minus it',[round(a-b,2) for a,b in zip(woe,v)],'| L-w/o-eatt',[round(a-b,2) for a,b in zip(Lwoe,v)],'| full',[round(a-b,2) for a,b in zip(full,v)])
h=(46.42,33.99); print('HiSMatch: our LogCL released',[round(a-b,2) for a,b in zip((46.47,35.46),h)],'strict',[round(a-b,2) for a,b in zip((39.02,29.93),h)])
