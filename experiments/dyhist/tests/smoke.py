import json,sys,nbformat,time; from nbclient import NotebookClient
nb=nbformat.read('notebooks/dyhist_list_kaggle.ipynb',4); t=time.time()
try: NotebookClient(nb,timeout=1500,kernel_name='python3').execute(); print('NO ERROR')
except Exception as e: print('ERR',str(e)[-1500:])
for c in nb.cells:
    for o in c.get('outputs',[]): print(o.get('text') or o.get('data',{}).get('text/markdown',''),end='')
print('%.0fs'%(time.time()-t))
