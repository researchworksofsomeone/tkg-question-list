import re
exec(open('work/out2/build_report.py').read().split('paps=[')[0].split('def Q')[0].replace("P,C,OUT=sys.argv[1:4]","P=C=OUT=''")) if 0 else None
T={ # RE-GCN, LogCL MRR per dataset family, 0-100
1:dict(i14=(40.39,48.87),i18=(30.58,35.67),i05=(48.03,57.04),gd=(19.64,23.75)),
2:dict(i14=(42.39,48.87),i18=(32.62,35.67),i05=(48.03,57.04),gd=(19.69,23.75)),
3:dict(i18=(32.62,35.67),i05=(48.03,57.04),gd=(19.69,23.75)),
4:dict(i14=(40.4,48.9),i18=(30.6,35.7),i05=(48.0,57.0),gd=(19.6,23.8)),
5:dict(i14=(42.2,48.5),i18=(32.5,35.1),i05=(48.0,56.9),gd=(19.5,23.7),wk=(57.6,74.5)),
6:dict(i14=(42.39,48.87),i18=(32.62,35.67),i05=(48.03,57.04),gd=(19.69,23.75)),
7:dict(i14=(11.75,13.54),i18=(9.47,9.03),i05=(8.87,19.17),gd=(2.22,4.73)),
9:dict(i14=(33.81,39.25),i18=(28.41,30.81),i05=(44.29,51.64),gd=(18.41,22.75))}
T[8]=T[6];T[10]=T[7]
pairs=[(d,v) for t in T.values() for d,v in t.items()]
print(len(pairs),len(set(pairs)), "LogCL higher in",sum(v[1]>v[0] for _,v in pairs))
