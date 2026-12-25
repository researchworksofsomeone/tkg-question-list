import sys;sys.path.insert(0,'work/dyh')
import cProfile,pstats,time; from dy import *; torch.set_num_threads(int(sys.argv[1]))
R=make(arm=sys.argv[2]); R.m.train(); train_step(R,150); s=time.time(); p=cProfile.Profile(); p.enable(); [train_step(R,j) for j in(200,201,202)]; p.disable(); print('PER DAY %.2f'%((time.time()-s)/3)); pstats.Stats(p).sort_stats('tottime').print_stats(14)
