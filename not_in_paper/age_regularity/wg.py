import sys, pickle, time
sys.path.insert(0, "not_in_paper/age_regularity"); import lawr_cond as LC
t0=time.time(); W = LC.witness_table("/tmp/rg/data", sys.argv[1]); pickle.dump(W, open(f"W_{sys.argv[1]}.pkl","wb")); print(sys.argv[1], "done", time.time()-t0)
