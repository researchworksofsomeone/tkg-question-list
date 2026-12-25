// History and list features of the small network (joint.py / hist_part.py) for chosen steps, sparse. usage: feat IN.bin OUT.bin ROWS LIMIT
// OUT per chosen step: header [step, split(0 train 1 valid 2 test), nU, nq0, nq1, nrow0, nrow1], U ids, pop, A0, A1, G0, G1, then per direction:
// unique (s,r) with history length, pair ids (index in U), 5 features, rows (query index, o, filtered-out list via all rows of the step)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <array>
using namespace std; typedef int64_t L; struct E{int o,t,c;}; typedef vector<E> Hist;
struct H{ size_t operator()(L x)const{ uint64_t z=x*0x9E3779B97F4A7C15ull; z^=z>>29; z*=0xBF58476D1CE4E5B9ull; return z^(z>>32);} };
template<class V> using M=unordered_map<L,V,H>;
int main(int c_,char**a){ FILE*f=fopen(a[1],"rb"); int h[6]; if(fread(h,4,6,f)!=6) return 1; int n=h[0],NE=h[1],NR=h[2],T0=h[3],TR=h[4],V0=h[5]; L ROWS=atol(a[3]),LIM=atol(a[4]);
  vector<array<int,4>> X(n); if(fread(X.data(),16,n,f)!=(size_t)n) return 1; fclose(f);
  vector<int> st; for(int i=0;i<n;i++) if(!i||X[i][0]!=X[i-1][0]) st.push_back(i); st.push_back(n); int D=st.size()-1;
  int s0=TR; while(s0>0&&2L*(st[TR+1]-st[s0-1])<=ROWS) s0--; if(s0>TR) s0=TR; // steps s0..TR train
  auto stride=[&](int x,int y){ int k=1; for(;;k++){ L q=0; for(int i=x;i<y;i+=k) q+=2L*(st[i+1]-st[i]); if(q<=LIM||k>=y-x) return k; } }; int kv=stride(V0,T0),kt=stride(T0,D);
  fprintf(stderr,"train steps %d..%d, valid every %d of %d, test every %d of %d\n",s0,TR,kv,T0-V0,kt,D-T0);
  M<Hist> S,SR; M<int> ps,psr; vector<int> cnt(NE),idx(NE,-1),loc(NE,-1); f=fopen(a[2],"wb"); auto W=[&](const void*p,size_t s,size_t k){ if(k) fwrite(p,s,k,f); };
  for(int d=0;d<D;d++){ vector<array<int,3>> Y[2]; for(int i=st[d];i<st[d+1];i++){ auto&x=X[i]; Y[0].push_back({x[1],x[2],x[3]}); Y[1].push_back({x[3],x[2]+NR,x[1]}); } for(auto&y:Y) sort(y.begin(),y.end());
    int sp=d>=s0&&d<=TR?0:d>=V0&&d<T0&&(d-V0)%kv==0?1:d>=T0&&(d-T0)%kt==0?2:-1;
    if(sp>=0){ vector<int> U; auto add=[&](int e){ if(idx[e]<0) idx[e]=U.size(),U.push_back(e); return idx[e]; };
      for(int e=0;e<NE;e++) if(cnt[e]) add(e);
      vector<int> ql[2],pi[2],rows[2]; vector<float> pf[2]; M<float> A[2],G[2];
      for(int k=0;k<2;k++) for(size_t i=0;i<Y[k].size();){ size_t j=i; int s=Y[k][i][0],r=Y[k][i][1]; while(j<Y[k].size()&&Y[k][j][0]==s&&Y[k][j][1]==r) j++;
        A[k][add(s)]+=1; auto q=S.find(s); auto q2=SR.find((L)s*2*NR+r); if(q2!=SR.end()) for(size_t z=0;z<q2->second.size();z++){ loc[q2->second[z].o]=z; G[k][add(q2->second[z].o)]+=1; }
        int ln=0; if(q!=S.end()){ Hist v=q->second; auto cmp=[&](const E&x,const E&y){ bool p=loc[x.o]<0,w=loc[y.o]<0; return p!=w?p<w:x.t>y.t; }; size_t m=min<size_t>(200,v.size());
          vector<int> od(v.size()); for(size_t z=0;z<od.size();z++) od[z]=z; auto cm=[&](int x,int y){ if(cmp(v[x],v[y])) return true; if(cmp(v[y],v[x])) return false; return x<y; }; if(m<od.size()) nth_element(od.begin(),od.begin()+m,od.end(),cm);
          for(size_t z=0;z<m;z++){ E&e=v[od[z]]; int w=loc[e.o]; const E*g=w<0?0:&q2->second[w]; pi[k].push_back(add(e.o)); float F[5]={g?1.f:0.f,g?log1pf(d-g->t):0.f,g?log1pf(g->c):0.f,log1pf(d-e.t),log1pf(e.c)}; pf[k].insert(pf[k].end(),F,F+5); } ln=m; }
        if(q2!=SR.end()) for(auto&e:q2->second) loc[e.o]=-1;
        int u=ql[k].size()/3; ql[k].push_back(idx[s]); ql[k].push_back(r); ql[k].push_back(ln); for(size_t x=i;x<j;x++){ rows[k].push_back(u); rows[k].push_back(Y[k][x][2]); } i=j; }
      for(auto&R:rows) for(size_t z=1;z<R.size();z+=2) R[z]=idx[R[z]]; // answers are looked up only after every entity of the step is in
      int nU=U.size(); int hd[9]={d,sp,nU,(int)ql[0].size()/3,(int)ql[1].size()/3,(int)rows[0].size()/2,(int)rows[1].size()/2,(int)pi[0].size(),(int)pi[1].size()}; W(hd,4,9); W(U.data(),4,nU);
      vector<float> z(nU); for(int i=0;i<nU;i++) z[i]=log1pf(cnt[U[i]]); W(z.data(),4,nU); for(auto*B:{A,G}) for(int k=0;k<2;k++){ fill(z.begin(),z.end(),0); for(auto&e:B[k]) z[e.first]=log1pf(e.second); W(z.data(),4,nU); }
      for(int k=0;k<2;k++){ W(ql[k].data(),4,ql[k].size()); W(pi[k].data(),4,pi[k].size()); W(pf[k].data(),4,pf[k].size()); W(rows[k].data(),4,rows[k].size()); } for(int e:U) idx[e]=-1; }
    for(auto&y:Y) for(auto&q:y){ int s=q[0],r=q[1],o=q[2]; auto up=[&](Hist&v,M<int>&p,L key){ auto z=p.find(key); if(z==p.end()){ p[key]=v.size(); v.push_back({o,d,1}); } else { v[z->second].t=d; v[z->second].c++; } };
      up(S[s],ps,(L)s*NE+o); up(SR[(L)s*2*NR+r],psr,((L)s*2*NR+r)*NE+o); cnt[o]++; }
    if(d>=7) for(int i=st[d-7];i<st[d-6];i++) cnt[X[i][1]]--,cnt[X[i][3]]--; }
  fclose(f); }
