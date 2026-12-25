// The fixed untrained rule of rule_check.py on any temporal knowledge graph, exact and sparse so that it scales to millions of facts.
// Key of a candidate c for (s,r,?): [on the list under a mirror relation of r], last step (s,r,c) was seen, last step (s,*,c) was seen
// in the same direction, count of c as an answer to r. Compared in that order. Time-aware filter, ties count half, all entities.
// usage: rule_all IN.bin OUT.bin THRESHOLD MINFACTS ; IN: int32 n,NE,NR,test_first_step,train_last_step then n rows (step,s,r,o), sorted, unique
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <array>
using namespace std; typedef int64_t L; typedef vector<array<int,2>> Hist;
struct H{ size_t operator()(L x)const{ uint64_t z=x*0x9E3779B97F4A7C15ull; z^=z>>29; z*=0xBF58476D1CE4E5B9ull; return z^(z>>32);} };
template<class V> using M=unordered_map<L,V,H>;
int main(int c_,char**a){
  FILE*f=fopen(a[1],"rb"); int h[5]; if(fread(h,4,5,f)!=5) return 1; int n=h[0],NE=h[1],NR=h[2],T0=h[3],TR=h[4]; double th=atof(a[3]); int mf=atoi(a[4]);
  vector<array<int,4>> X(n); if(fread(X.data(),16,n,f)!=(size_t)n) return 1; fclose(f);
  vector<int> st; for(int i=0;i<n;i++) if(!i||X[i][0]!=X[i-1][0]) st.push_back(i); st.push_back(n);
  // mirror relations, from training rows only
  vector<L> cnt(NR); M<int> hit; 
  for(size_t d=0;d+1<st.size()&&X[st[d]][0]<=TR;d++){ M<vector<int>> P; for(int i=st[d];i<st[d+1];i++) P[(L)X[i][1]*NE+X[i][3]].push_back(X[i][2]);
    for(int i=st[d];i<st[d+1];i++){ int r=X[i][2]; cnt[r]++; auto q=P.find((L)X[i][3]*NE+X[i][1]); if(q!=P.end()) for(int x:q->second) hit[(L)r*NR+x]++; } }
  vector<int> mir(NR,-1); vector<double> best(NR,0); for(int r=0;r<NR;r++) for(int x=0;x<NR;x++){ auto q=hit.find((L)r*NR+x); if(q!=hit.end()&&cnt[r]>=mf){ double v=q->second/(double)cnt[r]; if(v>=th&&v>best[r]) best[r]=v,mir[r]=x; } }
  int k_=0; for(int r=0;r<NR;r++) if(mir[r]>=0) k_++,fprintf(stderr,"mirror %d -> %d rate %.3f facts %ld\n",r,mir[r],best[r],(long)cnt[r]);
  M<Hist> hs,hsr; M<int> ps,psr; vector<M<int>> pop(2*NR); vector<vector<L>> cc(2*NR),suf(2*NR); vector<int> sufd(2*NR,-1);
  vector<int> ts(NE),tsr(NE); vector<char> inl(NE),sp(NE); vector<vector<int>> prevL(2*NR),dayL(2*NR); f=fopen(a[2],"wb");
  auto run=[&](const vector<array<int,3>>&Y,int k,int d,const M<char>&any){ // Y sorted by (s,r)
    for(size_t i=0;i<Y.size();){ size_t j=i; int s=Y[i][0],r=Y[i][1]; while(j<Y.size()&&Y[j][0]==s&&Y[j][1]==r) j++;
      vector<int> cand; auto q=hs.find((L)s*2+k); if(q!=hs.end()) for(auto&e:q->second){ ts[e[0]]=e[1]; sp[e[0]]=1; cand.push_back(e[0]); }
      auto q2=hsr.find((L)s*2*NR+r); if(q2!=hsr.end()) for(auto&e:q2->second) tsr[e[0]]=e[1];
      if(sufd[r]!=d){ sufd[r]=d; auto&C=cc[r]; auto&S=suf[r]; S.assign(C.size()+1,0); L t=0; for(size_t p=C.size();p-->1;){ S[p]=t; t+=C[p]; } S[0]=t; if(C.empty()) S[0]=0; }
      auto P=[&](int c){ auto z=pop[r].find(c); return z==pop[r].end()?0:z->second; };
      auto gt=[&](int p)->L{ return p<(int)suf[r].size()?suf[r][p]:0; }; auto eq=[&](int p)->L{ return p==0?NE-(L)pop[r].size():(p<(int)cc[r].size()?cc[r][p]:0); };
      int m=mir[r%NR]; float rr[3]; vector<array<float,3>> out(j-i); vector<char> inp(j-i,0);
      size_t base=cand.size();
      for(int v=0;v<3;v++){ // 0 history, 1 previous step's list, 2 this step's list
        if(v==1||v==2){ if(m<0||(v==1?prevL:dayL)[k*NR+m].empty()){ for(auto&o:out) o[v]=o[0]; continue; }
          for(int c:(v==1?prevL:dayL)[k*NR+m]) if(!inl[c]){ inl[c]=1; if(!sp[c]) sp[c]=2,cand.push_back(c); } }
        typedef array<int,4> K; auto key=[&](int c){ return K{inl[c],tsr[c],ts[c],P(c)}; };
        vector<K> ks; ks.reserve(cand.size()); for(int c:cand) ks.push_back(key(c));
        bool srt=j-i>12; vector<K> sk; vector<int> spop; if(srt){ sk=ks; sort(sk.begin(),sk.end()); for(auto&z:ks) spop.push_back(z[3]); sort(spop.begin(),spop.end()); }
        for(size_t x=i;x<j;x++){ int o=Y[x][2]; K w=key(o); L g=0,e=0,pg=0,pe=0; bool lo=!w[0]&&!w[1]&&!w[2]; int p=w[3];
          if(srt){ g=sk.end()-upper_bound(sk.begin(),sk.end(),w); e=upper_bound(sk.begin(),sk.end(),w)-lower_bound(sk.begin(),sk.end(),w);
            if(lo){ pg=spop.end()-upper_bound(spop.begin(),spop.end(),p); pe=upper_bound(spop.begin(),spop.end(),p)-lower_bound(spop.begin(),spop.end(),p); } }
          else for(auto&z:ks){ if(z>w) g++; else if(z==w) e++; if(lo){ pg+=z[3]>p; pe+=z[3]==p; } }
          if(lo){ g+=gt(p)-pg; e+=eq(p)-pe; }
          for(size_t y=i;y<j;y++){ K u=key(Y[y][2]); if(u>w) g--; else if(u==w) e--; } // removes the other answers and itself
          if(v==2) inp[x-i]=inl[o]; out[x-i][v]=1.0/(1+g+e/2.0); }
        for(size_t z=0;z<cand.size();z++) inl[cand[z]]=0; for(size_t z=base;z<cand.size();z++) if(sp[cand[z]]==2) sp[cand[z]]=0; cand.resize(base); }
      for(size_t x=i;x<j;x++){ int o=Y[x][2]; int fl[4]={d,k,r%NR,(m>=0)|(inp[x-i]<<1)|((any.count((L)o*NE+s)?1:0)<<2)|((tsr[o]?1:0)<<3)}; fwrite(fl,4,4,f); fwrite(out[x-i].data(),4,3,f); }
      for(int c:cand) ts[c]=0,sp[c]=0; if(q2!=hsr.end()) for(auto&e:q2->second) tsr[e[0]]=0; i=j; } };
  for(size_t d=0;d+1<st.size();d++){ vector<array<int,3>> Y[2]; for(int i=st[d];i<st[d+1];i++){ auto&x=X[i]; Y[0].push_back({x[1],x[2],x[3]}); Y[1].push_back({x[3],x[2]+NR,x[1]}); }
    bool test=X[st[d]][0]>=T0; for(auto&l:dayL) l.clear(); for(int k=0;k<2;k++){ sort(Y[k].begin(),Y[k].end()); for(auto&y:Y[k]) dayL[y[1]].push_back(y[0]); }
    if(test) for(int k=0;k<2;k++){ M<char> any; for(auto&y:Y[k]) any[(L)y[0]*NE+y[2]]=1; run(Y[k],k,d,any); }
    swap(prevL,dayL);
    for(int k=0;k<2;k++) for(auto&y:Y[k]){ int s=y[0],r=y[1],o=y[2],t=d+1; auto up=[&](Hist&v,M<int>&p,L key){ auto z=p.find(key); if(z==p.end()){ p[key]=v.size(); v.push_back({o,t}); } else v[z->second][1]=t; };
      up(hs[(L)s*2+k],ps,((L)s*2+k)*NE+o); up(hsr[(L)s*2*NR+r],psr,((L)s*2*NR+r)*NE+o);
      int&p=pop[r][o]; if(p) cc[r][p]--; p++; if((int)cc[r].size()<=p) cc[r].resize(p+1); cc[r][p]++; } }
  fclose(f); fprintf(stderr,"%d relations with a mirror\n",k_); }
