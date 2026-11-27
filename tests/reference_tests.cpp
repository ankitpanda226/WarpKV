#include "reference.hpp"
int main(){try{
    Cache c(1,2,2);c.k.assign(c.k.size(),0);c.v.assign(c.v.size(),0);
    c.v[c.offset(0,0)]=2;c.v[c.offset(0,0)+1]=4;c.v[c.offset(0,1)]=6;c.v[c.offset(0,1)+1]=8;
    compare(attention_reference({1000,-1000},c),{4,6},0,0);
    Cache single(2,1,3);auto out=attention_reference({1,2,3,-1,-2,-3},single);
    for(int h=0;h<2;++h)for(int i=0;i<3;++i)require(out[h*3+i]==single.v[single.offset(h,0)+i],"single token");
    Partial a{1000,1,{2,4}},b{1000,1,{6,8}},empty;empty.weighted={0,0};auto r=merge(merge(a,empty),b);
    require(r.denom==2&&r.weighted[0]/r.denom==4&&r.weighted[1]/r.denom==6,"stable merge");
    Cache paged(2,33,7);require(paged.table[0]!=0,"identity page mapping");
    require(paged.offset(0,15)+7!=paged.offset(0,16),"page boundary was contiguous");
    std::cout<<"WarpKV reference tests passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
