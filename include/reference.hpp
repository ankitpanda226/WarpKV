#pragma once
#include "common.hpp"
constexpr int page_size=16;
struct Cache {
    // heads counts KV heads; query heads are a separate decode/reference shape.
    int heads,tokens,dim,pages;
    std::vector<int> table;
    std::vector<float> k,v;
    Cache(int h,int t,int d,unsigned seed=11):heads(h),tokens(t),dim(d),pages((t+page_size-1)/page_size) {
        require(h>0&&t>0&&d>0,"invalid cache dimensions");
        table.resize(h*pages);
        // Reverse physical order to exercise non-contiguous logical paging.
        for(int i=0;i<h*pages;++i)table[i]=h*pages-1-i;
        k=random_values(std::size_t(h)*pages*page_size*d,seed);
        v=random_values(k.size(),seed+1);
    }
    std::size_t offset(int h,int token) const {
        return (std::size_t(table[h*pages+token/page_size])*page_size+token%page_size)*dim;
    }
};
inline std::vector<float> attention_reference(const std::vector<float>& q,const Cache& cache){
    int t=cache.tokens,d=cache.dim;
    require(!q.empty() && q.size()%d==0,"query shape");
    std::size_t query_heads=q.size()/d;
    require(query_heads<=32 && query_heads>=std::size_t(cache.heads) && query_heads%cache.heads==0,"query/KV head ratio");
    int h=int(query_heads),group=h/cache.heads;
    std::vector<float> out(q.size());std::vector<double> scores(t);
    for(int head=0;head<h;++head){
        for(int token=0;token<t;++token){double score=0;auto off=cache.offset(head/group,token);
            for(int i=0;i<d;++i)score+=double(q[head*d+i])*cache.k[off+i]; scores[token]=score/std::sqrt(double(d));}
        double maximum=*std::max_element(scores.begin(),scores.end()),denom=0;
        for(auto& s:scores){s=std::exp(s-maximum);denom+=s;}
        for(int i=0;i<d;++i){double sum=0;for(int token=0;token<t;++token)sum+=scores[token]*cache.v[cache.offset(head/group,token)+i];out[head*d+i]=float(sum/denom);}
    }
    return out;
}
// CPU model of the stable Split-KV merge, including empty partitions.
struct Partial {double maximum=-std::numeric_limits<double>::infinity(),denom=0;std::vector<double> weighted;};
inline Partial merge(const Partial& a,const Partial& b){
    require(a.weighted.size()==b.weighted.size(),"partial dimension");
    if(a.denom==0)return b;if(b.denom==0)return a;
    double m=std::max(a.maximum,b.maximum),x=std::exp(a.maximum-m),y=std::exp(b.maximum-m);
    Partial r{m,a.denom*x+b.denom*y,a.weighted};
    for(std::size_t i=0;i<r.weighted.size();++i)r.weighted[i]=a.weighted[i]*x+b.weighted[i]*y;
    return r;
}
