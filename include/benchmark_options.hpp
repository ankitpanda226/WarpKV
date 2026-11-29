#pragma once
#include "common.hpp"
struct BenchmarkOptions {
    int heads=8,tokens=513,dim=64,seed=3,iterations=20,order=1,kv_heads=0;
    std::string splits="all";
};
// tokens-v1, frozen from job 3797 before fresh-shape evaluation.
inline int select_splits(int tokens){
    require(tokens>=1 && tokens<=8192,"invalid token count for split selection");
    return tokens==1?1:(tokens<=32?4:8);
}
inline int requested_splits(const BenchmarkOptions& options){
    if(options.splits=="all")return 0;
    if(options.splits=="auto")return select_splits(options.tokens);
    return positive(options.splits.c_str(),8);
}
inline BenchmarkOptions parse_options(const std::vector<std::string>& args){
    BenchmarkOptions o;std::size_t i=0;
    if(!args.empty() && args[0].rfind("--",0)!=0){
        require(args.size()>=3,"expected HEADS TOKENS DIM");
        o.heads=positive(args[0].c_str(),32);o.tokens=positive(args[1].c_str(),8192);
        o.dim=positive(args[2].c_str(),256);i=3;
    }
    std::vector<std::string> seen;
    while(i<args.size()){
        std::string flag=args[i++];require(i<args.size(),"missing value for "+flag);
        require(std::find(seen.begin(),seen.end(),flag)==seen.end(),"duplicate option "+flag);
        seen.push_back(flag);
        if(flag=="--seed")o.seed=positive(args[i].c_str(),1000000);
        else if(flag=="--iterations")o.iterations=positive(args[i].c_str(),10000);
        else if(flag=="--order")o.order=positive(args[i].c_str(),4);
        else if(flag=="--kv-heads")o.kv_heads=positive(args[i].c_str(),32);
        else if(flag=="--splits"){
            o.splits=args[i];require(o.splits=="all"||o.splits=="auto"||o.splits=="1"||o.splits=="2"||o.splits=="4"||o.splits=="8","invalid split mode");
        }
        else throw std::runtime_error("unknown option "+flag);
        ++i;
    }
    if(o.kv_heads==0)o.kv_heads=o.heads;
    require(o.kv_heads<=o.heads && o.heads%o.kv_heads==0,"query heads must be divisible by KV heads");
    return o;
}
