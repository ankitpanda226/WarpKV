#pragma once
#include "common.hpp"
struct BenchmarkOptions {
    int heads=8,tokens=513,dim=64,seed=3,iterations=20,order=1;
};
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
        else throw std::runtime_error("unknown option "+flag);
        ++i;
    }
    return o;
}
