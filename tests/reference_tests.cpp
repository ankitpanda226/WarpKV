#include "reference.hpp"
#include "benchmark_options.hpp"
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
    auto options=parse_options({"32","8192","256","--seed","123","--iterations","9","--order","4"});
    require(options.heads==32&&options.tokens==8192&&options.dim==256&&options.seed==123&&options.iterations==9&&options.order==4,"benchmark options");
    for(const auto& args:std::vector<std::vector<std::string>>{{"1"},{"33","1","1"},{"1","8193","1"},{"1","1","257"},{"--order","5"},{"--iterations","0"},{"--seed","1","--seed","2"},{"--unknown","1"},{"--seed"}}){
        bool rejected=false;try{parse_options(args);}catch(const std::exception&){rejected=true;}require(rejected,"invalid options accepted");
    }
    Cache same(2,17,7,11),different(2,17,7,99),again(2,17,7,99);
    require(same.k!=different.k&&same.v!=different.v,"seed did not change cache");
    require(different.k==again.k&&different.v==again.v,"seed was not reproducible");
    Cache grouped(2,2,1);std::fill(grouped.k.begin(),grouped.k.end(),0);
    grouped.v[grouped.offset(0,0)]=2;grouped.v[grouped.offset(0,1)]=6;
    grouped.v[grouped.offset(1,0)]=10;grouped.v[grouped.offset(1,1)]=14;
    compare(attention_reference({1,2,3,4},grouped),{4,4,12,12},0,0);
    Cache shared(1,2,1);std::fill(shared.k.begin(),shared.k.end(),0);
    shared.v[shared.offset(0,0)]=2;shared.v[shared.offset(0,1)]=6;
    compare(attention_reference({1,2,3,4},shared),{4,4,4,4},0,0);
    Cache canonical(2,17,7),expanded(8,17,7);auto queries=random_values(8*7,19);
    for(int head=0;head<8;++head)for(int token=0;token<17;++token){
        auto source=canonical.offset(head/4,token),target=expanded.offset(head,token);
        std::copy_n(canonical.k.begin()+source,7,expanded.k.begin()+target);
        std::copy_n(canonical.v.begin()+source,7,expanded.v.begin()+target);
    }
    compare(attention_reference(queries,canonical),attention_reference(queries,expanded),0,0);
    require(canonical.k.size()*4==expanded.k.size(),"GQA cache storage ratio");
    require(parse_options({"8","17","7"}).kv_heads==8,"default MHA KV count");
    require(parse_options({"8","17","7","--kv-heads","2"}).kv_heads==2,"GQA option");
    for(const auto& args:std::vector<std::vector<std::string>>{{"3","17","7","--kv-heads","2"},{"2","17","7","--kv-heads","4"},{"--kv-heads","0"}}){
        bool bad=false;try{parse_options(args);}catch(const std::exception&){bad=true;}require(bad,"bad KV head count accepted");
    }
    bool bad_ratio=false;try{attention_reference({1,2,3},grouped);}catch(const std::exception&){bad_ratio=true;}require(bad_ratio,"invalid query/KV ratio accepted");
    require(requested_splits(parse_options({}))==0,"default comparison mode");
    require(select_splits(1)==1 && select_splits(2)==4 && select_splits(32)==4 && select_splits(33)==8 && select_splits(8192)==8,"split selection boundaries");
    require(requested_splits(parse_options({"1","32","7","--splits","auto"}))==4,"automatic split options");
    for(int splits:{1,2,4,8})require(requested_splits(parse_options({"--splits",std::to_string(splits)}))==splits,"explicit split options");
    for(const auto& mode:{"0","3","16","bad"}){
        bool rejected=false;try{parse_options({"--splits",mode});}catch(const std::exception&){rejected=true;}require(rejected,"invalid split mode accepted");
    }
    std::cout<<"WarpKV reference tests passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
