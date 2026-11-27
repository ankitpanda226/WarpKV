#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
inline void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}
inline int positive(const char* text, int limit=65536) {
    std::string s(text); std::size_t pos=0; long long n=std::stoll(s,&pos);
    require(pos==s.size() && n>0 && n<=limit,"argument outside supported range");
    return int(n);
}
inline std::vector<float> random_values(std::size_t n, unsigned seed) {
    std::mt19937 gen(seed); std::uniform_real_distribution<float> dist(-0.5f,0.5f);
    std::vector<float> out(n); for (auto& v:out) v=dist(gen); return out;
}
inline float compare(const std::vector<float>& got, const std::vector<float>& ref,
                     float atol=1e-4f, float rtol=1e-3f) {
    require(got.size()==ref.size(),"size mismatch"); float worst=0;
    for (std::size_t i=0;i<got.size();++i) {
        float e=std::abs(got[i]-ref[i]);
        require(std::isfinite(got[i]) && std::isfinite(ref[i]) &&
                e<=atol+rtol*std::abs(ref[i]), "numerical mismatch at index "+std::to_string(i));
        worst=std::max(worst,e);
    }
    return worst;
}
