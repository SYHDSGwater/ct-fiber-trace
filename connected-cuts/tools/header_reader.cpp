// Adapter to the frozen, unmodified Villa self-crossing kernel, 6c180b1.
// Input is int32 rows, cols then row-major float32 XYZ. The Python side
// applies the volume mask and the historical loader's z<=0 rule.
// This is not the original VC3D CLI. It links the identical census header.
#include "vc_tifxyz_selfcross_impl.hpp"
#include <cstdlib>
#include <iostream>
#include <cstring>
#include <string>
using namespace vc_selfcross;
int main(int argc, char**argv) {
    bool detailed=argc>1 && std::string(argv[1])=="pairs";
    int threads=argc>2 ? std::atoi(argv[2]) : 4;
    if(threads<1 || threads>64)return 3;
    int32_t shape[2];
    if(!std::cin.read(reinterpret_cast<char*>(shape),8))return 4;
    if(shape[0]<2 || shape[1]<2 || static_cast<int64_t>(shape[0])*shape[1]>18000000)return 5;
    cv::Mat_<cv::Vec3f> a(shape[0],shape[1]);
    auto bytes=static_cast<std::streamsize>(shape[0])*shape[1]*12;
    if(!a.isContinuous() || !std::cin.read((char*)a.data,bytes))return 6;
    if(std::cin.peek()!=std::istream::traits_type::eof())return 7;
    try {
        for(int diagonal=0;diagonal<2;diagonal++) {
            std::vector<Contact> contacts;
            const auto r=census(a,diagonal,40.,1,60.,threads,contacts);
            std::cout<<diagonal<<" "<<r.triangles<<" "<<r.transverse<<" "<<r.coplanar<<" "<<r.grazing<<" "<<r.quads_dropped<<"\n";
            if(detailed) {
                for(const auto &q:contacts) if(q.verdict==TRANSVERSE) {
                    const int32_t row[]={q.v1,q.u1,q.t1,q.v2,q.u2,q.t2};
                    std::cout.write((const char*)row,sizeof(row));
                }
            }
        }
    } catch(const std::exception& e) {
        std::cerr<<"Villa kernel refused this grid: "<<e.what()<<"\n"; return 10;
    }
    return std::cout.good()?0:11;
}
