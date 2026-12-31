// Physical-space sweep for large tifxyz grids. The predicate comes from the
// upstream Villa header, supplied by the operator. No vendor source is bundled.
// Input: planar little-endian float32 X Y Z, after applying any external mask.
// Output: little-endian uint32 triples (lower quad, higher quad, bitset).
// Quad numbers are row-major with width cols-1. For diagonal d, faces a and b,
// bit (4*d + 2*a + b) indicates a transverse contact. Bit 8 means both quads
// are fully above z=0. With CC_EXTRA bits 9..16 also encode the independent
// positive depth test in the same face order. Detailed counts are a separate JSON record on stderr.
#include "vc_tifxyz_selfcross_impl.hpp"
#ifdef CC_EXTRA
#include "depth.hpp"
#endif
#include <array>
#include <climits>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
using vc_selfcross::Vec3;
using vc_selfcross::Tri;
using vc_selfcross::TOUCH_TOL;
using ID=uint32_t;
using Pos=std::array<float,3>;
struct Hit { ID a,b,bits; };
static_assert(sizeof(Hit)==12);
struct Counts {
    uint64_t total[2][4]={};
    uint64_t positive[2][4]={};
#ifdef CC_EXTRA
    uint64_t penetration[2]={};
#endif
    uint64_t checks=0;
    std::vector<Hit> rows;
    void merge(const Counts& rhs) {
        checks+=rhs.checks;
#ifdef CC_EXTRA
        for(int k=0;k<2;++k) penetration[k]+=rhs.penetration[k];
#endif
        for(int k=0;k<2;++k)for(int j=1;j<=3;++j) {
            total[k][j]+=rhs.total[k][j];
            positive[k][j]+=rhs.positive[k][j];
        }
    }
};
struct Box {
    float lo[3],hi[3];
    int x,y;
    ID first;
};
struct Bin {int x,y; ID index;};
struct Grid {
    int h,w;
    std::vector<float> channels[3];
    explicit Grid(int h1,int w1) : h(h1),w(w1) {
        if(h<2||w<2||int64_t(h)*w>160000000LL)throw std::runtime_error("size outside sweep limits");
    }
    void load(int c,std::istream& data) {
        auto& dst=channels[c];
        dst.resize(size_t(h)*w);
        if(!data.read(reinterpret_cast<char*>(dst.data()),dst.size()*sizeof(float)))
            throw std::runtime_error("short input plane");
        for(float f:dst)if(std::isfinite(f)&&std::abs(f)>1000000.f)
            throw std::runtime_error("coordinate outside indexing limits");
    }
    Pos at(ID i)const {return {channels[0][i],channels[1][i],channels[2][i]};}
    bool valid(ID i)const {
        const auto a=at(i);
        return std::isfinite(a[0])&&std::isfinite(a[1])&&std::isfinite(a[2])&&
               !(a[0]==-1.f&&a[1]==-1.f&&a[2]==-1.f);
    }
    Vec3 point(ID i)const {auto p=at(i);return {p[0],p[1],p[2]};}
    std::array<Vec3,4> corners(ID i)const {return {point(i),point(i+1),point(i+w),point(i+w+1)};}
    bool supported(ID i)const {
        return valid(i)&&valid(i+1)&&valid(i+w)&&valid(i+w+1);
    }
    bool near(ID i)const {
        const auto p=corners(i);
        for(int a=0;a<3;++a)for(int b=a+1;b<4;++b)
            if(vc_selfcross::norm(p[a]-p[b])>60.)return false;
        return true;
    }
    ID quad(ID i)const{return i-i/w;}
};
constexpr int pitch=40;
int cell(double x) {return static_cast<int>(std::floor(x/pitch));}
int begin_cell(double x) {return cell(x-TOUCH_TOL);}
int end_cell(double x) {return cell(x+TOUCH_TOL);}
std::pair<float,float> bounds(const std::vector<float>& p,ID i,int w) {
    auto a=std::minmax(p[i],p[i+1]);
    auto b=std::minmax(p[i+w],p[i+w+1]);
    return {std::min(a.first,b.first),std::max(a.second,b.second)};
}
std::array<Tri,4> faces(const Grid& g,ID i) {
    // Triangle winding and enumeration are the interface of the source predicate.
    auto p=g.corners(i);
    int y=int(i/g.w),x=int(i%g.w);
    return {Tri{p[0],p[1],p[3],y,x,0},Tri{p[0],p[3],p[2],y,x,1},
            Tri{p[0],p[1],p[2],y,x,0},Tri{p[1],p[3],p[2],y,x,1}};
}
void inspect(const Grid& g,const Box& a,const Box& b,Counts& res) {
    for(int axis=0;axis<3;++axis) {
        if(a.hi[axis]<double(b.lo[axis])-TOUCH_TOL||b.hi[axis]<double(a.lo[axis])-TOUCH_TOL)return;
    }
    const ID i=std::min(a.first,b.first),j=std::max(a.first,b.first);
    if((j/g.w-i/g.w)<=1&&std::abs(int(i%g.w)-int(j%g.w))<=1)return;
    ++res.checks;
    const bool pos=a.lo[2]>0.f&&b.lo[2]>0.f;
    auto left=faces(g,i),right=faces(g,j);
    ID bits=0;
    for(int f=0;f<4;++f)for(int t=0;t<2;++t) {
        const int d=f/2;
        auto vote=vc_selfcross::tri_tri(left[f],right[2*d+t]).verdict;
#ifdef CC_EXTRA
        if(cc_depth::proper(left[f],right[2*d+t])){
            ++res.penetration[d];
            bits|=ID(1)<<(9+f*2+t);
        }
#endif
        if(vote==vc_selfcross::NONE)continue;
        res.total[d][int(vote)]++;
        if(pos)res.positive[d][int(vote)]++;
        if(vote==vc_selfcross::TRANSVERSE)bits|=ID(1)<<(f*2+t);
    }
    if(bits)res.rows.push_back({g.quad(i),g.quad(j),bits|(pos?256u:0u)});
}
void sweep(const Grid& g,const std::vector<ID>& ids,int slab,Counts& out) {
    std::vector<Box> boxes;
    boxes.reserve(ids.size());
    std::vector<Bin> bins;
    bins.reserve(ids.size()*2);
    for(ID i:ids) {
        Box a;
        a.first=i;
        for(int c=0;c<3;++c) {
            auto mm=bounds(g.channels[c],i,g.w);
            a.lo[c]=mm.first;
            a.hi[c]=mm.second;
        }
        a.x=begin_cell(a.lo[0]);
        a.y=begin_cell(a.lo[1]);
        for(int y=a.y;y<=end_cell(a.hi[1]);++y)
            for(int x=a.x;x<=end_cell(a.hi[0]);++x)
                bins.push_back({x,y,ID(boxes.size())});
        boxes.push_back(a);
    }
    std::sort(bins.begin(),bins.end(),[](const Bin& a,const Bin& b){
        return std::tie(a.x,a.y,a.index)<std::tie(b.x,b.y,b.index);
    });
    for(size_t start=0,stop; start<bins.size(); start=stop) {
        const auto& anchor=bins[start];
        stop=start+1;
        while(stop<bins.size()&&bins[stop].x==anchor.x&&bins[stop].y==anchor.y)++stop;
        for(size_t l=start;l+1<stop;++l) {
            const Box& a=boxes[bins[l].index];
            for(size_t r=l+1;r<stop;++r) {
                const Box& b=boxes[bins[r].index];
                // Enumerate each quad pair at the first common box bin.
                if(std::max(a.x,b.x)!=anchor.x||std::max(a.y,b.y)!=anchor.y)continue;
                if(begin_cell(std::max(a.lo[2],b.lo[2]))!=slab)continue;
                inspect(g,a,b,out);
            }
        }
    }
}
void describe(const Counts& all,uint64_t n,uint64_t positive,uint64_t dropped,uint64_t count) {
    std::cerr<<"{\"quads\":"<<n<<",\"positive\":"<<positive<<",\"long\":"<<dropped
             <<",\"checks\":"<<all.checks<<",\"pairs\":"<<count;
    for(int side=0;side<2;++side){
        std::cerr<<(side?",\"above\":[":",\"both\":[");
        for(int d=0;d<2;++d){
            const auto& cnt=side?all.positive[d]:all.total[d];
            if(d)std::cerr<<",";
            std::cerr<<"{\"transverse\":"<<cnt[vc_selfcross::TRANSVERSE]
                     <<",\"grazing\":"<<cnt[vc_selfcross::GRAZING]
                     <<",\"coplanar\":"<<cnt[vc_selfcross::COPLANAR]<<"}";
        }
        std::cerr<<"]";
    }
#ifdef CC_EXTRA
    std::cerr<<",\"positive_penetration\":["<<all.penetration[0]<<","<<all.penetration[1]<<"]"
             <<",\"minimum_depth\":"<<cc_depth::cutoff;
#endif
    std::cerr<<"}\n";
}
void scan(const Grid& g,int workers) {
    // Store one integer per quad per intersected slab, never a dense array of triangles.
    std::map<int,std::vector<ID>> spans;
    uint64_t n=0,dropped=0,positive=0;
    for(int r=0;r<g.h-1;++r)for(int c=0;c<g.w-1;++c) {
        const ID i=ID(r*g.w+c);
        if(!g.supported(i))continue;
        if(!g.near(i)){++dropped;continue;}
        auto z=bounds(g.channels[2],i,g.w);
        ++n;
        positive+=z.first>0.f;
        for(int k=begin_cell(z.first);k<=end_cell(z.second);++k)spans[k].push_back(i);
    }
    if(!n)throw std::runtime_error("no triangles");
    using Group=typename std::map<int,std::vector<ID>>::value_type;
    std::vector<const Group*> slabs;
    for(const auto& group:spans)slabs.push_back(&group);
    Counts all;
    uint64_t count=0;
    for(int off=0;off<int(slabs.size());off+=workers) {
        int width=std::min(int(slabs.size())-off,workers);
        std::vector<Counts> block(width);
        std::vector<std::exception_ptr> errors(width);
        #pragma omp parallel for num_threads(workers)
        for(int j=0;j<width;++j) {
            auto& row=*slabs[off+j];
            try {sweep(g,row.second,row.first,block[j]);}
            catch(...){errors[j]=std::current_exception();}
        }
        for(int j=0;j<width;++j) {
            if(errors[j])std::rethrow_exception(errors[j]);
            const auto& v=block[j];
            all.merge(v);
            count+=v.rows.size();
            if(!v.rows.empty()&&!std::cout.write(reinterpret_cast<const char*>(v.rows.data()),
                                              v.rows.size()*sizeof(Hit)))throw std::runtime_error("output failed");
        }
    }
    std::cout.flush();
    if(!std::cout.good())throw std::runtime_error("flush failed");
    describe(all,n,positive,dropped,count);
}
}  // namespace

int main(int argc,char** argv) {
    static_assert(sizeof(float)==4&&std::numeric_limits<float>::is_iec559);
    try {
        if(argc!=4&&argc!=10)
            throw std::runtime_error("expected height width threads [file offset] x 3, otherwise stdin");
        int workers=std::stoi(argv[3]);
        if(workers<1||workers>16)throw std::runtime_error("expected 1..16 threads");
        uint32_t one=1;
        if(*reinterpret_cast<unsigned char*>(&one)!=1)throw std::runtime_error("little-endian only");
        Grid grid(std::stoi(argv[1]),std::stoi(argv[2]));
        std::ios::sync_with_stdio(false);
        std::cin.tie(nullptr);
        for(int i=0;i<3;++i) {
            if(argc==4)grid.load(i,std::cin);
            else {
                std::ifstream f(argv[4+i*2],std::ios::binary);
                const auto start=std::stoll(argv[5+i*2]);
                if(start<0||!f.seekg(start))throw std::runtime_error("cannot open plane at given offset");
                grid.load(i,f);
            }
        }
        if(argc==4&&std::cin.peek()!=std::istream::traits_type::eof())
            throw std::runtime_error("extra bytes");
        scan(grid,workers);
    }
    catch(const std::exception& e) {std::cerr<<"sweep failed: "<<e.what()<<"\n";return 2;}
    return 0;
}
