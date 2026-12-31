// Optional numerical test on the same face pairs as the Villa census.
// The difference triangle polytope has two face normals and up to
// nine edge-edge axes, in both orientations. Test all of them.
#pragma once

namespace cc_depth {
using vc_selfcross::Vec3;
using vc_selfcross::Tri;
constexpr double cutoff=1.e-7;
inline bool proper(const Tri& a,const Tri& b) {
    const Vec3 x[]={{0.,0.,0.},a.b-a.a,a.c-a.a};
    const Vec3 y[]={b.a-a.a,b.b-a.a,b.c-a.a};
    const Vec3 u[]={x[1],x[2]-x[1],x[0]-x[2]};
    const Vec3 v[]={y[1]-y[0],y[2]-y[1],y[0]-y[2]};
    auto overlaps=[&](const Vec3& n, bool face){
        const double n2=dot(n,n);
        if(face && n2<=1.e-20)return false;
        if(n2<1.e-24)return true;
        const double a1=dot(n,x[1]),a2=dot(n,x[2]);
        const double b0=dot(n,y[0]),b1=dot(n,y[1]),b2=dot(n,y[2]);
        const double r=std::min(
            std::max({0.,a1,a2})-std::min({b0,b1,b2}),
            std::max({b0,b1,b2})-std::min({0.,a1,a2}));
        return r>0. && r*r>cutoff*cutoff*n2;
    };
    if(!overlaps(cross(u[0],u[1]),true)||!overlaps(cross(v[0],v[1]),true))return false;
    for(const Vec3& p:u)for(const Vec3& q:v)if(!overlaps(cross(p,q),false))return false;
    return true;
}
} // namespace cc_depth
