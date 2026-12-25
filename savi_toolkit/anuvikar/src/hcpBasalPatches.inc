// Included in hcpField.cpp beside its periodic cell list and phase readers.
// All coordinates here are in the atom list's frame, including periodic lifts.
namespace basalpatch {

double norm2(const A3 &x) { return std::inner_product(x.begin(), x.end(), x.begin(), 0.); }

template <class Visit>
void nearby(const CellList &cl, const A3 &q, double radius, Visit visit) {
  A3 lo=q, hi=q;
  for (int d=0; d<3; ++d) { lo[d]-=radius; hi[d]+=radius; }
  cl.visit(lo,hi,{{false,false,false}},[&](int i,const A3 &) {
    A3 v;
    for (int d=0; d<3; ++d) {
      v[d]=cl.p[i][d]-q[d];
      v[d]-=cl.L[d]*std::nearbyint(v[d]/cl.L[d]);
    }
    if (norm2(v)<=radius*radius) visit(i,v);
  });
}

// Register the 12 nearest neighbours to a basal hexagon and two hollow-site
// triangles. A cubic environment occupies opposite hollows above and below.
bool cubicSite(const CellList &cl, int id, const A3 &unit) {
  std::vector<std::pair<double,A3>> shell;
  const double a=unit[0], h=unit[2]/(2*a);
  nearby(cl,cl.p[id],1.32*a,[&](int j,A3 v) {
    if (j==id) return;
    for (auto &x:v) x/=a;
    shell.emplace_back(norm2(v),v);
  });
  if (shell.size()<12) return false;
  std::partial_sort(shell.begin(),shell.begin()+12,shell.end());
  std::array<std::vector<A3>,3> layers;
  cd orientation{};
  for (int j=0;j<12;++j) {
    const auto &v=shell[j].second;
    const int layer=v[2]<-.5*h ? 0 : (v[2]>.5*h ? 2 : 1);
    layers[layer].push_back(v);
    if (layer==1) orientation+=std::polar(1.,6*std::atan2(v[1],v[0]));
  }
  if (layers[0].size()!=3 || layers[1].size()!=6 || layers[2].size()!=3) return false;
  const double phi=angleOf(orientation)/6;
  auto loss=[&](int layer,double offset) {
    const int n=layer==1 ? 6 : 3;
    const double r=layer==1 ? 1 : 1/std::sqrt(3.);
    int mask=0;
    double error=0;
    for (const auto &v:layers[layer]) {
      int k=imod(std::lround((std::atan2(v[1],v[0])-phi-offset)*n/(2*PI)),n);
      if (mask&(1<<k)) return std::numeric_limits<double>::infinity();
      mask|=1<<k;
      const double theta=phi+offset+2*PI*k/n;
      error+=norm2({{v[0]-r*std::cos(theta),v[1]-r*std::sin(theta),v[2]-(layer-1)*h}});
    }
    return error;
  };
  const double base=loss(1,0);
  const double lower[2]={loss(0,PI/6),loss(0,PI/2)};
  const double upper[2]={loss(2,PI/6),loss(2,PI/2)};
  double cubic=std::min(lower[0]+upper[1],lower[1]+upper[0]);
  double hex=std::min(lower[0]+upper[0],lower[1]+upper[1]);
  return cubic<hex && base+cubic<12*.12*.12;
}

std::string layersAt(const CellList &cl,const A3 &center,const A3 &normal,const A3 &unit) {
  const double h=unit[2]/2, aperture=1.8*unit[0];
  struct Site { A3 delta; double z; };
  std::vector<Site> sites;
  cd intercept{};
  nearby(cl,center,std::hypot(aperture,5*h),[&](int,const A3 &v) {
    double z=std::inner_product(v.begin(),v.end(),normal.begin(),0.);
    if (norm2(v)-z*z>aperture*aperture) return;
    sites.push_back({v,z});
    if (std::abs(z)<2.6*h) intercept+=std::polar(1.,2*PI*z/h);
  });
  double shift=angleOf(intercept)*h/(2*PI);
  std::array<std::array<cd,3>,9> phases{};
  std::array<int,9> count{};
  for (const auto &s:sites) {
    int k=std::lround((s.z-shift)/h);
    if (std::abs(k)>4 || std::abs(s.z-shift-k*h)>=.32*h) continue;
    double x=s.delta[0]/unit[0],y=s.delta[1]/unit[1];
    double g[]={x+y,x-y,2*y};
    for (int t=0;t<3;++t) phases[k+4][t]+=std::polar(1.,2*PI*g[t]);
    ++count[k+4];
  }
  int steps[8]{};
  const double hollow[]={2./3,1./3,1./3};
  for (int j=0;j<8;++j) {
    if (std::min(count[j],count[j+1])<5) continue;
    for (int sign:{-1,1}) {
      bool readable=true;
      for (int t=0;t<3;++t) {
        cd l=phases[j][t]/double(count[j]),r=phases[j+1][t]/double(count[j+1]);
        readable &= std::min(std::abs(l),std::abs(r))>.65 &&
          std::abs(angleOf(r*std::conj(l)*std::polar(1.,-2*PI*sign*hollow[t])))<.8;
      }
      if (readable) steps[j]=sign;
    }
  }
  std::string seq;
  for (int j=1;j<8;++j) {
    int v=steps[j]*steps[j-1];
    seq+=v==0 ? '?' : (v==1 ? 'C' : 'H');
  }
  return seq;
}

void measure(Json &out,const CellList &cl,const A3 &origin,const A3 &unit,
             const std::vector<HcpDefect> &defects, bool partials) {
  std::map<int,std::vector<A3>> groups;
  std::map<int,int> excess;
  for (const auto &d:defects) {
    if (!std::get<3>(d) || std::get<2>(d)<=0) continue;
    int id=std::get<2>(d);
    excess[id]+=std::get<1>(d)?1:-1;
    if (std::get<1>(d)) groups[id].push_back(std::get<0>(d));
  }
  out.o<<"{\"status\":\"evaluated\",\"clusters\":[";
  bool first=true;
  std::unordered_map<int,bool> classified;
  RimPhase phase{cl,unit,{}};
  for (const auto &g:groups) {
    if (excess[g.first]<=0 || g.second.size()<5) continue;
    // Cut each periodic axis at its largest empty interval. A single
    // peripheral SIA may put the group just over half a cell without making
    // the actual fault sheets extensive. Require bulk outside the window.
    A3 lo{},hi{};
    bool isolated=true;
    for (int d=0;d<3;++d) {
      const double L=cl.L[d];
      std::vector<double> axis;
      for (const auto &p:g.second) axis.push_back(pymod(p[d]-origin[d],L));
      std::sort(axis.begin(),axis.end());
      double gap=axis.front()+L-axis.back(), start=axis.front();
      for (size_t i=1;i<axis.size();++i) {
        const double next=axis[i]-axis[i-1];
        if (next>gap) {gap=next; start=axis[i];}
      }
      isolated &= gap>4*unit[0];
      lo[d]=start-2*unit[0];
      hi[d]=start+L-gap+2*unit[0];
    }
    if (!isolated) continue;
    std::set<int> selected;
    cl.visit(lo,hi,{{false,false,false}},[&](int i,const A3 &) {
      auto it=classified.find(i);
      if (it==classified.end()) it=classified.emplace(i,cubicSite(cl,i,unit)).first;
      if (it->second) selected.insert(i);
    });
    std::vector<std::vector<int>> pieces;
    while (!selected.empty()) {
      std::vector<int> ids{*selected.begin()}; selected.erase(ids.front());
      for (size_t j=0;j<ids.size();++j)
        nearby(cl,cl.p[ids[j]],1.25*unit[0],[&](int k,const A3 &) {
          if (selected.erase(k)) ids.push_back(k);
        });
      if (ids.size()>=5) pieces.push_back(std::move(ids));
    }
    std::stable_sort(pieces.begin(),pieces.end(),[](const auto &a,const auto &b){return a.size()>b.size();});
    if (pieces.empty()) continue;
    if (!first) out.o<<',';
    first=false;
    out.o<<"{\"cluster_id\":"<<g.first<<",\"components\":"<<pieces.size()<<",\"patches\":[";
    for (size_t j=0;j<std::min<size_t>(4,pieces.size());++j) {
      const auto &ids=pieces[j];
      std::vector<A3> coords;
      A3 center{};
      for (int i:ids) {
        A3 q=cl.p[i];
        for (int d=0;d<3;++d) {
          q[d]-=cl.L[d]*std::nearbyint((q[d]-cl.p[ids.front()][d])/cl.L[d]);
          center[d]+=q[d]/ids.size();
        }
        coords.push_back(q);
      }
      // Orthogonal least-squares plane, with its smallest covariance axis as normal.
      double cov[3][3]{}, ev[3], axes[3][3];
      for (const auto &q:coords) for (int k=0;k<3;++k) for (int t=0;t<3;++t)
        cov[k][t]+=(q[k]-center[k])*(q[t]-center[t])/ids.size();
      avi::eigh3(cov,ev,axes);
      A3 normal{},absolute{};
      for (int d=0;d<3;++d) {
        normal[d]=axes[d][0]*(axes[2][0]<0?-1:1);
        absolute[d]=origin[d]+pymod(center[d],cl.L[d]);
      }
      if (j) out.o<<',';
      out.o<<"{\"sites\":"<<ids.size()<<",\"center_A\":";out.vec(absolute);
      A3 lower{},upper{};
      for (const auto &q:coords) for (int d=0;d<3;++d) {
        lower[d]=std::min(lower[d],q[d]-center[d]);
        upper[d]=std::max(upper[d],q[d]-center[d]);
      }
      out.o<<",\"offset_bounds_A\":[";out.vec(lower);out.o<<',';out.vec(upper);out.o<<']';
      out.o<<",\"normal\":";out.vec(normal);
      const std::string sequence=normal[2]>std::cos(PI/12) && ev[1]>1.e-8*unit[0]*unit[0] ?
                                  layersAt(cl,center,normal,unit):"???????";
      out.o<<",\"sequence\":\""<<sequence<<"\"";
      if (partials && normal[2]>std::cos(PI/12) && ev[1]>1.e-8*unit[0]*unit[0]) {
        std::vector<A3> surface;
        for (auto q:coords) {
          for (int d=0;d<3;++d) q[d]-=center[d];
          double z=std::inner_product(q.begin(),q.end(),normal.begin(),0.);
          for (int d=0;d<3;++d) q[d]-=z*normal[d];
          surface.push_back(q);
        }
        out.o<<",\"surface_offsets_A\":";out.pts(surface);
        out.o<<",\"edge_probes\":[";
        // Retain unreadable patch geometry as an obstruction to attributing
        // a crossing exclusively to another patch.
        const bool readable=sequence.find('C')!=std::string::npos && sequence.find('?')==std::string::npos;
        for (int station=0;readable && station<8;++station) {
          A3 u{{std::cos(PI*station/4),std::sin(PI*station/4),0}};
          double z=std::inner_product(u.begin(),u.end(),normal.begin(),0.);
          for (int d=0;d<3;++d) u[d]-=z*normal[d];
          double len=std::sqrt(norm2(u));
          for (auto &x:u) x/=len;
          auto projection=[&](const A3 &q){return std::inner_product(u.begin(),u.end(),q.begin(),0.);};
          A3 edge=*std::max_element(surface.begin(),surface.end(),[&](const A3 &p,const A3 &q){
            return projection(p)<projection(q);
          });
          A3 base=center;
          for (int d=0;d<3;++d) base[d]+=edge[d];
          if (station) out.o<<',';
          out.o<<"{\"offset_A\":";out.vec(edge);out.o<<",\"outward\":";out.vec(u);
          out.o<<",\"vectors_sixths\":[";
          int k=0;
          for (double radius:{1.25,1.75,2.25}) {
            if (k++) out.o<<',';
            Sixths measured{};
            if (phase.circle(base,u,normal,radius*unit[0],measured)) out.ivec(measured);
            else out.o<<"null";
          }
          out.o<<"]}";
        }
        out.o<<']';
      }
      out.o<<'}';
    }
    out.o<<"]}";
  }
  out.o<<"]}";
}
} // namespace basalpatch
