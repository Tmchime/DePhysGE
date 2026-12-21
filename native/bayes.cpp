#include <vector>
#include <cmath>
#include <random>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <fstream>
#include <string>
using namespace std;
using Vec=vector<double>;
int main(int argc,char** argv){
    if (argc != 3) return 2;
    // Read-only standard input, output directed to standard output by dephysge.baselines.
    const int g=atoi(argv[1]),n=atoi(argv[2]),p=15000;
    if(g<10 || n<g)return 3;
    Vec x(size_t(p)*g),r(g),norm2(p),b(p),sum(p),w(g);
    auto readv=[](Vec& a){if(fread(a.data(),sizeof(double),a.size(),stdin)!=a.size())throw runtime_error("short input");};
    readv(w);readv(r); readv(x);
    double within;
    if(fread(&within,sizeof(double),1,stdin)!=1||within<0)return 4;
    // r_g = sqrt(count_g) * (mean_y_g - intercept - x_g b)
    // Within-genotype SSE stays in the likelihood for the residual variance.
    mt19937_64 rng(20261214);
    normal_distribution<double> normal;
    uniform_real_distribution<double> uniform;
    const double prob=.05,df=5.,s0=(df-2)*.5/(p*prob),se0=(df-2)*.5;
    const double logodds=log(prob/(1-prob));
    auto chi=[&](double dof){return gamma_distribution<double>(dof/2.,2.)(rng);};
    for(int j=0;j<p;j++){
        const double* a=x.data()+size_t(j)*g;
        for(int k=0;k<g;k++)norm2[j]+=a[k]*a[k];
    }
    double ve=.5,mu=0,avg=0,inc=0;
    int kept=0;
    for(int iter=1;iter<=3000;iter++){
        double d=0;
        for(int k=0;k<g;k++)d+=r[k]*w[k];
        d=d/n+normal(rng)*sqrt(ve/n);
        mu+=d;
        for(int k=0;k<g;k++)r[k]-=d*w[k];
        int count=0;
        for(int j=0;j<p;j++){
            const double* a=x.data()+size_t(j)*g;
            double old=b[j],v=(s0+old*old)/chi(df+(old!=0));
            double cross=0;
            for(int k=0;k<g;k++)cross+=a[k]*r[k];
            double prec=norm2[j]+ve/v, m=(cross+old*norm2[j])/prec;
            double lod=logodds+.5*(m*m*prec/ve-log1p(v*norm2[j]/ve));
            b[j]= (uniform(rng)<1./(1.+exp(-lod)))?m+normal(rng)*sqrt(ve/prec):0.;
            count+=b[j]!=0;
            double delta=old-b[j];
            if(delta!=0.)for(int k=0;k<g;k++)r[k]+=a[k]*delta;
        }
        double ss=within;
        for(double e:r)ss+=e*e;
        ve=(se0+ss)/chi(n+df);
        if(!isfinite(ve)||ve<=0||!isfinite(mu))return 5;
        if(iter%100==0)fprintf(stderr,"BayesB iter=%d ve=%g active=%d\n",iter,ve,count);
        if(iter>1000 && iter%5==0){
            kept++;avg+=ve;inc+=count;
            for(int j=0;j<p;j++)sum[j]+=b[j];
        }
    }
    if(kept!=400||inc<=0)return 6;
    for(double& z:sum)z/=kept;
    sum.push_back(avg/kept);sum.push_back(inc/kept);
    return fwrite(sum.data(),sizeof(double),sum.size(),stdout)==sum.size()?0:7;
}
