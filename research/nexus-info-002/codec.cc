#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>
using U=uint64_t;
constexpr U HALF=1ULL<<31, Q=1ULL<<30, THREE=3*Q, MAX=(1ULL<<32)-1;
struct Cell{ uint32_t key=0xffffffffu; uint16_t n0=0,n1=0; };
static_assert(sizeof(Cell)==8);
struct Model{
    std::vector<Cell> base,specific; int mode,opt; uint32_t a=0,b=0,prefix=1; size_t replacements=0;
    Model(int kib,int m,int o):base(m?256:0),specific(kib*128-base.size()),mode(m),opt(o){}
    Cell& look(){
        uint32_t key=(a<<16)|(b<<8)|prefix; uint32_t h=key*0x9e3779b9u;h^=h>>15;h*=0x85ebca6bu;h^=h>>13;
        Cell&v=specific[h%specific.size()];
        if(v.key!=key){ if(v.key!=0xffffffffu)++replacements; v={key,0,0}; }
        return v;
    }
    static uint32_t p0(const Cell& c){return ((c.n0+1)*65536u)/(c.n0+c.n1+2);}
    uint32_t probability(){
        Cell& c=look();uint32_t ps=p0(c);
        if(!mode)return ps;
        uint32_t pg=p0(base[prefix]);uint32_t ns=c.n0+c.n1;
        const uint32_t k=opt;
        if(mode==1)return (ps*k+pg*(4-k))/4;
        return (ps*ns+pg*k)/(ns+k);
    }
    static void bump(Cell&c,int bit){
        if(c.n0+c.n1>=4094){c.n0/=2;c.n1/=2;}
        if(bit)++c.n1;else ++c.n0;
    }
    void update(int bit){
        bump(look(),bit);if(mode)bump(base[prefix],bit);
        prefix=2*prefix+bit;
        if(prefix>=256){a=b;b=prefix-256;prefix=1;}
    }
};
struct Writer{
    std::vector<uint8_t> buf; int used=0;
    void put(int b){if(!used)buf.push_back(0);buf.back()|=(b<<(7-used));used=(used+1)&7;}
};
struct Reader{const std::vector<uint8_t>& b; size_t at;int get(){size_t i=at++;return i/8<b.size()?(b[i/8]>>(7-i%8))&1:0;}};
void put32(std::vector<uint8_t>&v,uint32_t x){for(int i=0;i<4;++i)v.push_back((x>>(8*i))&255);}
uint32_t get32(const std::vector<uint8_t>&v,size_t pos){uint32_t n=0;for(int i=0;i<4;++i)n|=uint32_t(v.at(pos+i))<<(8*i);return n;}
std::vector<uint8_t> compress(const std::string& text,int kib,int mode,int opt,size_t& r){
    Writer w; put32(w.buf,text.size());put32(w.buf,kib);w.buf.push_back(mode);w.buf.push_back(opt);w.buf.push_back(0);w.buf.push_back(1);
    Model m(kib,mode,opt);U lo=0,hi=MAX,pend=0;
    auto emit=[&](int bit){w.put(bit);while(pend){w.put(bit^1);--pend;}};
    for(unsigned char byte:text)for(int j=7;j>=0;--j){
        int bit=(byte>>j)&1;U split=lo+(((hi-lo+1)*m.probability())>>16)-1;
        if(bit)lo=split+1;else hi=split;
        while(true){
            if(hi<HALF) emit(0);
            else if(lo>=HALF){emit(1);lo-=HALF;hi-=HALF;}
            else if(lo>=Q&&hi<THREE){++pend;lo-=Q;hi-=Q;}
            else break;
            lo<<=1;hi=(hi<<1)+1;
        }
        m.update(bit);
    }
    ++pend;emit(lo>=Q);r=m.replacements;return w.buf;
}
std::string decompress(const std::vector<uint8_t>&v,size_t& r){
    Model m(get32(v,4),v.at(8),v.at(9));Reader reader{v,96};U c=0,lo=0,hi=MAX;
    for(int i=0;i<32;++i)c=(c<<1)|reader.get();
    std::string s(get32(v,0),'\0');
    for(char& byte:s){unsigned result=0;for(int j=0;j<8;++j){
        U split=lo+(((hi-lo+1)*m.probability())>>16)-1;int bit=c>split;
        if(bit)lo=split+1;else hi=split;
        while(true){
            if(hi<HALF){}
            else if(lo>=HALF){lo-=HALF;hi-=HALF;c-=HALF;}
            else if(lo>=Q&&hi<THREE){lo-=Q;hi-=Q;c-=Q;}
            else break;
            lo<<=1;hi=(hi<<1)+1;c=(c<<1)|reader.get();
        }
        result=(result<<1)|bit;m.update(bit);
    }byte=char(result);}
    r=m.replacements;return s;
}
int main(int n,char**args){
    if(n<5)return 2;int k=std::stoi(args[1]),m=std::stoi(args[2]),o=std::stoi(args[3]);
    if(k<4||k>1024||m<0||m>2||(m==1&&(o<0||o>4))||(m==2&&o<=0))return 3;
    for(int i=4;i<n;++i){
        std::ifstream in(args[i],std::ios::binary);if(!in)return 4;
        std::string s{std::istreambuf_iterator<char>(in),{}};
        size_t a=0,b=0;
        auto p=std::chrono::steady_clock::now();auto v=compress(s,k,m,o,a);
        auto q=std::chrono::steady_clock::now();auto d=decompress(v,b);auto r=std::chrono::steady_clock::now();
        if(d!=s||a!=b)throw std::runtime_error("round trip or state trace mismatched");
        std::cout<<args[i]<<','<<s.size()<<','<<v.size()<<','<<a<<','
         <<std::chrono::duration<double,std::milli>(q-p).count()<<','
         <<std::chrono::duration<double,std::milli>(r-q).count()<<'\n';
    }
}
