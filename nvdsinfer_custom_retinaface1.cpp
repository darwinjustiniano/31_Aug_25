// ~/ds_retinaface/nvdsinfer_custom_retinaface.cpp
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <cstring>
#include "nvdsinfer_custom_impl.h"

// IoU helper
static inline float iou01(float ax1,float ay1,float ax2,float ay2,
                          float bx1,float by1,float bx2,float by2){
  float x1=std::max(ax1,bx1), y1=std::max(ay1,by1);
  float x2=std::min(ax2,bx2), y2=std::min(ay2,by2);
  float w=std::max(0.0f,x2-x1), h=std::max(0.0f,y2-y1);
  float inter=w*h;
  float a=std::max(0.0f,ax2-ax1)*std::max(0.0f,ay2-ay1);
  float b=std::max(0.0f,bx2-bx1)*std::max(0.0f,by2-by1);
  float uni=a+b-inter+1e-9f;
  return inter/uni;
}

// Prior anchors for strides 8/16/32, mins {16,32},{64,128},{256,512}
static std::vector<float> build_priors(int inW,int inH){
  const int strides[3]={8,16,32};
  const int mins0[2]={16,32}, mins1[2]={64,128}, mins2[2]={256,512};
  const int* mins[3]={mins0,mins1,mins2};
  std::vector<float> pri; pri.reserve(18000*4);
  for(int si=0;si<3;++si){
    int s=strides[si], fw=(inW+s-1)/s, fh=(inH+s-1)/s;
    for(int y=0;y<fh;++y) for(int x=0;x<fw;++x){
      float cx=(x+0.5f)*s/float(inW), cy=(y+0.5f)*s/float(inH);
      for(int k=0;k<2;++k){
        float pw=mins[si][k]/float(inW), ph=mins[si][k]/float(inH);
        pri.push_back(cx); pri.push_back(cy); pri.push_back(pw); pri.push_back(ph);
      }
    }
  }
  return pri;
}

extern "C"
bool NvDsInferParseCustomRetinaFace(
  std::vector<NvDsInferLayerInfo> const& outLayers,
  NvDsInferNetworkInfo const& net,
  NvDsInferParseDetectionParams const& detParams,
  std::vector<NvDsInferObjectDetectionInfo>& objs)
{
  // Find outputs by last dim: 4 (boxes), 2 (cls). (Landmarks ignored for OSD.)
  const float *boxes=nullptr,*cls=nullptr; size_t Nbox=0,Ncls=0;
  for(auto const& L: outLayers){
    if(!L.buffer) continue;
    auto d=L.inferDims; size_t elems=1; for(int i=0;i<d.numDims;i++) elems*=d.d[i];
    int last=d.d[d.numDims-1];
    const float* p=static_cast<const float*>(L.buffer);
    if(last==4){ boxes=p; Nbox=elems/4; }
    else if(last==2){ cls=p; Ncls=elems/2; }
  }
  if(!boxes || !cls || Nbox!=Ncls) return false;

  const int inW=net.width, inH=net.height;
  static std::vector<float> s_priors; static int sW=0,sH=0;
  if(s_priors.empty()||sW!=inW||sH!=inH){ s_priors=build_priors(inW,inH); sW=inW; sH=inH; }

  const float var_xy=0.1f, var_wh=0.2f;

  // Thresholds: from config if present, else defaults
  float pre_thr = 0.60f; // DETECT_SCORE_THRESH
  if(!detParams.perClassPreclusterThreshold.empty())
    pre_thr = detParams.perClassPreclusterThreshold[0];
  const float nms_iou=0.40f; // NMS_IOU_THRESH
  const int   topk=800;      // PRE_NMS_TOPK

  // Softmax prob for face class
  std::vector<float> prob; prob.reserve(Ncls);
  for(size_t i=0;i<Ncls;i++){
    float a=cls[2*i], b=cls[2*i+1];
    float m=std::max(a,b);
    float ea=std::exp(a-m), eb=std::exp(b-m);
    prob.push_back(eb/(ea+eb+1e-9f));
  }

  // Pre-filter & topK
  std::vector<int> idx; idx.reserve(Nbox);
  for(size_t i=0;i<Nbox;i++) if(prob[i]>=pre_thr) idx.push_back((int)i);
  if(idx.empty()) return true;
  if((int)idx.size()>topk){
    std::nth_element(idx.begin(), idx.end()-topk, idx.end(),
      [&](int i,int j){ return prob[i]<prob[j]; });
    idx.erase(idx.begin(), idx.end()-topk);
  }

  struct B{ float x1,y1,x2,y2,p; };
  std::vector<B> cand; cand.reserve(idx.size());
  for(int id: idx){
    const float* b=boxes+4*id;
    float cxp=s_priors[4*id], cyp=s_priors[4*id+1];
    float wp =s_priors[4*id+2], hp =s_priors[4*id+3];
    float cx=cxp + b[0]*var_xy*wp;
    float cy=cyp + b[1]*var_xy*hp;
    float w =wp * std::exp(b[2]*var_wh);
    float h =hp * std::exp(b[3]*var_wh);
    float x1=(cx-0.5f*w)*inW, y1=(cy-0.5f*h)*inH;
    float x2=(cx+0.5f*w)*inW, y2=(cy+0.5f*h)*inH;
    cand.push_back({x1,y1,x2,y2, prob[id]});
  }

  std::sort(cand.begin(), cand.end(), [](const B&a,const B&b){return a.p>b.p;});
  std::vector<char> dead(cand.size(),0);
  for(size_t i=0;i<cand.size();++i){
    if(dead[i]) continue;
    const B&a=cand[i];
    NvDsInferObjectDetectionInfo o;
    o.classId=0; o.detectionConfidence=a.p;
    o.left=a.x1; o.top=a.y1; o.width=(a.x2-a.x1); o.height=(a.y2-a.y1);
    objs.push_back(o);
    for(size_t j=i+1;j<cand.size();++j){
      if(!dead[j]){
        const B&b=cand[j];
        if(iou01(a.x1,a.y1,a.x2,a.y2, b.x1,b.y1,b.x2,b.y2)>nms_iou) dead[j]=1;
      }
    }
  }
  return true;
}

extern "C" bool NvDsInferInitialize(){ return true; }
extern "C" void NvDsInferDeInitialize(){}

