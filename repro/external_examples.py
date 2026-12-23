from .external_diagnosis import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

def font(b=False):
    return FontProperties(fname='/mnt/c/Windows/Fonts/malgun'+('bd' if b else '')+'.ttf')

def make():
    names=['CAMUS','Unity','CardiacUDC']
    rows=read(out/'geometry.csv')
    pick={}
    for k in names:
        a=[r for r in rows if r['db']==k]
        mu=np.mean([float(r['dice']) for r in a])
        pick[k]=min(a,key=lambda r:abs(float(r['dice'])-mu))
    write('selection.csv',list(pick.values()))
    chosen={}
    for db,name,g,site,im,gt,n,lv in cases():
        if name==pick[db]['name']:chosen[db]=(im,gt,lv)
        if len(chosen)==3:break
    preds=infer([chosen[k][0].astype(np.float32) for k in names])
    navy='#112F4B'
    fig=plt.figure(figsize=(16,10),facecolor='white')
    def label(x,y,s,size,b=False,c=navy,ha='left'):
        fig.text(x,y,s,fontproperties=font(b),fontsize=size,ha=ha,color=c,va='center')
    label(.035,.953,'같은 모델이 본 세 가지 4CH 초음파',24,True)
    label(.035,.903,'각 평가 집합의 좌심실 Dice 평균에 가장 가까운 한 장씩 선택   ·   화면 비율 유지   ·   숫자는 각 예시의 측정값',13,c='#435D73')
    for i,k in enumerate(names):
        im,gt,lv=chosen[k]
        pred=preds[i]==1
        print(k,im.shape,lv,dice(gt,pred),pick[k]['pct'],pick[k]['ratio'],pick[k]['site'])
        assert abs(lv-dice(gt,pred))<.0001
        x=.035+i*.315
        h,w=im.shape
        label(x,.84,k,18,True)
        label(x+.300,.84,f'LV Dice  {100*lv:.1f}%',15,True,'#006E69','right')
        bg=np.repeat((im.astype(float)/255)[:,:,None],3,axis=2)
        for j,y in enumerate((.496,.151)):
            ax=fig.add_axes([x,y,.300,.328],facecolor='black')
            ax.set_xticks([]);ax.set_yticks([])
            ax.spines[:].set_visible(False)
            img=bg.copy()
            if j:
                for mask,col in [(gt&~pred,[.05,.43,1]),(pred&~gt,[1,.21,.16])]:
                    img[mask]=img[mask]*.36+np.array(col)*.64
            ax.imshow(img,interpolation='bilinear',aspect='equal')
            if j:
                for m,c in [(gt,'#37F4CE'),(pred,'#FFD65E')]:
                    ax.contour(m.astype(float),levels=[.5],colors=[c],linewidths=1.25)
            ax.text(.035,.94,'원본' if not j else '오차',transform=ax.transAxes,va='top',color='white',fontsize=11,fontproperties=font(True),bbox=dict(facecolor='#122F49',edgecolor='none',pad=4))
        label(x+.15,.12,f"화면 내 LV {100*gt.mean():.1f}%   |   예측 면적 / 정답 면적 {pred.sum()/gt.sum():.2f}배",12,True,ha='center')
    handles=[Line2D([],[],color='#0ABA9B',lw=3,label='정답 경계'),Line2D([],[],color='#E8AB12',lw=3,label='E6 예측 경계'),Patch(color='#2374EF',label='누락 (FN)'),Patch(color='#F44336',label='과대 분할 (FP)')]
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,.069),ncol=4,frameon=False,prop=FontProperties(fname=font().get_file(),size=13))
    label(.5,.022,'자료  CAMUS · Unity Imaging Collaborative · CardiacUDC     /     CardiacUDC는 두 구조의 GT가 각각 100픽셀 이상인 집합 사용     /     내부 분석용',10,c='#546B7F',ha='center')
    fig.savefig(out/'four_chamber_examples.png',dpi=180)
    plt.close(fig)

if __name__=='__main__':make()
