from .external_examples import *
def chart():
    a=read(out/'geometry.csv')
    b=read(out/'fixed_center_crop.csv')
    assert len(a)==len(b)==1749 and all(x['name']==y['name'] for x,y in zip(a,b))
    fig,axs=plt.subplots(1,2,figsize=(14,6.6),gridspec_kw={'width_ratios':[1,1.12]})
    fig.subplots_adjust(left=.115,right=.962,top=.71,bottom=.26,wspace=.41)
    navy='#103955'
    teal='#008275'
    def text(x,y,s,size,b=False):
        fig.text(x,y,s,fontproperties=font(b),fontsize=size,color=navy)
    text(.04,.90,'화면 중앙을 확대했을 때 CardiacUDC에서만 뚜렷한 개선이 나타났다',21,True)
    text(.04,.823,'E6 가중치 고정    |    4CH 1,749장    |    정답 위치와 무관하게 상하좌우 10%씩 제외한 뒤 384 × 384로 입력',13)
    ax,ax2=axs
    keys=['CAMUS','Unity','CardiacUDC']
    for i,k in enumerate(keys):
        y=2-i
        r=[x for x in a if x['db']==k]
        v=np.median([float(x['input_width']) for x in r])
        ax.barh(y,v,.55,color=['#2D5C89','#52789B','#177F79'][i])
        ax.text(v-2,y,f'{v:.1f} px',ha='right',va='center',color='white',fontsize=13,weight='bold')
        s=next(x for x in read(out/'crop_summary.csv') if x['dataset']==k)
        for dy,t,c in [(0.17,'original',navy),(-.17,'crop',teal)]:
            val=100*float(s[t])
            ax2.barh(y+dy,val,.29,color=c)
            ax2.text(val-2,y+dy,f'{val:.2f}%',color='white',weight='bold',va='center',ha='right',fontsize=12)
    for axis,title in zip(axs,['입력 영상에서 좌심실 너비 중앙값','원본과 중앙 확대의 평균 LV Dice']):
        axis.set_title(title,fontproperties=font(True),color=navy,fontsize=15,pad=14)
        axis.set_xlim(0,100)
        axis.set_yticks([2,1,0],keys,fontsize=12,color=navy)
        axis.tick_params(length=0,pad=8)
        axis.set_axisbelow(True)
        axis.grid(axis='x',alpha=.18)
        axis.spines[:].set_visible(False)
    ax2.legend(handles=[Patch(color=navy,label='원본'),Patch(color=teal,label='중앙 확대')],loc='upper center',bbox_to_anchor=(.5,-.1),ncol=2,prop=FontProperties(fname=font().get_file(),size=12),frameon=False)
    text(.04,.113,'CAMUS 100장   ·   Unity 238장   ·   CardiacUDC 1,411장',12,True)
    text(.04,.045,'CardiacUDC는 두 구조의 정답이 각각 100픽셀 이상인 집합이다. 기존 평가 영상을 다시 사용한 탐색 실험이며, 제외 영역도 원본 좌표에서 채점했다.',11)
    fig.savefig(out/'crop_comparison.png',dpi=170)
if __name__=='__main__':chart()
