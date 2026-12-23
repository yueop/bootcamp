"""Local Korean report generation. The model never calculates measurements."""
import json
import math
import http.client
from time import perf_counter

MODEL = "qwen3:1.7b"
MODES = ("정량 리포트", "쉬운 설명")
INVALID = "부피 또는 박출률을 확인할 수 없습니다. 네 프레임과 좌심실 경계를 다시 확인해 주세요."

def valid(values):
    try:
        d,s,e = [float(values[k]) for k in ("edv","esv","ef")]
        return (all(math.isfinite(v) for v in (d,s,e)) and d >= 0.05 and 0 < s <= d
                and 0 <= e < 100 and math.isclose(e,100*(d-s)/d,abs_tol=0.05))
    except (TypeError,KeyError,ValueError,OverflowError):
        return False

def compose(values,mode):
    d,s,e = [f"{float(values[k]):.1f}" for k in ("edv","esv","ef")]
    if mode==MODES[0]:
        clauses = [
            [f"좌심실 이완기 말 용적은 {d} mL,",f"이완기 말 좌심실 용적은 {d} mL,"],
            [f"수축기 말 용적은 {s} mL이며",f"수축기 말에는 {s} mL로"],
            [f"추정 박출률은 {e}%입니다.",f"박출률은 {e}%로 추정됩니다."]]
    elif mode==MODES[1]:
        clauses = [
            ["좌심실에 채워진 혈액 중","좌심실 안에 있던 혈액의"],
            [f"약 {e}%가",f"약 {e}%가 한 번의 수축으로"],
            ["심장이 수축할 때 빠져나간 것으로 추정됩니다.","몸으로 나간 것으로 추정됩니다."]]
    else:
        raise ValueError("Unknown mode")
    return [" ".join([a,b,c]) for a in clauses[0] for b in clauses[1] for c in clauses[2]
            if not ("한 번" in b and "수축할 때" in c) and not ("혈액의" in a and "한 번" not in b)]

def ask(payload,timeout):
    conn=http.client.HTTPConnection("127.0.0.1",11434,timeout=timeout)
    try:
        conn.request("POST","/api/chat",json.dumps(payload).encode(),{"Content-Type":"application/json"})
        r=conn.getresponse()
        if r.status!=200:raise RuntimeError(f"HTTP {r.status}")
        return json.loads(json.loads(r.read(32768))["message"]["content"])["line"]
    finally:
        conn.close()

def generate_report(values,mode=MODES[0],poor=False,timeout=8):
    if not valid(values):return INVALID,"입력 확인 필요",0.
    choices=compose(values,mode)
    suffix=" 영상 품질이 낮아 원본과 경계를 대조해 주세요." if poor else ""
    start=perf_counter()
    fields={k:round(float(values[k]),1) for k in ("edv","esv","ef")}
    # Only permit sentences containing the exact displayed numbers, labels and units.
    schema={"type":"object","properties":{"line":{"type":"string","enum":choices}},"required":["line"],"additionalProperties":False}
    prompt=f"좌심실 측정 결과를 {mode} 형식의 자연스러운 한국어 한 문장으로 작성하세요. EDV와 ESV 단위는 mL, EF는 %입니다. 수치는 그대로 쓰고 진단이나 치료 권고는 쓰지 마세요. 쉬운 설명은 한 번의 수축을 기준으로 표현하세요. {fields}"
    payload={"model":MODEL,"messages":[{"role":"user","content":prompt}],"format":schema,
             "think":False,"stream":False,"keep_alive":"30m","options":{"temperature":0,"num_ctx":2048,"num_predict":140}}
    try:
        line=ask(payload,timeout)
        if line not in choices:raise ValueError("Unverified response")
        status="Qwen3 1.7B · 제한된 문장 생성"
    except (OSError,http.client.HTTPException,RuntimeError,KeyError,TypeError,ValueError) as exc:
        line=choices[0]
        status=f"기본 문장 · Qwen 응답 확인 실패 ({type(exc).__name__})"
    return line+suffix,status,perf_counter()-start

def show_report(values,context,poor=False):
    import streamlit as st
    st.subheader("한 줄 리포트")
    st.caption("교육용 추정치입니다. 원본 영상과 분할 경계를 함께 확인하세요.")
    if not valid(values):
        st.warning(INVALID)
        st.session_state.pop("last_report",None)
        return
    mode=st.radio("표현 방식",MODES,horizontal=True)
    signature=(context,mode,poor,tuple(float(values[k]) for k in ('edv','esv','ef')))
    if st.button("리포트 생성",type="primary"):
        with st.spinner("로컬 Qwen에서 문장을 생성하고 있습니다."):
            st.session_state.last_report=(signature,generate_report(values,mode,poor))
    prev=st.session_state.get("last_report")
    if prev and prev[0]==signature:
        line,status,seconds=prev[1]
        st.info(line)
        st.caption(f"{status} · {seconds:.2f}초 · 예측 마스크 기준")
        st.download_button("문장 저장",line.encode("utf-8-sig"),"report.txt","text/plain")
