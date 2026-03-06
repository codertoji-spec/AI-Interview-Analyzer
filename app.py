"""
app.py — AI Interview Analyzer Dashboard
7-tab Streamlit interface:
  Transcript · Speech · Sentiment · Eye Contact · Emotions · AI Eval · Report
"""

import os, sys, json, time, tempfile
from pathlib import Path
from typing import Dict, Optional

import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="AI Interview Analyzer", page_icon="🎙️",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""<style>
.main{padding-top:.8rem}
.score-card{background:linear-gradient(135deg,#1e3a5f,#2d6a9f);border-radius:12px;
  padding:1.1rem;text-align:center;color:white;margin:.25rem 0;
  box-shadow:0 4px 12px rgba(0,0,0,.2)}
.eye-card{background:linear-gradient(135deg,#1a4a3a,#27ae60);border-radius:12px;
  padding:1.1rem;text-align:center;color:white;margin:.25rem 0}
.emo-card{background:linear-gradient(135deg,#4a1a4a,#8e44ad);border-radius:12px;
  padding:1.1rem;text-align:center;color:white;margin:.25rem 0}
.card-val{font-size:2rem;font-weight:700;line-height:1}
.card-lbl{font-size:.78rem;opacity:.85;margin-top:.2rem}
.metric-pill{display:inline-block;background:#f0f4ff;border:1px solid #c5d5f0;
  border-radius:20px;padding:4px 13px;font-size:.8rem;color:#2c4a7c;margin:3px;font-weight:500}
.section-hdr{background:#f8f9fa;border-left:4px solid #2d6a9f;padding:7px 15px;
  border-radius:0 8px 8px 0;margin-bottom:1rem;font-weight:600;color:#1e3a5f}
.section-hdr-g{background:#f0faf4;border-left:4px solid #27ae60;padding:7px 15px;
  border-radius:0 8px 8px 0;margin-bottom:1rem;font-weight:600;color:#1a5c36}
.section-hdr-p{background:#f8f0fb;border-left:4px solid #8e44ad;padding:7px 15px;
  border-radius:0 8px 8px 0;margin-bottom:1rem;font-weight:600;color:#5b2c6f}
.rec-badge{border-radius:8px;padding:11px 18px;font-size:1.2rem;
  font-weight:700;text-align:center;margin:.5rem 0}
.rec-strong-hire{background:#d4edda;color:#155724;border:2px solid #28a745}
.rec-hire{background:#cce5ff;color:#004085;border:2px solid #007bff}
.rec-borderline{background:#fff3cd;color:#856404;border:2px solid #ffc107}
.rec-no-hire{background:#ffe8cc;color:#804400;border:2px solid #fd7e14}
.rec-strong-no-hire{background:#f8d7da;color:#721c24;border:2px solid #dc3545}
.tx-box{background:#fafbfc;border:1px solid #dde2ea;border-radius:10px;
  padding:1.1rem;font-family:Georgia,serif;font-size:.93rem;line-height:1.75;
  max-height:300px;overflow-y:auto;color:#2c3e50}
.g-box{background:#eafaf1;border-left:4px solid #27ae60;padding:9px 14px;border-radius:6px;margin:4px 0}
.w-box{background:#fef9e7;border-left:4px solid #f39c12;padding:9px 14px;border-radius:6px;margin:4px 0}
.i-box{background:#e8f4fd;border-left:4px solid #2980b9;padding:9px 14px;border-radius:6px;margin:4px 0}
.e-box{background:#fdedec;border-left:4px solid #e74c3c;padding:9px 14px;border-radius:6px;margin:4px 0}
.emo-chip{display:inline-block;padding:3px 11px;border-radius:14px;font-size:.8rem;font-weight:600;margin:3px}
</style>""", unsafe_allow_html=True)

# ── Constants ──────────────────────────────────────────────────────────────────
EMO_COLORS = {"happy":"#27ae60","joy":"#2ecc71","neutral":"#95a5a6","surprise":"#f39c12",
               "sad":"#3498db","sadness":"#2980b9","angry":"#e74c3c","anger":"#c0392b",
               "fear":"#9b59b6","disgust":"#1abc9c"}
EMO_ICONS  = {"happy":"😊","joy":"😊","neutral":"😐","surprise":"😮",
               "sad":"😢","sadness":"😢","angry":"😠","anger":"😠","fear":"😨","disgust":"🤢"}
GAZE_COLORS= {"Camera":"#27ae60","Left":"#3498db","Right":"#e67e22",
               "Down":"#e74c3c","Up":"#9b59b6","Away":"#95a5a6"}

def scolor(s): return "#27ae60" if s>=8 else "#2980b9" if s>=6 else "#f39c12" if s>=4 else "#e74c3c"

def score_bar(label, score, mx=10):
    pct=score/mx*100; c=scolor(score)
    st.markdown(f"""<div style="margin-bottom:9px">
      <div style="display:flex;justify-content:space-between;margin-bottom:2px">
        <span style="font-size:.88rem;color:#444">{label}</span>
        <span style="font-weight:700;color:{c}">{score}/{mx}</span></div>
      <div style="background:#e9ecef;border-radius:6px;height:9px">
        <div style="width:{pct}%;background:{c};border-radius:6px;height:9px"></div>
      </div></div>""", unsafe_allow_html=True)

def kpi(col, cls, ico, val, lbl):
    col.markdown(f'<div class="{cls}"><div class="card-val">{ico} {val}</div>'
                 f'<div class="card-lbl">{lbl}</div></div>', unsafe_allow_html=True)

def chip(emo, pct=None):
    c=EMO_COLORS.get(emo.lower(),"#888")
    t=f"{EMO_ICONS.get(emo.lower(),'')} {emo.title()}{f' {pct:.0f}%' if pct else ''}"
    return f'<span class="emo-chip" style="background:{c}22;color:{c};border:1px solid {c}">{t}</span>'

def senti_badge(s):
    c={"Positive":("#d4edda","#155724"),"Neutral":("#f8f9fa","#383d41"),"Negative":("#f8d7da","#721c24")}.get(s,("#f8f9fa","#383d41"))
    e={"Positive":"😊","Neutral":"😐","Negative":"😟"}.get(s,"❓")
    return f'<span style="background:{c[0]};color:{c[1]};padding:3px 10px;border-radius:12px;font-weight:600">{e} {s}</span>'

def rec_css(r):
    return {"Strong Hire":"rec-strong-hire","Hire":"rec-hire","Borderline":"rec-borderline",
            "No Hire":"rec-no-hire","Strong No Hire":"rec-strong-no-hire"}.get(r,"rec-borderline")

def save_tmp(f):
    sfx=Path(f.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=sfx) as t:
        t.write(f.read()); return t.name

def is_video(fn): return Path(fn).suffix.lower() in {".mp4",".mkv",".avi",".mov",".webm",".flv"}

def gaze_stacked(dist):
    bars="".join(f'<div style="width:{p}%;background:{GAZE_COLORS.get(g,"#888")}" title="{g}: {p}%">&nbsp;</div>'
                 for g,p in sorted(dist.items(),key=lambda x:-x[1]))
    legend=" ".join(f'<span style="font-size:.73rem;margin-right:6px">'
                    f'<span style="color:{GAZE_COLORS.get(g,"#888")}">■</span> {g} {p:.0f}%</span>'
                    for g,p in sorted(dist.items(),key=lambda x:-x[1]))
    return f'<div style="height:22px;border-radius:10px;overflow:hidden;display:flex">{bars}</div><div style="margin-top:4px">{legend}</div>'

# ── Session state ──────────────────────────────────────────────────────────────
for k,v in [("analysis_results",None),("processing",False)]:
    if k not in st.session_state: st.session_state[k]=v

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")
    st.subheader("🎙️ Transcription")
    whisper_model = st.selectbox("Whisper Model",["tiny","base","small","medium"],index=1)

    st.subheader("👤 Candidate Info")
    candidate_name = st.text_input("Name",    value="Candidate")
    job_role       = st.text_input("Job Role",value="Software Engineer")

    st.subheader("🔬 Analysis Modules")
    run_sentiment   = st.checkbox("🎭 Sentiment (BERT)",                 value=True)
    run_eye_contact = st.checkbox("👁️ Eye Contact (MediaPipe)",          value=True, help="Video only")
    run_emotions    = st.checkbox("😮 Emotions (DeepFace + HuggingFace)",value=True)
    use_ai_eval     = st.checkbox("🤖 AI Evaluation (Claude)",           value=True)

    st.markdown("---")
    st.markdown("**Stack:** Whisper · BERT · MediaPipe · DeepFace · Claude")

# ── Header ─────────────────────────────────────────────────────────────────────
h1,h2=st.columns([1,9]); h1.markdown("# 🎙️")
with h2:
    st.title("AI Interview Analyzer")
    st.caption("Upload an interview recording — get a full AI-powered candidate report")
st.markdown("---")

# ── Upload ─────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-hdr">📁 Upload Interview Recording</div>', unsafe_allow_html=True)
up_tab, txt_tab = st.tabs(["📹 Audio / Video Upload", "📝 Paste Transcript"])

uploaded_file=None; manual_transcript=None; audio_duration=0

with up_tab:
    u1,u2=st.columns([3,1])
    with u1:
        uploaded_file=st.file_uploader("MP3·WAV·MP4·MKV·AVI·MOV·M4A·FLAC",
            type=["mp3","wav","mp4","mkv","avi","mov","m4a","flac","ogg"],
            label_visibility="collapsed")
    with u2:
        if uploaded_file:
            st.success(f"✅ {uploaded_file.name}")
            st.caption(f"{uploaded_file.size/1024/1024:.1f} MB")
            if is_video(uploaded_file.name):
                st.info("🎬 Video → Eye Contact & Emotions enabled")

with txt_tab:
    manual_transcript=st.text_area("Paste transcript here:",height=150,
        placeholder="I built an ML pipeline using BERT transformers and deployed on AWS...")
    manual_duration=st.number_input("Speaking duration (s):",min_value=10,max_value=7200,value=120,step=10)

_,btn_col,_=st.columns([1,2,1])
with btn_col:
    analyze_clicked=st.button("🚀 Analyze Interview",use_container_width=True,
                               type="primary",disabled=st.session_state.processing)

# ── Pipeline ───────────────────────────────────────────────────────────────────
if analyze_clicked:
    if not uploaded_file and not manual_transcript:
        st.error("⚠️ Upload a file or paste a transcript first."); st.stop()

    st.session_state.processing=True
    R={}; vid_path=None

    with st.spinner(""):
        prog=st.progress(0); stat=st.empty()

        # STEP 1 — Transcription
        transcript_text=""; segments=[]
        if uploaded_file:
            stat.markdown("**Step 1/6** 🎙️ Transcribing...")
            prog.progress(5)
            fp=save_tmp(uploaded_file)
            if is_video(uploaded_file.name): vid_path=fp
            try:
                sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
                from transcribe_audio import transcribe_file
                tx=transcribe_file(fp, model_size=whisper_model)
                if tx["error"]: st.error(f"❌ {tx['error']}"); st.stop()
                transcript_text=tx["transcript"]; segments=tx["segments"]
                audio_duration=tx["duration_seconds"]; R["transcription"]=tx
                if not is_video(uploaded_file.name):
                    try: os.remove(fp)
                    except: pass
            except Exception as e:
                st.error(f"❌ Transcription: {e}"); st.stop()
        elif manual_transcript:
            transcript_text=manual_transcript.strip(); audio_duration=manual_duration
            R["transcription"]={"transcript":transcript_text,"segments":[],
                "duration_seconds":audio_duration,"word_count":len(transcript_text.split()),
                "language":"en (manual)","processing_time":0}
        prog.progress(18)

        # STEP 2 — Speech
        stat.markdown("**Step 2/6** 🔍 Analysing speech...")
        prog.progress(26)
        try:
            from analyze_speech import analyze_speech
            R["speech_metrics"]=analyze_speech(transcript_text,audio_duration,audio_path=None)
        except Exception as e:
            st.warning(f"⚠️ Speech: {e}")
            R["speech_metrics"]={"wpm":0,"pace":"Unknown","total_words":0,"total_fillers":0,
                "filler_rate":0,"fluency_score":5,"fluency_label":"Unknown","vocabulary":{},
                "structure":{},"speed_metrics":{"score":5,"evaluation":"N/A"},
                "response_length":"Unknown","response_length_score":5,
                "filler_data":{"total_fillers":0,"filler_frequency":{},"filler_rate":0,"severity":"None"}}
        prog.progress(35)

        # STEP 3 — Sentiment
        if run_sentiment:
            stat.markdown("**Step 3/6** 🎭 Sentiment analysis...")
            prog.progress(43)
            try:
                from sentiment_analysis import analyze_sentiment
                R["sentiment"]=analyze_sentiment(transcript_text,include_segments=True)
            except Exception as e:
                st.warning(f"⚠️ Sentiment: {e}")
                R["sentiment"]={"overall_sentiment":"Neutral","overall_confidence":.5,
                    "sentiment_score":0,"positive_ratio":.33,"neutral_ratio":.34,"negative_ratio":.33,
                    "segments":[],"progression":"Unknown","tone_markers":{},"interview_tone":"N/A","error":str(e)}
        else:
            R["sentiment"]={"overall_sentiment":"Neutral","sentiment_score":0,"overall_confidence":.5,
                "positive_ratio":.33,"neutral_ratio":.34,"negative_ratio":.33,
                "segments":[],"progression":"N/A","tone_markers":{},"interview_tone":"Disabled"}
        prog.progress(52)

        # STEP 4 — Eye Contact
        _eye_default={"eye_contact_pct":0,"eye_contact_score":5,"eye_contact_label":"N/A",
            "gaze_distribution":{},"blink_rate_per_min":0,"attention_timeline":[],
            "engagement_score":5,"engagement_label":"N/A","face_detected_pct":0,
            "head_pose_avg":{},"total_frames_analyzed":0,"error":"No video"}
        if run_eye_contact and vid_path:
            stat.markdown("**Step 4/6** 👁️ Detecting eye contact...")
            prog.progress(60)
            try:
                from eye_contact_detector import analyze_eye_contact
                R["eye_contact"]=analyze_eye_contact(vid_path, sample_fps=4)
            except Exception as e:
                st.warning(f"⚠️ Eye contact: {e}")
                d=_eye_default.copy(); d["error"]=str(e); R["eye_contact"]=d
        elif run_eye_contact and not vid_path:
            d=_eye_default.copy(); d["error"]="Eye contact requires a video file"
            R["eye_contact"]=d
        else:
            R["eye_contact"]=_eye_default
        prog.progress(68)

        # STEP 5 — Emotions
        _emo_facial_default={"error":"No video","total_frames":0,"emotion_distribution":{},
            "dominant_emotion":"neutral","positive_pct":0,"negative_pct":0,"neutral_pct":0,
            "interview_score":5,"interview_label":"N/A","emotion_timeline":[],"emotion_arc":"N/A",
            "avg_emotion_scores":{}}
        _emo_text_default={"error":None,"overall_emotion":"neutral","emotion_scores":{},
            "segment_emotions":[],"dominant_emotions":[],"emotion_summary":"N/A"}
        _emo_default={"facial":_emo_facial_default,"text":_emo_text_default,
            "combined_dominant_emotion":"neutral","channel_agreement":"N/A",
            "combined_interview_score":5,"has_facial_data":False,"has_text_data":False}

        if run_emotions:
            stat.markdown("**Step 5/6** 😮 Detecting emotions...")
            prog.progress(76)
            try:
                from emotion_detector import analyze_emotions
                R["emotions"]=analyze_emotions(video_path=vid_path,transcript=transcript_text,sample_fps=2)
            except Exception as e:
                st.warning(f"⚠️ Emotions: {e}")
                d=_emo_default.copy(); d["facial"]["error"]=str(e); R["emotions"]=d
        else:
            R["emotions"]=_emo_default
        prog.progress(82)

        # Cleanup video
        if vid_path and os.path.exists(vid_path):
            try: os.remove(vid_path)
            except: pass

        # STEP 6 — AI Evaluation
        stat.markdown("**Step 6/6** 🤖 AI evaluation...")
        prog.progress(89)
        try:
            from interview_evaluator import generate_evaluation
            R["evaluation"]=generate_evaluation(transcript_text,R["speech_metrics"],R["sentiment"],use_api=use_ai_eval)
        except Exception as e:
            st.warning(f"⚠️ Evaluation: {e}")
            R["evaluation"]={"scores":{k:5 for k in ["communication_clarity","confidence","technical_depth","conciseness","professionalism"]},
                "overall_score":5.0,"strengths":[],"weaknesses":[],"key_observations":[],
                "improvement_suggestions":[],"hiring_recommendation":"Borderline",
                "recommendation_reasoning":"Evaluation failed.","interview_grade":"C",
                "confidence_in_evaluation":"Low","source":"error"}
        prog.progress(100); stat.markdown("✅ **Complete!**")
        time.sleep(.4); stat.empty(); prog.empty()

    st.session_state.analysis_results=R
    st.session_state.processing=False
    st.rerun()

# ── Display ────────────────────────────────────────────────────────────────────
if st.session_state.analysis_results:
    R=st.session_state.analysis_results
    tx_text =R.get("transcription",{}).get("transcript","")
    sp       =R.get("speech_metrics",{})
    se       =R.get("sentiment",{})
    ey       =R.get("eye_contact",{})
    em       =R.get("emotions",{})
    ev       =R.get("evaluation",{})
    sc       =ev.get("scores",{})
    fa       =em.get("facial",{})
    te       =em.get("text",{})

    st.markdown("---"); st.markdown("## 📊 Analysis Results")

    # KPI Row
    cols=st.columns(7)
    kpi(cols[0],"score-card","🎯",f"{ev.get('overall_score',0)}/10","Overall Score")
    kpi(cols[1],"score-card","🗣️",str(sp.get("wpm",0)),"WPM")
    kpi(cols[2],"score-card","⚠️",str(sp.get("total_fillers",0)),"Fillers")
    kpi(cols[3],"score-card","🎭",se.get("overall_sentiment","N/A"),"Sentiment")
    kpi(cols[4],"eye-card",  "👁️",f"{ey.get('eye_contact_pct',0):.0f}%","Eye Contact")
    kpi(cols[5],"emo-card",  "😮",em.get("combined_dominant_emotion","N/A").title(),"Emotion")
    kpi(cols[6],"score-card","🏆",ev.get("interview_grade","N/A"),"Grade")

    st.markdown("---")
    t1,t2,t3,t4,t5,t6,t7=st.tabs([
        "📝 Transcript","🗣️ Speech","🎭 Sentiment",
        "👁️ Eye Contact","😮 Emotions","🤖 AI Eval","📄 Report"])

    # ──────────────────────── TAB 1 TRANSCRIPT ──────────────────────────
    with t1:
        st.markdown('<div class="section-hdr">📝 Transcript</div>', unsafe_allow_html=True)
        meta=R.get("transcription",{})
        c1,c2,c3,c4=st.columns(4)
        c1.metric("Words",meta.get("word_count",0))
        c2.metric("Duration",f"{meta.get('duration_seconds',0):.0f}s")
        c3.metric("Language",meta.get("language","N/A").upper()[:2])
        c4.metric("Processed in",f"{meta.get('processing_time',0):.1f}s")
        if tx_text:
            st.markdown(f'<div class="tx-box">{tx_text}</div>', unsafe_allow_html=True)
        else:
            st.warning("No transcript available.")
        if meta.get("segments"):
            with st.expander("🕐 View with Timestamps"):
                df=pd.DataFrame(meta["segments"])[["start","end","text"]]
                df.columns=["Start (s)","End (s)","Text"]
                st.dataframe(df,use_container_width=True,height=230)

    # ──────────────────────── TAB 2 SPEECH ──────────────────────────────
    with t2:
        st.markdown('<div class="section-hdr">🗣️ Speech Analysis</div>', unsafe_allow_html=True)
        c1,c2=st.columns(2)
        with c1:
            st.subheader("⚡ Speed")
            spd=sp.get("speed_metrics",{}); wpm=sp.get("wpm",0); pace=sp.get("pace","Unknown")
            st.metric("WPM",f"{wpm}",delta=pace,delta_color="normal" if pace=="Optimal" else "off")
            box="g-box" if pace=="Optimal" else "w-box"
            st.markdown(f'<div class="{box}"><strong>Eval:</strong> {spd.get("evaluation","N/A")}</div>',unsafe_allow_html=True)
            st.metric("Total Words",sp.get("total_words",0))
            st.metric("Sentences",sp.get("sentence_count",0))
        with c2:
            st.subheader("⚠️ Filler Words")
            fi=sp.get("filler_data",{}); tf=fi.get("total_fillers",0); fr=fi.get("filler_rate",0); sv=fi.get("severity","None")
            sb={"None":"g-box","Low":"g-box","Moderate":"w-box","High":"w-box","Very High":"e-box"}.get(sv,"i-box")
            st.metric("Filler Count",tf,delta=f"{fr}% of speech",delta_color="inverse")
            st.markdown(f'<div class="{sb}"><strong>Severity:</strong> {sv}</div>',unsafe_allow_html=True)
            freq=fi.get("filler_frequency",{})
            if freq:
                st.bar_chart(pd.DataFrame(list(freq.items())[:10],columns=["Filler","Count"]).set_index("Filler"),height=200)
        st.markdown("---")
        c3,c4=st.columns(2)
        with c3:
            st.subheader("📚 Vocabulary")
            voc=sp.get("vocabulary",{}); rich=voc.get("richness","Unknown")
            st.metric("Unique Words",voc.get("unique_words",0))
            st.metric("Type-Token Ratio",voc.get("ttr",0))
            rc={"Excellent":"g-box","Good":"g-box","Average":"i-box","Limited":"w-box","Poor":"e-box"}.get(rich,"i-box")
            st.markdown(f'<div class="{rc}"><strong>Richness:</strong> {rich}</div>',unsafe_allow_html=True)
        with c4:
            st.subheader("🏗️ Structure")
            st2=sp.get("structure",{}); star=st2.get("star_method",{})
            st.metric("STAR Score",f"{star.get('star_score',0)}/4",
                delta="Structured" if star.get("uses_star") else "No STAR",
                delta_color="normal" if star.get("uses_star") else "off")
            st.markdown(f"""<div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:8px">
                <span class="metric-pill">🔬 Tech: {st2.get("technical_depth",{}).get("level","N/A")}</span>
                <span class="metric-pill">💪 Conf: {st2.get("confidence_indicators",{}).get("confidence","N/A")}</span>
                <span class="metric-pill">📏 Len: {sp.get("response_length","N/A")}</span>
            </div>""",unsafe_allow_html=True)

    # ──────────────────────── TAB 3 SENTIMENT ───────────────────────────
    with t3:
        st.markdown('<div class="section-hdr">🎭 Sentiment Analysis</div>', unsafe_allow_html=True)
        s1,s2=st.columns([1,2])
        with s1:
            ov=se.get("overall_sentiment","Neutral")
            st.markdown(f"""<div style="text-align:center;padding:15px 0">
                <div style="font-size:3rem">{"😊" if ov=="Positive" else "😐" if ov=="Neutral" else "😟"}</div>
                {senti_badge(ov)}
                <div style="margin-top:8px;font-size:.82rem;color:#666">
                    Score: <strong>{se.get("sentiment_score",0):+.3f}</strong> &nbsp;|&nbsp;
                    Conf: <strong>{se.get("overall_confidence",0):.1%}</strong></div>
            </div>""",unsafe_allow_html=True)
            sdf=pd.DataFrame({"Sentiment":["Positive","Neutral","Negative"],
                "Ratio":[se.get("positive_ratio",.33),se.get("neutral_ratio",.34),se.get("negative_ratio",.33)]})
            st.bar_chart(sdf.set_index("Sentiment"),height=170)
        with s2:
            st.subheader("🎯 Tone Markers")
            tm=se.get("tone_markers",{})
            lmap={"High":"#27ae60","Strong":"#27ae60","Medium":"#2980b9","Moderate":"#2980b9","Low":"#f39c12","Weak":"#e74c3c"}
            for lbl,key in [("Enthusiasm","enthusiasm"),("Professionalism","professionalism"),("Achievement Focus","achievements_focus")]:
                lvl=tm.get(key,{}).get("level","N/A"); c=lmap.get(lvl,"#888")
                st.markdown(f'<div style="display:flex;align-items:center;margin-bottom:7px"><span style="min-width:170px;font-size:.88rem">{lbl}</span><span style="background:{c}20;color:{c};border:1px solid {c};padding:2px 12px;border-radius:12px;font-size:.82rem;font-weight:600">{lvl}</span></div>',unsafe_allow_html=True)
            st.markdown(f'<div class="i-box"><strong>Progression:</strong> {se.get("progression","N/A")}<br><strong>Interview Tone:</strong> {se.get("interview_tone","N/A")}</div>',unsafe_allow_html=True)
            segs=se.get("segments",[])
            if segs:
                spdf=pd.DataFrame([{"S":f"S{s['segment_id']}","Score":1 if s["sentiment"]=="Positive" else -1 if s["sentiment"]=="Negative" else 0} for s in segs])
                st.markdown("**📈 Sentiment Progression**")
                st.line_chart(spdf.set_index("S"),height=170)

    # ──────────────────────── TAB 4 EYE CONTACT ─────────────────────────
    with t4:
        st.markdown('<div class="section-hdr-g">👁️ Eye Contact Detection</div>', unsafe_allow_html=True)

        if ey.get("error") and not ey.get("eye_contact_pct",0):
            st.markdown(f'<div class="w-box">ℹ️ {ey["error"]}</div>', unsafe_allow_html=True)
            with st.expander("📖 How It Works"):
                st.markdown("""
**Eye Contact Detection** uses **MediaPipe FaceMesh** (468 facial landmarks) to:

| Signal | Method | Insight |
|--------|--------|---------|
| 👁️ Iris position | Iris landmark centroid relative to eye bounding box | Looking at camera vs away |
| 🗺️ Head pose | solvePnP (6-point 3-D face model) | Yaw / Pitch / Roll angles |
| 💓 Blink rate | Eye Aspect Ratio (EAR) threshold | Stress / nervousness indicator |
| 📊 Attention timeline | Per-5-second buckets | Engagement consistency |

**Gaze Categories:** Camera · Left · Right · Down · Up · Away

*Upload an MP4/AVI/MKV/MOV file to enable this analysis.*
                """)
        else:
            k1,k2,k3,k4,k5=st.columns(5)
            k1.metric("Eye Contact",f"{ey.get('eye_contact_pct',0):.1f}%",delta=ey.get("eye_contact_label","N/A"))
            k2.metric("Engagement",f"{ey.get('engagement_score',0)}/10",delta=ey.get("engagement_label","N/A"))
            br=ey.get("blink_rate_per_min",0)
            k3.metric("Blink Rate",f"{br:.0f}/min",delta="Normal" if 10<=br<=25 else "Abnormal",
                delta_color="normal" if 10<=br<=25 else "off")
            k4.metric("Face Detected",f"{ey.get('face_detected_pct',0):.0f}%")
            k5.metric("Frames",str(ey.get("total_frames_analyzed",0)))

            ec1,ec2=st.columns([1,1])

            with ec1:
                st.subheader("📊 Gaze Distribution")
                dist=ey.get("gaze_distribution",{})
                if dist:
                    st.markdown(gaze_stacked(dist),unsafe_allow_html=True)
                    st.markdown("")
                    gdf=pd.DataFrame(list(dist.items()),columns=["Gaze","% of Time"]).sort_values("% of Time",ascending=False)
                    st.dataframe(gdf,use_container_width=True,hide_index=True)
                hp=ey.get("head_pose_avg",{})
                if hp:
                    st.markdown("---"); st.subheader("🗺️ Head Pose")
                    p1,p2,p3=st.columns(3)
                    p1.metric("Yaw",f"{hp.get('yaw',0):.1f}°")
                    p2.metric("Pitch",f"{hp.get('pitch',0):.1f}°")
                    p3.metric("Roll",f"{hp.get('roll',0):.1f}°")

            with ec2:
                st.subheader("📈 Attention Timeline")
                tl=ey.get("attention_timeline",[])
                if tl:
                    tldf=pd.DataFrame(tl)[["time_sec","eye_contact_pct"]].set_index("time_sec")
                    tldf.index.name="Time (s)"
                    tldf.columns=["Eye Contact %"]
                    st.line_chart(tldf,height=210)
                    with st.expander("🔍 Detailed Timeline"):
                        dtdf=pd.DataFrame(tl)
                        dtdf["time_sec"]=dtdf["time_sec"].apply(lambda x:f"{int(x)//60:02d}:{int(x)%60:02d}")
                        dtdf.columns=["Time","Eye Contact %","Dominant Gaze"]
                        st.dataframe(dtdf,use_container_width=True,hide_index=True)

            st.markdown("---"); st.subheader("💡 Feedback")
            try:
                from eye_contact_detector import get_eye_contact_feedback
                for fb in get_eye_contact_feedback(ey):
                    b="g-box" if "✅" in fb else "w-box" if "⚠️" in fb or "📉" in fb else "i-box"
                    st.markdown(f'<div class="{b}">{fb}</div>',unsafe_allow_html=True)
            except: pass
            st.markdown("---")
            score_bar("Eye Contact Score", ey.get("eye_contact_score",5))

    # ──────────────────────── TAB 5 EMOTIONS ────────────────────────────
    with t5:
        st.markdown('<div class="section-hdr-p">😮 Emotion Detection</div>', unsafe_allow_html=True)

        has_fac=em.get("has_facial_data",False)
        has_txt=em.get("has_text_data",False)
        cdom=em.get("combined_dominant_emotion","neutral")

        k1,k2,k3=st.columns(3)
        k1.metric("Dominant Emotion",cdom.title(),delta=EMO_ICONS.get(cdom,"🎭"))
        k2.metric("Emotion Score",f"{em.get('combined_interview_score',5)}/10")
        k3.metric("Channel Agreement",em.get("channel_agreement","N/A"))

        st.markdown("")
        fc,tc=st.columns(2)

        # Facial column
        with fc:
            st.subheader("🎬 Facial Emotions")
            if fa.get("error") and not has_fac:
                st.markdown(f'<div class="w-box">ℹ️ {fa["error"]}<br><br><strong>Requires video file.</strong></div>',unsafe_allow_html=True)
                with st.expander("📖 How Facial Emotion Detection Works"):
                    st.markdown("""
**Facial Emotion Detection** uses **DeepFace** (primary) or **FER** (fallback) to classify 7 facial expressions from each video frame:

| Emotion | Visual Signal |
|---------|--------------|
| 😊 Happy | Smile, raised cheeks |
| 😐 Neutral | Relaxed facial muscles |
| 😮 Surprise | Raised brows, open mouth |
| 😢 Sad | Downturned mouth, drooping |
| 😠 Angry | Furrowed brows, tight jaw |
| 😨 Fear | Wide eyes, parted lips |
| 🤢 Disgust | Nose wrinkle, raised lip |

Frames are sampled at **2 FPS** and aggregated into a timeline.
                    """)
            else:
                fa_dom=fa.get("dominant_emotion","neutral")
                st.markdown(f"""<div style="text-align:center;padding:14px 0">
                    <div style="font-size:2.8rem">{EMO_ICONS.get(fa_dom,"🎭")}</div>
                    <div style="font-size:1.1rem;font-weight:700;color:{EMO_COLORS.get(fa_dom,'#888')}">{fa_dom.upper()}</div>
                    <div style="font-size:.82rem;color:#666">{fa.get("interview_label","")}</div>
                </div>""",unsafe_allow_html=True)
                p1,p2,p3=st.columns(3)
                p1.metric("😊 Positive",f"{fa.get('positive_pct',0):.0f}%")
                p2.metric("😐 Neutral",f"{fa.get('neutral_pct',0):.0f}%")
                p3.metric("😟 Negative",f"{fa.get('negative_pct',0):.0f}%")
                dist=fa.get("emotion_distribution",{})
                if dist:
                    chips=" ".join(chip(k,v) for k,v in sorted(dist.items(),key=lambda x:-x[1])[:6])
                    st.markdown(chips,unsafe_allow_html=True)
                arc=fa.get("emotion_arc","Stable")
                ab="g-box" if "Positive" in arc or "Improving" in arc else "w-box" if "Declining" in arc or "Tense" in arc else "i-box"
                st.markdown(f'<div class="{ab}" style="margin-top:8px"><strong>Emotion Arc:</strong> {arc}</div>',unsafe_allow_html=True)
                emo_tl=fa.get("emotion_timeline",[])
                if emo_tl:
                    etdf=pd.DataFrame([{"Time(s)":t["time_sec"],"Positive%":t.get("positive_pct",0)} for t in emo_tl]).set_index("Time(s)")
                    st.markdown("**😊 Positive Emotion Over Time**")
                    st.area_chart(etdf,height=160)
                avg_sc=fa.get("avg_emotion_scores",{})
                if avg_sc:
                    with st.expander("📊 Avg Emotion Probabilities"):
                        adf=pd.DataFrame(list(avg_sc.items()),columns=["Emotion","Avg %"]).sort_values("Avg %",ascending=False)
                        st.bar_chart(adf.set_index("Emotion"),height=190)
                score_bar("Facial Emotion Score",fa.get("interview_score",5))

        # Text column
        with tc:
            st.subheader("📝 Transcript Emotions")
            if te.get("error") and not has_txt:
                st.markdown(f'<div class="w-box">ℹ️ {te["error"]}</div>',unsafe_allow_html=True)
            else:
                te_dom=te.get("overall_emotion","neutral")
                te_sc =te.get("emotion_scores",{})
                st.markdown(f"""<div style="text-align:center;padding:14px 0">
                    <div style="font-size:2.8rem">{EMO_ICONS.get(te_dom,"🎭")}</div>
                    <div style="font-size:1.1rem;font-weight:700;color:{EMO_COLORS.get(te_dom,'#888')}">{te_dom.upper()}</div>
                    <div style="font-size:.82rem;color:#666">Detected via BERT NLP</div>
                </div>""",unsafe_allow_html=True)
                top3=te.get("dominant_emotions",[])
                if top3:
                    chips=" ".join(chip(e["emotion"],e["confidence"]*100) for e in top3)
                    st.markdown(chips,unsafe_allow_html=True)
                if te_sc:
                    scdf=pd.DataFrame(list(te_sc.items()),columns=["Emotion","Score"]).sort_values("Score",ascending=False)
                    st.markdown("**Emotion Probability Distribution**")
                    st.bar_chart(scdf.set_index("Emotion"),height=200)
                summ=te.get("emotion_summary","")
                if summ:
                    st.markdown(f'<div class="i-box" style="margin-top:8px">{summ}</div>',unsafe_allow_html=True)
                segs=te.get("segment_emotions",[])
                if segs:
                    with st.expander("🔍 Per-Segment Emotions"):
                        for seg in segs[:12]:
                            dom=seg["dominant_emotion"]; c=EMO_COLORS.get(dom,"#888")
                            st.markdown(f"""<div style="border-left:3px solid {c};padding:5px 9px;margin-bottom:5px;background:{c}11;border-radius:0 6px 6px 0">
                                <span style="color:{c};font-weight:600;font-size:.8rem">{EMO_ICONS.get(dom,"")} {dom.upper()}</span>
                                <div style="font-size:.8rem;color:#555;margin-top:2px">{seg['text_preview']}</div>
                            </div>""",unsafe_allow_html=True)

        st.markdown("---"); st.subheader("💡 Emotion Coaching")
        try:
            from emotion_detector import get_emotion_feedback
            for fb in get_emotion_feedback(em):
                b="g-box" if "✅" in fb else "w-box" if "⚠️" in fb else "i-box"
                st.markdown(f'<div class="{b}">{fb}</div>',unsafe_allow_html=True)
        except: pass

    # ──────────────────────── TAB 6 AI EVAL ─────────────────────────────
    with t6:
        st.markdown('<div class="section-hdr">🤖 AI-Generated Evaluation</div>', unsafe_allow_html=True)
        rec=ev.get("hiring_recommendation","Borderline")
        grade=ev.get("interview_grade","?"); overall=ev.get("overall_score",0)
        rio={"Strong Hire":"🟢","Hire":"🟩","Borderline":"🟡","No Hire":"🟠","Strong No Hire":"🔴"}.get(rec,"⚪")
        st.markdown(f'<div class="rec-badge {rec_css(rec)}">{rio} RECOMMENDATION: {rec.upper()} | Grade: {grade} | Score: {overall}/10</div>',unsafe_allow_html=True)
        st.markdown(f'<div class="i-box">{ev.get("recommendation_reasoning","")}</div>',unsafe_allow_html=True)
        st.markdown("---"); st.subheader("📊 Category Scores")
        s1,s2=st.columns(2)
        items=[("Communication Clarity","communication_clarity"),("Confidence","confidence"),
               ("Technical Depth","technical_depth"),("Conciseness","conciseness"),
               ("Professionalism","professionalism")]
        for i,(lbl,key) in enumerate(items):
            with s1 if i%2==0 else s2: score_bar(lbl, sc.get(key,0))
        st.markdown("---")
        c1,c2=st.columns(2)
        with c1:
            st.subheader("✅ Strengths")
            for s in ev.get("strengths",[]):
                st.markdown(f'<div style="background:#eafaf1;border-left:3px solid #27ae60;padding:7px 11px;border-radius:4px;margin-bottom:5px;font-size:.88rem">{s}</div>',unsafe_allow_html=True)
        with c2:
            st.subheader("⚠️ Weaknesses")
            for w in ev.get("weaknesses",[]):
                st.markdown(f'<div style="background:#fef9e7;border-left:3px solid #f39c12;padding:7px 11px;border-radius:4px;margin-bottom:5px;font-size:.88rem">{w}</div>',unsafe_allow_html=True)
        st.markdown("---")
        o1,o2=st.columns(2)
        with o1:
            st.subheader("📌 Observations")
            for o in ev.get("key_observations",[]): st.markdown(f"- {o}")
        with o2:
            st.subheader("💡 Suggestions")
            for s in ev.get("improvement_suggestions",[]): st.markdown(f"- {s}")
        st.markdown("---")
        st.caption(f"Source: {ev.get('source','?').replace('_',' ').title()} | Confidence: {ev.get('confidence_in_evaluation','?')}")

    # ──────────────────────── TAB 7 REPORT ──────────────────────────────
    with t7:
        st.markdown('<div class="section-hdr">📄 Full Report Export</div>', unsafe_allow_html=True)
        rows=[
            ("Candidate",candidate_name),("Job Role",job_role),
            ("WPM",str(sp.get("wpm",0))),("Pace",sp.get("pace","N/A")),
            ("Filler Words",str(sp.get("total_fillers",0))),
            ("Filler Rate",f"{sp.get('filler_rate',0)}%"),
            ("Sentiment",se.get("overall_sentiment","N/A")),
            ("Eye Contact %",f"{ey.get('eye_contact_pct',0):.1f}%"),
            ("Eye Contact Label",ey.get("eye_contact_label","N/A")),
            ("Blink Rate/min",str(ey.get("blink_rate_per_min",0))),
            ("Engagement Score",f"{ey.get('engagement_score',0)}/10"),
            ("Dominant Facial Emotion",fa.get("dominant_emotion","N/A").title()),
            ("Dominant Text Emotion",te.get("overall_emotion","N/A").title()),
            ("Emotion Arc",fa.get("emotion_arc","N/A")),
            ("Communication Clarity",f"{sc.get('communication_clarity',0)}/10"),
            ("Confidence",f"{sc.get('confidence',0)}/10"),
            ("Technical Depth",f"{sc.get('technical_depth',0)}/10"),
            ("Conciseness",f"{sc.get('conciseness',0)}/10"),
            ("Professionalism",f"{sc.get('professionalism',0)}/10"),
            ("Overall Score",f"{ev.get('overall_score',0)}/10"),
            ("Grade",ev.get("interview_grade","N/A")),
            ("Recommendation",ev.get("hiring_recommendation","N/A")),
        ]
        st.dataframe(pd.DataFrame(rows,columns=["Metric","Value"]),use_container_width=True,hide_index=True)
        st.markdown("---")
        export={"candidate":candidate_name,"job_role":job_role,
            "transcript":tx_text[:1000]+"..." if len(tx_text)>1000 else tx_text,
            "speech":{"wpm":sp.get("wpm"),"pace":sp.get("pace"),"total_words":sp.get("total_words"),
                       "filler_count":sp.get("total_fillers"),"filler_rate":sp.get("filler_rate")},
            "sentiment":{"overall":se.get("overall_sentiment"),"score":se.get("sentiment_score"),
                          "progression":se.get("progression")},
            "eye_contact":{"pct":ey.get("eye_contact_pct"),"label":ey.get("eye_contact_label"),
                            "score":ey.get("eye_contact_score"),"gaze_dist":ey.get("gaze_distribution"),
                            "blink_rate":ey.get("blink_rate_per_min"),"engagement":ey.get("engagement_score")},
            "emotions":{"dominant_facial":fa.get("dominant_emotion"),"dominant_text":te.get("overall_emotion"),
                         "positive_pct":fa.get("positive_pct"),"negative_pct":fa.get("negative_pct"),
                         "emotion_arc":fa.get("emotion_arc"),"combined":em.get("combined_dominant_emotion")},
            "evaluation":{"scores":sc,"overall_score":ev.get("overall_score"),
                           "grade":ev.get("interview_grade"),"recommendation":ev.get("hiring_recommendation"),
                           "strengths":ev.get("strengths"),"weaknesses":ev.get("weaknesses")}}
        st.download_button("📥 Download JSON Report",data=json.dumps(export,indent=2),
            file_name=f"interview_{candidate_name.replace(' ','_')}_report.json",
            mime="application/json",use_container_width=True)
        with st.expander("🔍 View Raw JSON"): st.json(export)

# ── Empty state ────────────────────────────────────────────────────────────────
else:
    st.markdown("""
    <div style="text-align:center;padding:50px 20px;color:#666">
        <div style="font-size:4rem;margin-bottom:12px">🎙️</div>
        <h3 style="color:#444">Ready to Analyze</h3>
        <p>Upload an interview audio or video file, then click <strong>Analyze Interview</strong>.</p>
        <div style="display:flex;justify-content:center;gap:8px;flex-wrap:wrap;margin-top:16px">
            <span class="metric-pill">🎙️ Whisper ASR</span>
            <span class="metric-pill">🔍 Filler Detection</span>
            <span class="metric-pill">⚡ Speaking Speed</span>
            <span class="metric-pill">🎭 BERT Sentiment</span>
            <span class="metric-pill">👁️ Eye Contact</span>
            <span class="metric-pill">😮 Emotions</span>
            <span class="metric-pill">🤖 Claude AI Eval</span>
        </div>
    </div>""", unsafe_allow_html=True)
