import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import os
import pandas as pd
from datetime import datetime
import json
import time
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Fake News Detector",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .stApp {
        background: linear-gradient(180deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
    }
    
    .hero-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 40px;
        border-radius: 20px;
        margin-bottom: 30px;
        text-align: center;
        box-shadow: 0 10px 40px rgba(102, 126, 234, 0.3);
    }
    
    .hero-header h1 {
        color: white !important;
        font-size: 3rem !important;
        font-weight: 700 !important;
        margin-bottom: 10px !important;
    }
    
    .hero-header p {
        color: rgba(255,255,255,0.9) !important;
        font-size: 1.2rem !important;
    }
    
    .result-real {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 30px;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 10px 30px rgba(56, 239, 125, 0.3);
        animation: pulse-green 2s infinite;
    }
    
    .result-fake {
        background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%);
        padding: 30px;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 10px 30px rgba(235, 51, 73, 0.3);
        animation: pulse-red 2s infinite;
    }
    
    @keyframes pulse-green {
        0%, 100% { box-shadow: 0 10px 30px rgba(56, 239, 125, 0.3); }
        50% { box-shadow: 0 10px 50px rgba(56, 239, 125, 0.5); }
    }
    
    @keyframes pulse-red {
        0%, 100% { box-shadow: 0 10px 30px rgba(235, 51, 73, 0.3); }
        50% { box-shadow: 0 10px 50px rgba(235, 51, 73, 0.5); }
    }
    
    .result-text {
        color: white !important;
        font-size: 2rem !important;
        font-weight: 700 !important;
        margin: 0 !important;
    }
    
    .confidence-text {
        color: rgba(255,255,255,0.9) !important;
        font-size: 1.2rem !important;
        margin-top: 10px !important;
    }
    
    .metric-card {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.2) 0%, rgba(118, 75, 162, 0.2) 100%);
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    .metric-label {
        color: #a0a0a0;
        font-size: 0.9rem;
        margin-top: 5px;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        border: none !important;
        padding: 12px 25px !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 5px 20px rgba(102, 126, 234, 0.4) !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.6) !important;
    }
    
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

MODEL_PATH = "models/transformer_model_2"
MAX_LENGTH = 384
CHUNK_OVERLAP_RATIO = 0.3

if not os.path.exists(MODEL_PATH):
    st.error("Model not found. Please run `python project.py` first.")
    st.stop()

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    return model, tokenizer

@st.cache_data
def load_metrics():
    metrics_path = os.path.join(MODEL_PATH, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            return json.load(f)
    return None

@st.cache_resource
def load_tfidf_model():
    import pickle
    tfidf_path = os.path.join("models", "tfidf_nb_model.pkl")
    if os.path.isfile(tfidf_path):
        with open(tfidf_path, 'rb') as f:
            obj = pickle.load(f)
            # Support both dict and tuple forms
            if isinstance(obj, dict):
                return obj.get("vectorizer"), obj.get("model")
            elif isinstance(obj, tuple):
                first = obj[0]
                if isinstance(first, dict):
                    return first.get("vectorizer"), first.get("model")
                else:
                    return obj[0], obj[1]
    return None, None

model, tokenizer = load_model()
metrics = load_metrics()
tfidf_vectorizer, tfidf_model = load_tfidf_model()

if "history" not in st.session_state:
    st.session_state.history = []
if "total_analyzed" not in st.session_state:
    st.session_state.total_analyzed = 0
if "total_fake" not in st.session_state:
    st.session_state.total_fake = 0
if "total_real" not in st.session_state:
    st.session_state.total_real = 0

def _aggregate_chunk_logits(full_text: str):
    # Tokenize to ids once without truncation
    ids = tokenizer.encode(full_text, add_special_tokens=True, truncation=False)
    if len(ids) <= MAX_LENGTH:
        inputs = tokenizer(
            full_text,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        with torch.no_grad():
            outputs = model(**inputs)
            return outputs.logits

    step = int(MAX_LENGTH * (1 - CHUNK_OVERLAP_RATIO))
    if step <= 0:
        step = MAX_LENGTH
    logits_sum = None
    count = 0
    for start in range(0, len(ids), step):
        window_ids = ids[start : start + MAX_LENGTH]
        if not window_ids:
            break
        # Ensure special tokens presence per window
        # encode produced ids with specials already; just convert to tensors
        input_ids = torch.tensor([window_ids])
        attention_mask = torch.ones_like(input_ids)
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            cur_logits = outputs.logits
            logits_sum = cur_logits if logits_sum is None else logits_sum + cur_logits
            count += 1
        # Early break if last window didn't reach MAX_LENGTH
        if start + MAX_LENGTH >= len(ids):
            break
    if count == 0:
        # Fallback single pass
        inputs = tokenizer(
            full_text,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        with torch.no_grad():
            outputs = model(**inputs)
            return outputs.logits
    return logits_sum / count

def predict_news(title: str, text: str) -> dict:
    if not title and not text:
        return {"error": "Please provide content"}
    
    # Light normalization to better match training distribution and reduce odd tokens
    def _normalize(s: str) -> str:
        return (
            s.replace("“", '"').replace("”", '"').replace("’", "'")
             .replace("–", "-").replace("—", "-")
        )
    
    input_text = f"{_normalize(title).strip()} {_normalize(text).strip()}".strip()
    
    # Transformer: chunked inference for long inputs
    logits = _aggregate_chunk_logits(input_text)
    probabilities = torch.nn.functional.softmax(logits, dim=1)[0]
    prediction = torch.argmax(logits, dim=1).item()
    
    # Derive label semantics from the model config to avoid hard-coded assumptions
    id2label = getattr(model.config, "id2label", {0: "LABEL_0", 1: "LABEL_1"})
    label2id = getattr(model.config, "label2id", {"LABEL_0": 0, "LABEL_1": 1})

    # Normalize keys to int for id2label
    normalized_id2label = {}
    for k, v in id2label.items():
        try:
            normalized_id2label[int(k)] = v
        except Exception:
            normalized_id2label[k] = v

    # Compute class probabilities aligned with id2label order
    prob_by_id = {i: probabilities[i].item() * 100 for i in range(len(probabilities))}

    # Try to map well-known names; fallback assumes label 1 is 'Real'
    label_pred = normalized_id2label.get(prediction, f"LABEL_{prediction}")
    real_id = None
    fake_id = None
    for k, v in normalized_id2label.items():
        name = str(v).lower()
        if "real" in name:
            real_id = k
        if "fake" in name:
            fake_id = k
    # If labels not explicit, assume binary with id 1 as real
    if real_id is None and len(probabilities) == 2:
        real_id = 1
    if fake_id is None and len(probabilities) == 2:
        fake_id = 0

    prob_real = prob_by_id.get(real_id, 0.0)
    prob_fake = prob_by_id.get(fake_id, 0.0)
    
    is_real = (prediction == real_id) if real_id is not None else (prediction == 1)

    # Add an 'Uncertain' band for near-ties to reduce frustrating misclassifications
    diff = abs(prob_real - prob_fake)
    UNCERTAIN_THRESHOLD = 5.0  # percent
    final_label = "Real" if is_real else "Fake"
    if diff < UNCERTAIN_THRESHOLD:
        final_label = "Uncertain"
    confidence = max(prob_real, prob_fake)

    result = {
        "prediction": final_label,
        "is_real": is_real,
        "confidence": confidence,
        "prob_real": prob_real,
        "prob_fake": prob_fake,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "title": title[:50] + "..." if len(title) > 50 else title,
        "text_length": len(input_text)
    }

    # TF-IDF baseline: evaluate on full text (no chunking)
    if tfidf_vectorizer is not None and tfidf_model is not None:
        full_text = f"{title.strip()} {text.strip()}".strip()
        try:
            X = tfidf_vectorizer.transform([full_text])
            proba = tfidf_model.predict_proba(X)[0] if hasattr(tfidf_model, "predict_proba") else None
            pred = tfidf_model.predict(X)[0]
            # Labels: 0 fake, 1 real per training pipeline
            result["tfidf_prediction"] = "Real" if pred == 1 else "Fake"
            if proba is not None and len(proba) == 2:
                result["tfidf_prob_real"] = float(proba[1] * 100)
                result["tfidf_prob_fake"] = float(proba[0] * 100)
        except Exception:
            pass

    return result

def create_gauge_chart(value, title, color):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={'text': title, 'font': {'size': 16, 'color': 'white'}},
        number={'font': {'size': 36, 'color': 'white'}, 'suffix': '%'},
        gauge={
            'axis': {'range': [0, 100], 'tickcolor': 'white', 'tickfont': {'color': 'white'}},
            'bar': {'color': color},
            'bgcolor': 'rgba(255,255,255,0.1)',
            'borderwidth': 0,
            'steps': [
                {'range': [0, 33], 'color': 'rgba(255,255,255,0.05)'},
                {'range': [33, 66], 'color': 'rgba(255,255,255,0.08)'},
                {'range': [66, 100], 'color': 'rgba(255,255,255,0.12)'}
            ],
        }
    ))
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': 'white'},
        height=220,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    return fig

with st.sidebar:
    st.markdown("## Control Panel")
    st.markdown("---")
    
    st.markdown("### Session Stats")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Analyzed", st.session_state.total_analyzed, delta=None)
    with col2:
        st.metric("Fake Found", st.session_state.total_fake, delta=None)
    
    if st.session_state.total_analyzed > 0:
        fake_pct = (st.session_state.total_fake / st.session_state.total_analyzed) * 100
        st.progress(fake_pct / 100, text=f"Fake Rate: {fake_pct:.1f}%")
    
    st.markdown("---")
    
    st.markdown("### Actions")
    
    if st.button("Clear History", use_container_width=True):
        st.session_state.history = []
        st.session_state.total_analyzed = 0
        st.session_state.total_fake = 0
        st.session_state.total_real = 0
        st.rerun()
    
    if st.session_state.history:
        df_export = pd.DataFrame(st.session_state.history)
        csv = df_export.to_csv(index=False)
        st.download_button(
            "Export CSV",
            csv,
            "fake_news_results.csv",
            "text/csv",
            use_container_width=True
        )

st.markdown("""
<div class="hero-header">
    <h1>Fake News Detector</h1>
    <p>Advanced AI-powered news verification using transformer deep learning</p>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["Analyze", "History"])

with tab1:
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.markdown("### Enter News Article")
        
        title = st.text_area(
            "**Headline / Title**",
            placeholder="Enter the news headline...",
            height=70
        )
        
        text = st.text_area(
            "**Article Content**",
            placeholder="Paste the full article content here for better accuracy...",
            height=200
        )
        
        col_b1, col_b2 = st.columns(2)
        with col_b1:
            analyze_btn = st.button("Analyze", use_container_width=True, type="primary")
        with col_b2:
            clear_btn = st.button("Clear", use_container_width=True)
            if clear_btn:
                st.rerun()
        
        st.markdown("---")
        st.markdown("### Quick Examples")
        
        examples = [
            ("Real - Politics", "Senate Committee Votes on New Healthcare Legislation", 
             "WASHINGTON (Reuters) - The Senate Finance Committee voted on Tuesday to advance a bipartisan healthcare reform bill aimed at lowering prescription drug costs for Medicare recipients. The legislation, which passed by a vote of 15-9, includes provisions to allow Medicare to negotiate drug prices directly with pharmaceutical companies. Senator Maria Collins, a key sponsor of the bill, said the measure would save billions in federal spending while providing relief to millions of seniors. The bill now moves to the full Senate for consideration. Republican Senator John Davis expressed concerns about potential impacts on drug development research but acknowledged the need for cost containment. The Congressional Budget Office estimates the legislation could reduce federal spending by $200 billion over ten years."),
            ("Fake - Opinion", "Trump Just Sent Out The Most EMBARRASSING Tweet Yet; This Is Disturbing", 
             "Donald Trump just couldn't wish Americans a Happy New Year without attacking his enemies and haters. Instead of acting like a president, he had to attack the media again. The former reality show star had just one job to do and he couldn't do it. This is nothing new for Trump. He's been doing this for years. Trump has directed messages to his enemies and haters for every holiday. His holiday tweets are clearly not presidential. How long did he work at Hallmark before becoming President? He's always been like this, the only difference is that his filter has been breaking down. Who, apart from a teenager, uses the term haters? He's a 5 year old. So, to all the people who voted for this thinking he would change once he got into power, you were wrong! 70-year-old men don't change."),
            ("Real - Economy", "U.S. Economy Shows Continued Growth in Third Quarter", 
             "WASHINGTON (Reuters) - The U.S. economy expanded at an annual rate of 2.8 percent in the third quarter, according to revised figures released Thursday by the Commerce Department. The growth was driven by increases in consumer spending and business investment, which offset a decline in exports. Economists surveyed by Reuters had expected the economy to grow at a 2.7 percent rate. Consumer spending, which accounts for more than two-thirds of U.S. economic activity, increased at a 2.9 percent pace. The Federal Reserve has said it expects the economy to continue growing at a moderate pace, with unemployment remaining low and inflation gradually moving toward its 2 percent target."),
            ("Fake - Conspiracy", "BREAKING: Scientists Discover Government Has Been Hiding Cancer Cure For Decades!", 
             "You won't BELIEVE what we just uncovered! A group of independent researchers has exposed the shocking truth that Big Pharma and the government have been suppressing a simple cancer cure that's been available for over 50 years! They don't want you to know about this because they make BILLIONS from cancer treatments! This ancient remedy can cure cancer in just 30 days, but doctors HATE when patients find out about it! The FDA is trying to ban this information! Share this before it gets deleted! Click here now to learn the truth they're hiding from you! Wake up America! This could save your life!")
        ]
        
        cols = st.columns(2)
        for idx, (label, ex_title, ex_text) in enumerate(examples):
            with cols[idx % 2]:
                if st.button(label, use_container_width=True, key=f"ex_{idx}"):
                    st.session_state.ex_title = ex_title
                    st.session_state.ex_text = ex_text
                    st.rerun()

        with st.expander("Show example article texts"):
            tabs = st.tabs([label for label, _, _ in examples])
            for tab, (label, ex_title, ex_text) in zip(tabs, examples):
                with tab:
                    st.markdown(f"**{ex_title}**")
                    st.caption(label)
                    st.text_area(
                        "Example content",
                        value=ex_text,
                        height=220,
                        key=f"example_view_{label}",
                        label_visibility="collapsed",
                    )
    
    with col2:
        st.markdown("### Results")
        
        run_analysis = analyze_btn
        if hasattr(st.session_state, 'ex_title'):
            title = st.session_state.ex_title
            text = st.session_state.ex_text
            del st.session_state.ex_title
            del st.session_state.ex_text
            run_analysis = True
        
        if run_analysis:
            if not title and not text:
                st.warning("Please enter a headline or article content.")
            else:
                with st.spinner("Analyzing..."):
                    progress_bar = st.progress(0)
                    for i in range(100):
                        time.sleep(0.008)
                        progress_bar.progress(i + 1)
                    result = predict_news(title, text)
                    progress_bar.empty()
                
                st.session_state.total_analyzed += 1
                if result["is_real"]:
                    st.session_state.total_real += 1
                else:
                    st.session_state.total_fake += 1
                
                st.session_state.history.insert(0, result)
                st.session_state.history = st.session_state.history[:50]
                
                # Calculate ensemble result (average of both models)
                bert_conf = result['confidence']
                tfidf_conf = result.get('tfidf_prob_real' if result['prediction'] == 'Real' else 'tfidf_prob_fake', 50)
                
                # Determine final prediction: if both agree, use that; otherwise use BERT
                bert_pred = result["prediction"]
                tfidf_pred = result.get("tfidf_prediction", bert_pred)
                
                if bert_pred == tfidf_pred:
                    final_pred = bert_pred
                    ensemble_conf = (bert_conf + tfidf_conf) / 2
                else:
                    final_pred = bert_pred  # Default to BERT if they disagree
                    ensemble_conf = (bert_conf + tfidf_conf) / 2
                
                if final_pred == "Real":
                    st.markdown(f"""
                    <div class="result-real">
                        <p class="result-text">REAL NEWS</p>
                        <p class="confidence-text">{ensemble_conf:.1f}% Confidence (Ensemble)</p>
                    </div>
                    """, unsafe_allow_html=True)
                    st.balloons()
                elif final_pred == "Fake":
                    st.markdown(f"""
                    <div class="result-fake">
                        <p class="result-text">FAKE NEWS</p>
                        <p class="confidence-text">{ensemble_conf:.1f}% Confidence (Ensemble)</p>
                    </div>
                    """, unsafe_allow_html=True)
                    st.snow()
                else:
                    # Uncertain state styling using a neutral gradient
                    st.markdown(f"""
                    <div class="result-real" style="background: linear-gradient(135deg, #8892b0 0%, #a3b9d2 100%); box-shadow: 0 10px 30px rgba(136, 146, 176, 0.3);">
                        <p class="result-text">UNCERTAIN</p>
                        <p class="confidence-text">Top class confidence: {result['confidence']:.1f}%</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                # Model Comparison: BERT vs TF-IDF
                st.markdown("### Model Comparison")
                comp_col1, comp_col2 = st.columns(2)
                
                with comp_col1:
                    bert_label = result.get("prediction", "Unknown")
                    bert_conf = result.get("confidence", 0)
                    bert_color = "#38ef7d" if bert_label == "Real" else ("#eb3349" if bert_label == "Fake" else "#8892b0")
                    st.markdown(f"""
                    <div class="metric-card" style="border: 2px solid {bert_color};">
                        <div style="font-size: 0.85rem; color: #a0a0a0;">BERT Transformer</div>
                        <div style="font-size: 2rem; font-weight: 700; color: {bert_color}; margin: 8px 0;">{bert_label}</div>
                        <div style="font-size: 0.9rem; color: #a0a0a0;">{bert_conf:.1f}% confidence</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with comp_col2:
                    if "tfidf_prediction" in result:
                        tfidf_label = result.get("tfidf_prediction", "Unknown")
                        tfidf_conf = result.get("tfidf_prob_real" if tfidf_label == "Real" else "tfidf_prob_fake", 0)
                        tfidf_color = "#38ef7d" if tfidf_label == "Real" else "#eb3349"
                        st.markdown(f"""
                        <div class="metric-card" style="border: 2px solid {tfidf_color};">
                            <div style="font-size: 0.85rem; color: #a0a0a0;">TF-IDF Baseline</div>
                            <div style="font-size: 2rem; font-weight: 700; color: {tfidf_color}; margin: 8px 0;">{tfidf_label}</div>
                            <div style="font-size: 0.9rem; color: #a0a0a0;">{tfidf_conf:.1f}% confidence</div>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="metric-card" style="border: 2px solid #666;">
                            <div style="font-size: 0.85rem; color: #a0a0a0;">TF-IDF Baseline</div>
                            <div style="font-size: 1rem; color: #a0a0a0; margin: 8px 0;">Not available</div>
                        </div>
                        """, unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                st.markdown("### Detailed Probabilities")
                col_g1, col_g2 = st.columns(2)
                with col_g1:
                    st.markdown("**BERT Model**")
                    st.plotly_chart(
                        create_gauge_chart(result['prob_real'], "Real (BERT)", "#38ef7d"),
                        use_container_width=True
                    )
                with col_g2:
                    st.markdown("**TF-IDF Model**")
                    if "tfidf_prediction" in result:
                        st.plotly_chart(
                            create_gauge_chart(result.get('tfidf_prob_real', 0), "Real (TF-IDF)", "#38ef7d"),
                            use_container_width=True
                        )
                    else:
                        st.info("TF-IDF model not available")
                
                col_g3, col_g4 = st.columns(2)
                with col_g3:
                    st.plotly_chart(
                        create_gauge_chart(result['prob_fake'], "Fake (BERT)", "#eb3349"),
                        use_container_width=True
                    )
                with col_g4:
                    if "tfidf_prediction" in result:
                        st.plotly_chart(
                            create_gauge_chart(result.get('tfidf_prob_fake', 0), "Fake (TF-IDF)", "#eb3349"),
                            use_container_width=True
                        )
        else:
            st.info("Enter an article and click **Analyze** to get started!")
            st.markdown("""
            **Tips for best results:**
            - Include both headline AND content
            - Longer articles = more accurate results
            """)

with tab2:
    st.markdown("### Prediction History")
    
    if st.session_state.history:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            df = pd.DataFrame(st.session_state.history)
            display_df = df[["timestamp", "title", "prediction", "confidence"]].copy()
            display_df.columns = ["Time", "Title", "Result", "Confidence"]
            display_df["Confidence"] = display_df["Confidence"].apply(lambda x: f"{x:.1f}%")
            st.dataframe(display_df, use_container_width=True, hide_index=True)
        
        with col2:
            # Donut chart
            fig = go.Figure(data=[go.Pie(
                labels=['Fake', 'Real'],
                values=[st.session_state.total_fake, st.session_state.total_real],
                hole=0.65,
                marker_colors=['#eb3349', '#38ef7d'],
                textinfo='label+percent',
                textfont=dict(color='white')
            )])
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white'),
                height=280,
                showlegend=False,
                margin=dict(t=20, b=20, l=20, r=20),
                annotations=[dict(
                    text=f"<b>{st.session_state.total_analyzed}</b><br>Total",
                    x=0.5, y=0.5,
                    font_size=18,
                    font_color='white',
                    showarrow=False
                )]
            )
            st.plotly_chart(fig, use_container_width=True)
        
        if len(st.session_state.history) > 2:
            st.markdown("### 📈 Confidence Timeline")
            conf_data = [(h['timestamp'], h['confidence'], h['prediction']) for h in reversed(st.session_state.history)]
            df_conf = pd.DataFrame(conf_data, columns=['Time', 'Confidence', 'Type'])
            
            fig = px.line(df_conf, x='Time', y='Confidence', color='Type',
                         color_discrete_map={'Real': '#38ef7d', 'Fake': '#eb3349'},
                         markers=True)
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white'),
                height=250,
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.1)')
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No history yet. Analyze some articles to see stats!")
