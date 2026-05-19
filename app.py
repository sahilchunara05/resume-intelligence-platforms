import streamlit as st
import os
import sys
import json
import shutil
from pathlib import Path
import pandas as pd

# Define paths
ROOT_DIR = Path(__file__).resolve().parent
ML_ENGINE_DIR = ROOT_DIR / "ml-service" / "ml-engine"
UPLOADS_DIR = ROOT_DIR / "data" / "uploads"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "data" / "results"

# Ensure dirs exist
for d in [UPLOADS_DIR, PROCESSED_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Add ML engine to path to import batch_processor
if str(ML_ENGINE_DIR) not in sys.path:
    sys.path.append(str(ML_ENGINE_DIR))

try:
    from ml_engine.ml.inference.batch_processor import process_batch
except ImportError as e:
    st.error(f"Failed to import ML engine: {e}")
    process_batch = None

st.set_page_config(page_title="Resume Intelligence", page_icon="📄", layout="wide")

# Styling
st.markdown("""
<style>
    .main {
        background-color: #FAFAFB;
    }
    .metric-card {
        background-color: #ffffff;
        border-radius: 12px;
        padding: 24px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.05);
        text-align: center;
        margin-bottom: 24px;
        border: 1px solid #ebecf0;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(0,0,0,0.1);
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: 800;
        color: #6750A4;
        font-family: 'Inter', sans-serif;
    }
    .metric-label {
        font-size: 1rem;
        color: #6c757d;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-top: 8px;
    }
    .stButton>button {
        background: linear-gradient(135deg, #6750A4, #8b6dcc);
        color: white;
        border-radius: 8px;
        padding: 12px 24px;
        font-weight: 600;
        border: none;
        width: 100%;
        transition: all 0.3s ease;
        box-shadow: 0 4px 6px rgba(103, 80, 164, 0.2);
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, #564287, #775eb0);
        color: white;
        box-shadow: 0 6px 12px rgba(103, 80, 164, 0.3);
        transform: translateY(-1px);
    }
    .stDataFrame {
        border-radius: 8px;
        overflow: hidden;
        border: 1px solid #ebecf0;
    }
</style>
""", unsafe_allow_html=True)

def load_results(blind_mode=False):
    results = []
    if not RESULTS_DIR.exists():
        return results
    
    for f in RESULTS_DIR.glob("*-result.json"):
        try:
            with open(f, 'r', encoding='utf-8') as file:
                data = json.load(file)
                
                candidate = data.get("candidate", {})
                ml_pred = data.get("ml_prediction", {})
                jd_match = data.get("jd_match", {})
                
                name = "[REDACTED]" if blind_mode else candidate.get("name", "Unknown")
                email = "[REDACTED]" if blind_mode else candidate.get("email", "Unknown")
                decision = ml_pred.get("decision", "Unknown")
                score = ml_pred.get("score", 0)
                jd_score = jd_match.get("score") if jd_match else None
                
                results.append({
                    "Name": name,
                    "Email": email,
                    "ML Score": score,
                    "JD Match": jd_score,
                    "Decision": decision,
                    "File Base": f.stem.replace("-result", "")
                })
        except Exception:
            pass
    return sorted(results, key=lambda x: x['ML Score'], reverse=True)

def load_features(file_base):
    feature_file = PROCESSED_DIR / f"{file_base}-features.json"
    if feature_file.exists():
        try:
            with open(feature_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    return None

st.title("🌟 Resume Intelligence Platform")
st.markdown("**Automated Resume Information Extraction and Intelligent Applicant Ranking**")
st.markdown("---")

# --- Sidebar ---
with st.sidebar:
    st.image("https://img.shields.io/badge/Resume%20Intelligence-Platform-6750A4?style=for-the-badge", use_container_width=True)
    st.markdown("<br>", unsafe_allow_html=True)
    
    blind_mode = st.toggle("🔒 Enable Blind Screening", value=False, help="Hide Candidate PII for unbiased evaluation.")
    
    st.header("🚀 Pipeline Operations")
    
    with st.expander("1. Upload Documents", expanded=True):
        uploaded_files = st.file_uploader("Drop PDF/DOCX Resumes", type=['pdf', 'docx'], accept_multiple_files=True)
        if st.button("Upload Files", key="btn_upload"):
            if uploaded_files:
                for uf in uploaded_files:
                    with open(UPLOADS_DIR / uf.name, "wb") as f:
                        f.write(uf.getbuffer())
                st.success(f"Successfully saved {len(uploaded_files)} files!")
            else:
                st.warning("Please drop files above first.")
                
    with st.expander("2. Job Description (Optional)", expanded=True):
        jd_text = st.text_area("Paste JD to generate Match Scores:", height=150)

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("▶ Run Intelligence Engine", key="btn_run", help="Process all uploaded resumes through the ML Engine"):
        jd_file = ROOT_DIR / "data" / "current_jd.txt"
        if jd_text and jd_text.strip():
            with open(jd_file, "w", encoding="utf-8") as f:
                f.write(jd_text.strip())
        elif jd_file.exists():
            jd_file.unlink()

        with st.spinner("Executing 18-signal Extreme Depth Feature Pipeline..."):
            if process_batch:
                try:
                    process_batch(None)
                    st.success("Batch Prediction Complete!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Execution Error: {e}")
            else:
                st.error("ML Engine not properly connected.")
                
    st.markdown("---")
    if st.button("🗑️ Clear Workspace Data"):
        for d in [RESULTS_DIR, PROCESSED_DIR, UPLOADS_DIR]:
            for f in d.glob("*"):
                if f.is_file() and f.name != ".gitkeep":
                    f.unlink()
        st.success("Workspace wiped clean.")
        st.rerun()

# --- Main Dashboard ---
results_data = load_results(blind_mode)

col1, col2, col3, col4 = st.columns(4)
total = len(results_data)
shortlisted = sum(1 for r in results_data if r["Decision"] == "Shortlisted")
review = sum(1 for r in results_data if r["Decision"] == "Manual Review")
rejected = sum(1 for r in results_data if r["Decision"] == "Rejected")

with col1:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{total}</div><div class="metric-label">Evaluated</div></div>', unsafe_allow_html=True)
with col2:
    st.markdown(f'<div class="metric-card"><div class="metric-value" style="color: #10B981;">{shortlisted}</div><div class="metric-label">Shortlisted</div></div>', unsafe_allow_html=True)
with col3:
    st.markdown(f'<div class="metric-card"><div class="metric-value" style="color: #F59E0B;">{review}</div><div class="metric-label">Flag for Review</div></div>', unsafe_allow_html=True)
with col4:
    st.markdown(f'<div class="metric-card"><div class="metric-value" style="color: #EF4444;">{rejected}</div><div class="metric-label">Rejected</div></div>', unsafe_allow_html=True)

st.markdown("### 🏆 Applicant Rankings")

if results_data:
    df = pd.DataFrame(results_data)
    
    # Color mapping for dataframe
    def color_decision(val):
        color = 'black'
        if val == 'Shortlisted': color = '#10B981'
        elif val == 'Rejected': color = '#EF4444'
        elif val == 'Manual Review': color = '#F59E0B'
        return f'color: {color}; font-weight: bold;'
        
    def highlight_score(val):
        # Assuming score is 0-100
        if pd.isna(val): return ''
        val_int = int(val)
        if val_int > 85: bg = '#d1fae5'
        elif val_int < 70: bg = '#fee2e2'
        else: bg = '#fef3c7'
        return f'background-color: {bg}'

    styled_df = df.drop(columns=['File Base']).style\
        .map(color_decision, subset=['Decision'])\
        .map(highlight_score, subset=['ML Score'])
        
    st.dataframe(styled_df, use_container_width=True, height=300)
    
    st.markdown("---")
    st.markdown("### 🔍 Candidate X-Ray")
    
    selected_candidate = st.selectbox("Select a candidate to view parsing breakdown:", options=df['Name'].tolist())
    
    if selected_candidate:
        cand_data = df[df['Name'] == selected_candidate].iloc[0]
        file_base = cand_data['File Base']
        features_json = load_features(file_base)
        
        if features_json:
            st.markdown(f"##### Engine Analysis for **{selected_candidate}** (ML Score: {cand_data['ML Score']})")
            if cand_data.get('JD Match'):
                st.info(f"**JD Match Score:** {cand_data['JD Match']}/100")
            
            tab1, tab2, tab3, tab4 = st.tabs(["Candidate Identity", "Extracted Features (166-Vector)", "Detailed Resume Info", "Automated Outreach"])
            
            with tab1:
                identity = features_json.get("identity", {})
                if blind_mode:
                    identity["name"] = "[REDACTED]"
                    identity["email"] = "[REDACTED]"
                    identity["phone"] = "[REDACTED]"
                    identity["location"] = "[REDACTED]"
                st.json(identity)
                
            with tab2:
                st.json(features_json.get("features", {}))
                
            with tab3:
                norm_resume = features_json.get("normalized_resume", {})
                st.markdown("### 🛠️ Skills")
                st.write(", ".join(norm_resume.get("skills", [])))
                
                st.markdown("### 💼 Experience")
                exp = norm_resume.get("experience", [])
                if exp:
                    for e in exp:
                        st.info(e)
                else:
                    st.write("No experience found.")
                    
                st.markdown("### 🚀 Projects")
                projs = norm_resume.get("projects", [])
                if projs:
                    for p in projs:
                        with st.expander(f"Project: {p.get('name', 'Unknown')}"):
                            st.write(f"**Duration:** {p.get('duration', 'N/A')}")
                            st.write(p.get("description", ""))
                else:
                    st.write("No projects found.")
                    
                st.markdown("### 🎓 Education")
                st.json(norm_resume.get("education", []))
                
            with tab4:
                st.markdown("### ✉️ AI Automated Recruiter")
                st.write("Generate a highly personalized outreach or rejection email based on this candidate's parsed profile.")
                
                if st.button("Generate Personalized Email"):
                    with st.spinner("Drafting email..."):
                        try:
                            from google import genai
                            api_key = os.getenv("GEMINI_API_KEY")
                            if not api_key:
                                st.error("GEMINI_API_KEY is not set.")
                            else:
                                client = genai.Client(api_key=api_key)
                                
                                jd_file = ROOT_DIR / "data" / "current_jd.txt"
                                current_jd = jd_file.read_text(encoding='utf-8') if jd_file.exists() else "No specific Job Description."
                                
                                decision = cand_data["Decision"]
                                prompt = f'''
                                Act as an expert Recruiter. Write an email to the candidate.
                                Candidate Name: {candidate.get("name", selected_candidate)}
                                Decision: {decision}
                                JD: {current_jd}
                                Candidate Profile: {json.dumps(features_json.get("normalized_resume", {}))}
                                
                                If Shortlisted/Manual Review: Be welcoming, highlight a specific skill from their profile that matches our needs, and ask for availability for a 30-minute intro call.
                                If Rejected: Write a polite, standard rejection email acknowledging their specific skills but saying we are moving forward with other candidates.
                                Keep it professional and concise.
                                '''
                                
                                response = client.models.generate_content(
                                    model='gemini-2.5-flash',
                                    contents=prompt
                                )
                                
                                st.text_area("Drafted Email", value=response.text, height=300)
                        except Exception as e:
                            st.error(f"Failed to generate email: {e}")
        else:
            st.info("No detailed JSON data found for this candidate.")
else:
    st.info("Workspace is currently empty. Please drop resumes in the sidebar and run the engine.")
