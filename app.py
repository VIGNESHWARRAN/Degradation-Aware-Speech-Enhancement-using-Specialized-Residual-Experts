"""
app.py
------
Streamlit interface for Degradation-Aware Speech Enhancement.

Run from project root:
    streamlit run app.py

Uses experiment_04/checkpoints/best_stage2.pt by default.
Falls back to best_stage1.pt if stage2 is not found.
"""

import sys
import os
import io
import time
import tempfile

import numpy as np
import torch
import torchaudio
import streamlit as st

# ── Page config must be first ─────────────────────────────────────
st.set_page_config(
    page_title="HAMNet · Speech Enhancement",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Allow imports from project root ───────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Constants ─────────────────────────────────────────────────────
TARGET_SR     = 16_000
MAX_CLIP_SECS = 10           # cap inference length to 10s for speed
CHECKPOINT_PREFERENCE = [
    "outputs/experiment_04/checkpoints/best_stage2.pt",
    "outputs/experiment_04/checkpoints/latest_stage2.pt",
    "outputs/experiment_04/checkpoints/best_stage1.pt",
    "outputs/experiment_04/checkpoints/latest_stage1.pt",
]
DEGRADATION_TO_IDX = {"noise": 0, "reverb": 1, "device": 2}

# ── Custom CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

:root {
    --bg:        #0a0c12;
    --surface:   #111520;
    --border:    #1e2538;
    --accent:    #4f8ef7;
    --accent2:   #a259f7;
    --green:     #3ddc84;
    --red:       #ff5f5f;
    --text:      #e8eaf2;
    --muted:     #5a6080;
    --radius:    12px;
}

html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Syne', sans-serif;
}

[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}

h1, h2, h3 { font-family: 'Syne', sans-serif; font-weight: 800; }

.metric-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 18px 22px;
    text-align: center;
}
.metric-value {
    font-family: 'Space Mono', monospace;
    font-size: 1.6rem;
    font-weight: 700;
    color: var(--accent);
}
.metric-label {
    font-size: 0.78rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 4px;
}

.pill {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 999px;
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.5px;
}
.pill-noise  { background: #1a2a4a; color: #4f8ef7; border: 1px solid #2a4080; }
.pill-reverb { background: #2a1a4a; color: #a259f7; border: 1px solid #5a2a90; }
.pill-device { background: #1a3a2a; color: #3ddc84; border: 1px solid #2a6044; }

.status-bar {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px 20px;
    font-family: 'Space Mono', monospace;
    font-size: 0.82rem;
    color: var(--muted);
    margin-bottom: 16px;
}

.waveform-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: var(--muted);
    margin-bottom: 6px;
}

.stButton > button {
    background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
    color: #fff !important;
    border: none !important;
    border-radius: var(--radius) !important;
    font-family: 'Space Mono', monospace !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    letter-spacing: 0.5px !important;
    padding: 0.6rem 2rem !important;
    width: 100% !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.88 !important; }

[data-testid="stFileUploader"] {
    background: var(--surface) !important;
    border: 2px dashed var(--border) !important;
    border-radius: var(--radius) !important;
}

.stSelectbox > div > div {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: var(--radius) !important;
    font-family: 'Space Mono', monospace !important;
}

.stSlider > div { color: var(--text) !important; }
div[data-baseweb="slider"] > div { background: var(--border) !important; }

.stAudio { border-radius: var(--radius) !important; }

[data-testid="stMarkdownContainer"] p { color: var(--text) !important; }

.divider {
    border: none;
    border-top: 1px solid var(--border);
    margin: 24px 0;
}

.badge-ckpt {
    background: #0d1f0d;
    border: 1px solid #1a4a1a;
    color: var(--green);
    border-radius: 6px;
    padding: 6px 12px;
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    word-break: break-all;
}
</style>
""", unsafe_allow_html=True)


# ── Model loader (cached) ─────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model(checkpoint_path: str, device_str: str):
    from models.model import DegradationAwareSpeechEnhancer
    device = torch.device(device_str)

    model = DegradationAwareSpeechEnhancer(
        expert_dim=256, num_expert_blocks=3,
        decoder_dim=256, num_upsample=8, dropout=0.0,
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    return model, device


def find_checkpoint() -> str | None:
    for p in CHECKPOINT_PREFERENCE:
        if os.path.exists(p):
            return p
    return None


def load_audio(file_bytes: bytes, filename: str) -> tuple[torch.Tensor, int]:
    """Load uploaded audio bytes → mono 16kHz tensor."""
    with tempfile.NamedTemporaryFile(suffix=os.path.splitext(filename)[1],
                                     delete=False) as f:
        f.write(file_bytes)
        tmp_path = f.name
    wav, sr = torchaudio.load(tmp_path)
    os.unlink(tmp_path)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != TARGET_SR:
        wav = torchaudio.functional.resample(wav, sr, TARGET_SR)
    return wav.squeeze(0), TARGET_SR   # (T,)


def tensor_to_wav_bytes(wav: torch.Tensor, sr: int) -> bytes:
    """Convert 1-D tensor → WAV bytes for download / playback."""
    buf = io.BytesIO()
    torchaudio.save(buf, wav.unsqueeze(0).cpu(), sr, format="wav")
    buf.seek(0)
    return buf.read()


def compute_si_sdr(ref: np.ndarray, est: np.ndarray) -> float:
    ref = ref - ref.mean(); est = est - est.mean()
    dot = np.dot(ref, est)
    proj = dot / (np.dot(ref, ref) + 1e-8) * ref
    noise = est - proj
    return float(10 * np.log10((np.dot(proj, proj) + 1e-8) /
                                (np.dot(noise, noise) + 1e-8)))


def enhance(model, device, wav: torch.Tensor,
            deg_type: int, chunk_secs: int = 10) -> tuple[torch.Tensor, float]:
    """
    Run enhancement in chunks to handle long audio on 4GB VRAM.
    Returns enhanced tensor and RTF.
    """
    from models.decoder import WaveformDecoder

    chunk_len = chunk_secs * TARGET_SR
    wav       = wav.to(device)
    label     = torch.tensor([deg_type], device=device)
    chunks_out = []

    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, wav.shape[0], chunk_len):
            chunk = wav[start: start + chunk_len].unsqueeze(0)   # (1, T)
            enh   = model(chunk, label)                          # (1, T)
            enh   = WaveformDecoder.post_process(enh, chunk)
            chunks_out.append(enh.squeeze(0).cpu())

    elapsed       = time.perf_counter() - t0
    audio_dur     = wav.shape[0] / TARGET_SR
    rtf           = elapsed / (audio_dur + 1e-8)
    enhanced_full = torch.cat(chunks_out, dim=0)
    return enhanced_full, rtf


# ══════════════════════════════════════════════════════════════════
# UI Layout
# ══════════════════════════════════════════════════════════════════

# ── Header ────────────────────────────────────────────────────────
st.markdown("""
<div style="padding: 32px 0 8px 0;">
  <div style="font-family:'Space Mono',monospace; font-size:0.7rem;
              color:#5a6080; letter-spacing:3px; text-transform:uppercase;
              margin-bottom:8px;">
    Amrita School of Computing · Team 29
  </div>
  <h1 style="margin:0; font-size:2.4rem; background:linear-gradient(135deg,#4f8ef7,#a259f7);
             -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
    Degradation Aware Speech Enhancement
  </h1>
  <div style="font-family:'Syne',sans-serif; font-size:1.05rem; color:#8890aa;
              margin-top:4px; font-weight:400;">
     · Speech Enhancement
  </div>
</div>
<hr class="divider">
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.markdown("<hr class='divider'>", unsafe_allow_html=True)

    # Device
    device_options = ["cuda" if torch.cuda.is_available() else "cpu"]
    if torch.cuda.is_available():
        device_options.append("cpu")
    device_str = st.selectbox("Inference Device", device_options)

    # Degradation type
    st.markdown("**Degradation Type**")
    st.markdown("""
    <div style='font-size:0.75rem; color:#5a6080; margin-bottom:10px;'>
    Select the type of degradation present in your audio.
    The corresponding expert will be activated.
    </div>
    """, unsafe_allow_html=True)
    deg_display = {
        "🔊  Noise (Environmental)": "noise",
        "🏠  Reverb (Room Acoustics)": "reverb",
        "📱  Device (Channel/Codec)": "device",
    }
    deg_choice   = st.selectbox("", list(deg_display.keys()), label_visibility="collapsed")
    deg_type_str = deg_display[deg_choice]
    deg_type_idx = DEGRADATION_TO_IDX[deg_type_str]

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)

    # Checkpoint
    st.markdown("**Checkpoint**")
    ckpt_path = find_checkpoint()
    if ckpt_path:
        ckpt_name = os.path.basename(ckpt_path)
        st.markdown(f"<div class='badge-ckpt'>✓ {ckpt_name}</div>",
                    unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:0.7rem;color:#5a6080;margin-top:6px;'>"
                    f"{os.path.dirname(ckpt_path)}</div>", unsafe_allow_html=True)
    else:
        st.error("No checkpoint found in outputs/experiment_04/")

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)

    # Expert pill
    pill_class = {"noise": "pill-noise", "reverb": "pill-reverb", "device": "pill-device"}
    st.markdown("**Active Expert**")
    st.markdown(f"<span class='pill {pill_class[deg_type_str]}'>"
                f"Expert {deg_type_idx} · {deg_type_str.upper()}</span>",
                unsafe_allow_html=True)

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:0.72rem; color:#5a6080; line-height:1.6;'>
    <b style='color:#8890aa;'>Architecture</b><br>
    wav2vec2-base backbone<br>
    3 Residual Experts (hard routing)<br>
    U-Net decoder (8× upsample)<br>
    CNN skip connections<br><br>
    <b style='color:#8890aa;'>Input</b><br>
    WAV / MP3 / FLAC · 16 kHz mono<br>
    Max 10s per chunk
    </div>
    """, unsafe_allow_html=True)


# ── Main content ──────────────────────────────────────────────────
col_upload, col_output = st.columns([1, 1], gap="large")

with col_upload:
    st.markdown("#### 📂 Upload Degraded Audio")
    uploaded = st.file_uploader(
        "Drop your audio file here",
        type=["wav", "mp3", "flac", "ogg", "m4a"],
        label_visibility="collapsed",
    )

    if uploaded:
        st.markdown("<div class='waveform-label'>Degraded Input</div>",
                    unsafe_allow_html=True)
        st.audio(uploaded.read(), format=uploaded.type)
        uploaded.seek(0)

        # Audio info
        raw_bytes = uploaded.read()
        uploaded.seek(0)
        wav_in, sr_in = load_audio(raw_bytes, uploaded.name)
        dur = wav_in.shape[0] / TARGET_SR

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.markdown(f"""<div class='metric-card'>
                <div class='metric-value'>{dur:.1f}s</div>
                <div class='metric-label'>Duration</div></div>""",
                unsafe_allow_html=True)
        with col_b:
            st.markdown(f"""<div class='metric-card'>
                <div class='metric-value'>{TARGET_SR//1000}kHz</div>
                <div class='metric-label'>Sample Rate</div></div>""",
                unsafe_allow_html=True)
        with col_c:
            rms_db = 20 * np.log10(wav_in.numpy().std() + 1e-8)
            st.markdown(f"""<div class='metric-card'>
                <div class='metric-value'>{rms_db:.0f}</div>
                <div class='metric-label'>RMS dBFS</div></div>""",
                unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        if not ckpt_path:
            st.error("Cannot enhance — checkpoint not found.")
        else:
            run_btn = st.button("✨  Enhance Audio", use_container_width=True)

            if run_btn:
                with st.spinner("Loading model…"):
                    model, device = load_model(ckpt_path, device_str)

                progress = st.progress(0, text="Enhancing…")
                with st.spinner("Running enhancement…"):
                    enhanced_wav, rtf = enhance(
                        model, device, wav_in, deg_type_idx
                    )
                progress.progress(100, text="Done!")

                # Store in session state
                st.session_state["enhanced_wav"] = enhanced_wav
                st.session_state["wav_in"]        = wav_in
                st.session_state["rtf"]           = rtf
                st.session_state["deg_type_str"]  = deg_type_str


with col_output:
    st.markdown("#### 🎧 Enhanced Output")

    if "enhanced_wav" in st.session_state:
        enhanced_wav = st.session_state["enhanced_wav"]
        wav_in       = st.session_state["wav_in"]
        rtf          = st.session_state["rtf"]
        deg_str      = st.session_state["deg_type_str"]

        # Playback
        wav_bytes = tensor_to_wav_bytes(enhanced_wav, TARGET_SR)
        st.markdown("<div class='waveform-label'>Enhanced Output</div>",
                    unsafe_allow_html=True)
        st.audio(wav_bytes, format="audio/wav")

        # Metrics row
        ref_np = wav_in.numpy()
        est_np = enhanced_wav.numpy()

        # Trim to same length
        min_len = min(len(ref_np), len(est_np))
        si_sdr_val = compute_si_sdr(ref_np[:min_len], est_np[:min_len])

        # RMS improvement
        rms_in  = 20 * np.log10(ref_np.std()  + 1e-8)
        rms_out = 20 * np.log10(est_np.std() + 1e-8)
        rms_delta = rms_out - rms_in

        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        accent = "#4f8ef7" if si_sdr_val > 0 else "#ff5f5f"
        with col_m1:
            st.markdown(f"""<div class='metric-card'>
                <div class='metric-value' style='color:{accent};'>{si_sdr_val:.1f}</div>
                <div class='metric-label'>SI-SDR dB</div></div>""",
                unsafe_allow_html=True)
        with col_m2:
            st.markdown(f"""<div class='metric-card'>
                <div class='metric-value'>{rtf:.4f}</div>
                <div class='metric-label'>RTF</div></div>""",
                unsafe_allow_html=True)
        with col_m3:
            delta_color = "#3ddc84" if rms_delta > 0 else "#ff5f5f"
            st.markdown(f"""<div class='metric-card'>
                <div class='metric-value' style='color:{delta_color};'>{rms_delta:+.1f}</div>
                <div class='metric-label'>RMS Δ dB</div></div>""",
                unsafe_allow_html=True)
        with col_m4:
            spd = 1 / rtf if rtf > 0 else 0
            st.markdown(f"""<div class='metric-card'>
                <div class='metric-value'>{spd:.0f}×</div>
                <div class='metric-label'>Speed</div></div>""",
                unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Expert info
        pill_class = {"noise": "pill-noise", "reverb": "pill-reverb",
                      "device": "pill-device"}
        st.markdown(
            f"<div style='margin-bottom:12px;'>Expert used: "
            f"<span class='pill {pill_class[deg_str]}'>{deg_str.upper()}</span></div>",
            unsafe_allow_html=True)

        # Download
        st.download_button(
            label="⬇️  Download Enhanced WAV",
            data=wav_bytes,
            file_name=f"enhanced_{deg_str}.wav",
            mime="audio/wav",
            use_container_width=True,
        )

    else:
        st.markdown("""
        <div style='
            border: 2px dashed #1e2538;
            border-radius: 12px;
            padding: 60px 40px;
            text-align: center;
            color: #5a6080;
        '>
            <div style='font-size: 2.5rem; margin-bottom: 12px;'>🎙️</div>
            <div style='font-family: Space Mono, monospace; font-size: 0.8rem;
                        letter-spacing: 1px; text-transform: uppercase;'>
                Upload audio and click Enhance
            </div>
        </div>
        """, unsafe_allow_html=True)
