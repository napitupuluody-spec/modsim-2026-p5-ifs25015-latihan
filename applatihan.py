import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. KONFIGURASI APLIKASI STREAMLIT
# ============================================================================
st.set_page_config(
    page_title="Simulasi Monte Carlo - Pembangunan Gedung FITE",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem; color: #60a5fa; text-align: center;
        margin-bottom: 0.5rem; font-weight: 700;
    }
    .sub-title {
        font-size: 1.05rem; color: #94a3b8; text-align: center; margin-bottom: 1.5rem;
    }
    .sub-header {
        font-size: 1.35rem; color: #60a5fa; margin-top: 1.5rem; font-weight: 600;
        border-bottom: 2px solid #3b82f6; padding-bottom: 4px;
    }
    .info-box {
        background-color: #1e3a5f; color: #e2e8f0 !important;
        padding: 1rem 1.2rem; border-radius: 10px;
        border-left: 5px solid #3b82f6; margin-bottom: 1rem;
    }
    .info-box h4 { color: #93c5fd !important; margin-bottom: 0.5rem; }
    .info-box b  { color: #bfdbfe !important; }
    .warning-box {
        background-color: #451a03; color: #fef3c7 !important;
        padding: 1rem 1.2rem; border-radius: 10px;
        border-left: 5px solid #f59e0b; margin-bottom: 1rem;
    }
    .warning-box b { color: #fde68a !important; }
    .metric-card {
        background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 100%);
        color: #ffffff !important; padding: 1.1rem 0.8rem; border-radius: 12px;
        text-align: center; margin-bottom: 0.5rem; box-shadow: 0 4px 12px rgba(0,0,0,0.4);
    }
    .metric-card h3 { margin: 0 0 4px 0; font-size: 1.6rem; color: #ffffff !important; }
    .metric-card p  { margin: 0; font-size: 0.80rem; color: #bfdbfe !important; }
    .stage-card {
        background-color: #1e293b; color: #cbd5e1 !important;
        padding: 0.5rem 0.8rem; border-radius: 6px; margin: 0.3rem 0;
        border-left: 3px solid #10b981; font-size: 0.88rem;
    }
    .stage-card b { color: #6ee7b7 !important; }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# 2. KELAS PEMODELAN SISTEM
# ============================================================================
class TahapanProyek:
    def __init__(self, name, base_params, risk_factors=None, dependencies=None):
        self.name         = name
        self.optimistic   = base_params['optimistic']
        self.most_likely  = base_params['most_likely']
        self.pessimistic  = base_params['pessimistic']
        self.risk_factors = risk_factors or {}
        self.dependencies = dependencies or []

    def sample_duration(self, n):
        dur = np.random.triangular(self.optimistic, self.most_likely, self.pessimistic, n)
        for _, rp in self.risk_factors.items():
            if rp['type'] == 'discrete':
                occurs = np.random.random(n) < rp['probability']
                dur    = np.where(occurs, dur * (1 + rp['impact']), dur)
            elif rp['type'] == 'continuous':
                pf  = np.random.normal(rp['mean'], rp['std'], n)
                dur = dur / np.clip(pf, 0.5, 1.5)
        return dur


class SimulasiMonteCarloBangunan:
    def __init__(self, stages_config, num_simulations=10000):
        self.stages_config      = stages_config
        self.num_simulations    = num_simulations
        self.stages             = {}
        self.simulation_results = None
        self._init_stages()

    def _init_stages(self):
        for name, cfg in self.stages_config.items():
            self.stages[name] = TahapanProyek(
                name         = name,
                base_params  = cfg['base_params'],
                risk_factors = cfg.get('risk_factors', {}),
                dependencies = cfg.get('dependencies', [])
            )

    def run_simulation(self):
        N           = self.num_simulations
        results     = pd.DataFrame(index=range(N))
        start_times = pd.DataFrame(index=range(N))
        end_times   = pd.DataFrame(index=range(N))

        for name, stage in self.stages.items():
            results[name] = stage.sample_duration(N)

        for name in self.stages:
            deps = self.stages[name].dependencies
            start_times[name] = end_times[deps].max(axis=1) if deps else 0
            end_times[name]   = start_times[name] + results[name]

        results['Total_Duration'] = end_times.max(axis=1)
        for name in self.stages:
            results[f'{name}_Finish'] = end_times[name]
            results[f'{name}_Start']  = start_times[name]

        self.simulation_results = results
        return results

    def critical_path_probability(self):
        total = self.simulation_results['Total_Duration']
        out   = {}
        for name in self.stages:
            finish  = self.simulation_results[f'{name}_Finish']
            out[name] = {
                'probability':  float(np.mean((finish + 0.05) >= total)),
                'correlation':  float(self.simulation_results[name].corr(total)),
                'avg_duration': float(self.simulation_results[name].mean())
            }
        return pd.DataFrame(out).T

    def risk_contribution(self):
        total_var = self.simulation_results['Total_Duration'].var()
        out = {}
        for name in self.stages:
            covar   = self.simulation_results[name].cov(self.simulation_results['Total_Duration'])
            out[name] = {
                'variance':             float(self.simulation_results[name].var()),
                'contribution_percent': float((covar / total_var) * 100),
                'std_dev':              float(np.sqrt(self.simulation_results[name].var()))
            }
        return pd.DataFrame(out).T


# ============================================================================
# 3. KONFIGURASI TAHAPAN — TARGET TOTAL = 20 BULAN
# ============================================================================
# Most-likely sequential path:
#   Persiapan_Lahan          1.0
#   Pondasi_Struktur         2.0
#   Struktur_Beton_Lt_1_2    3.0
#   Struktur_Beton_Lt_3_5    4.5
#   MEP                      4.0
#   Finishing_Interior       3.0
#   Instalasi_Peralatan_Lab  2.0
#   Uji_Coba_Serah_Terima    0.5
#   TOTAL                   20.0  bulan ✓

DEFAULT_CONFIG = {
    "Persiapan_Lahan": {
        "base_params": {"optimistic": 0.5, "most_likely": 1.0, "pessimistic": 1.5},
        "risk_factors": {
            "cuaca_buruk": {"type": "discrete",   "probability": 0.20, "impact": 0.20},
            "perizinan":   {"type": "discrete",   "probability": 0.15, "impact": 0.25}
        }
    },
    "Pondasi_Struktur": {
        "base_params": {"optimistic": 1.5, "most_likely": 2.0, "pessimistic": 3.0},
        "risk_factors": {
            "kondisi_tanah":          {"type": "continuous", "mean": 1.0, "std": 0.10},
            "keterlambatan_material": {"type": "discrete",   "probability": 0.20, "impact": 0.15}
        },
        "dependencies": ["Persiapan_Lahan"]
    },
    "Struktur_Beton_Lantai_1_2": {
        "base_params": {"optimistic": 2.5, "most_likely": 3.0, "pessimistic": 4.0},
        "risk_factors": {
            "cuaca_buruk":           {"type": "discrete",   "probability": 0.25, "impact": 0.15},
            "produktivitas_pekerja": {"type": "continuous", "mean": 1.0, "std": 0.12}
        },
        "dependencies": ["Pondasi_Struktur"]
    },
    "Struktur_Beton_Lantai_3_5": {
        "base_params": {"optimistic": 3.5, "most_likely": 4.5, "pessimistic": 6.0},
        "risk_factors": {
            "cuaca_buruk":           {"type": "discrete",   "probability": 0.25, "impact": 0.15},
            "perubahan_desain_lab":  {"type": "discrete",   "probability": 0.15, "impact": 0.20},
            "produktivitas_pekerja": {"type": "continuous", "mean": 1.0, "std": 0.12}
        },
        "dependencies": ["Struktur_Beton_Lantai_1_2"]
    },
    "MEP_Mekanikal_Elektrikal_Plumbing": {
        "base_params": {"optimistic": 3.0, "most_likely": 4.0, "pessimistic": 5.5},
        "risk_factors": {
            "keterlambatan_material_teknis": {"type": "discrete",   "probability": 0.25, "impact": 0.20},
            "kompleksitas_lab":              {"type": "continuous", "mean": 1.0, "std": 0.12}
        },
        "dependencies": ["Struktur_Beton_Lantai_3_5"]
    },
    "Finishing_Interior": {
        "base_params": {"optimistic": 2.0, "most_likely": 3.0, "pessimistic": 4.0},
        "risk_factors": {
            "perubahan_desain_lab":  {"type": "discrete", "probability": 0.20, "impact": 0.15},
            "ketersediaan_material": {"type": "discrete", "probability": 0.15, "impact": 0.15}
        },
        "dependencies": ["MEP_Mekanikal_Elektrikal_Plumbing"]
    },
    "Instalasi_Peralatan_Lab": {
        "base_params": {"optimistic": 1.5, "most_likely": 2.0, "pessimistic": 3.0},
        "risk_factors": {
            "keterlambatan_peralatan_khusus": {"type": "discrete", "probability": 0.30, "impact": 0.30}
        },
        "dependencies": ["Finishing_Interior"]
    },
    "Uji_Coba_Serah_Terima": {
        "base_params": {"optimistic": 0.5, "most_likely": 0.5, "pessimistic": 1.0},
        "risk_factors": {
            "revisi_teknis": {"type": "discrete", "probability": 0.15, "impact": 0.40}
        },
        "dependencies": ["Instalasi_Peralatan_Lab"]
    }
}

STAGE_LABELS = {k: k.replace('_', ' ') for k in DEFAULT_CONFIG}

# ============================================================================
# 4. FUNGSI VISUALISASI PLOTLY
# ============================================================================
def plot_distribusi(results):
    td              = results['Total_Duration']
    mean_d          = float(td.mean())
    median_d        = float(np.median(td))
    ci80            = np.percentile(td, [10, 90])
    ci95            = np.percentile(td, [2.5, 97.5])

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=td, nbinsx=60, histnorm='probability density',
        name='Distribusi Durasi', marker_color='#3b82f6', opacity=0.75
    ))
    fig.add_vline(x=mean_d,   line_dash="dash", line_color="red",
                  annotation_text=f"Mean: {mean_d:.1f} bln", annotation_font_size=12)
    fig.add_vline(x=median_d, line_dash="dash", line_color="#16a34a",
                  annotation_text=f"Median: {median_d:.1f} bln", annotation_font_size=12)
    fig.add_vline(x=20,       line_dash="dot",  line_color="#f59e0b", line_width=2,
                  annotation_text="Target 20 bln", annotation_font_size=12)
    fig.add_vrect(x0=ci80[0], x1=ci80[1], fillcolor="yellow", opacity=0.18,
                  annotation_text="80% CI", line_width=0)
    fig.add_vrect(x0=ci95[0], x1=ci95[1], fillcolor="orange", opacity=0.10,
                  annotation_text="95% CI", line_width=0)
    fig.update_layout(
        title='Distribusi Total Durasi Pembangunan Gedung FITE',
        xaxis_title='Durasi Total (Bulan)', yaxis_title='Densitas Probabilitas',
        height=460, template='plotly_white', showlegend=True
    )
    return fig, {
        'mean': mean_d, 'median': median_d, 'std': float(td.std()),
        'min': float(td.min()), 'max': float(td.max()), 'ci80': ci80, 'ci95': ci95
    }


def plot_probabilitas_selesai(results):
    deadlines = np.arange(14, 32, 0.5)
    probs     = [float(np.mean(results['Total_Duration'] <= d)) for d in deadlines]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=deadlines, y=probs, mode='lines', name='P(selesai ≤ deadline)',
        line=dict(color='#1e40af', width=3),
        fill='tozeroy', fillcolor='rgba(59,130,246,0.15)'
    ))
    for level, color, label in [
        (0.5, 'red', '50%'), (0.8, '#16a34a', '80%'), (0.95, '#7c3aed', '95%')
    ]:
        fig.add_hline(y=level, line_dash="dash", line_color=color,
                      annotation_text=label, annotation_position="right")

    for dl, col in [(16, '#ef4444'), (20, '#f97316'), (24, '#8b5cf6')]:
        idx = int(np.argmin(np.abs(deadlines - dl)))
        p   = probs[idx]
        fig.add_trace(go.Scatter(
            x=[dl], y=[p], mode='markers+text',
            marker=dict(size=13, color=col, line=dict(color='white', width=2)),
            text=[f"{dl} bln\n{p:.1%}"], textposition="top center",
            showlegend=True, name=f"Deadline {dl} bln ({p:.1%})"
        ))

    fig.update_layout(
        title='Kurva Probabilitas Penyelesaian Proyek',
        xaxis_title='Deadline (Bulan)', yaxis_title='Probabilitas Selesai Tepat Waktu',
        yaxis_range=[-0.03, 1.05], xaxis_range=[14, 31],
        height=460, template='plotly_white'
    )
    return fig


def plot_critical_path(critical_df):
    df     = critical_df.sort_values('probability', ascending=True)
    labels = [STAGE_LABELS.get(s, s) for s in df.index]
    colors = ['#dc2626' if p > 0.7 else '#f87171' if p > 0.4 else '#fca5a5'
              for p in df['probability']]
    fig = go.Figure(go.Bar(
        y=labels, x=df['probability'], orientation='h',
        marker_color=colors, opacity=0.85,
        text=[f"{p:.1%}" for p in df['probability']], textposition='auto'
    ))
    fig.add_vline(x=0.5, line_dash="dot", line_color="gray",   annotation_text="50%")
    fig.add_vline(x=0.7, line_dash="dot", line_color="orange", annotation_text="70%")
    fig.update_layout(
        title='Probabilitas Tahapan Menjadi Critical Path',
        xaxis_title='Probabilitas Critical', xaxis_range=[0, 1.05],
        height=420, template='plotly_white'
    )
    return fig


def plot_boxplot(results, stages):
    fig    = go.Figure()
    colors = px.colors.qualitative.Bold
    for i, name in enumerate(stages):
        fig.add_trace(go.Box(
            y=results[name], name=STAGE_LABELS.get(name, name),
            boxmean='sd', marker_color=colors[i % len(colors)],
            boxpoints='outliers', jitter=0.3, pointpos=-1.8, opacity=0.85
        ))
    fig.update_layout(
        title='Distribusi Durasi per Tahapan Konstruksi',
        yaxis_title='Durasi (Bulan)', height=440,
        template='plotly_white', showlegend=False
    )
    return fig


def plot_risk_contribution(risk_df):
    df     = risk_df.sort_values('contribution_percent', ascending=False)
    labels = [STAGE_LABELS.get(s, s) for s in df.index]
    fig    = go.Figure(go.Bar(
        x=labels, y=df['contribution_percent'],
        marker_color=px.colors.qualitative.Pastel,
        text=[f"{v:.1f}%" for v in df['contribution_percent']],
        textposition='auto', opacity=0.9
    ))
    fig.update_layout(
        title='Kontribusi Risiko per Tahapan terhadap Variabilitas Total',
        yaxis_title='Kontribusi (%)', height=400,
        template='plotly_white', xaxis_tickangle=-30
    )
    return fig


def plot_heatmap(results, stages):
    corr   = results[list(stages)].corr()
    labels = [STAGE_LABELS.get(s, s) for s in corr.columns]
    fig    = go.Figure(go.Heatmap(
        z=corr.values, x=labels, y=labels,
        colorscale='RdBu', zmid=0,
        text=np.round(corr.values, 2),
        texttemplate='%{text}', textfont={"size": 10}, hoverongaps=False
    ))
    fig.update_layout(
        title='Matriks Korelasi Antar Tahapan',
        height=460, template='plotly_white'
    )
    return fig


def plot_resource_impact(scenario_results):
    labels     = [f"S{i+1}" for i in range(len(scenario_results))]
    reductions = [r['duration_reduction'] for r in scenario_results]
    rois       = [r['roi'] for r in scenario_results]

    fig = make_subplots(rows=1, cols=2,
        subplot_titles=["Pengurangan Durasi per Skenario (Bulan)",
                        "Return on Investment (ROI) per Skenario (%)"])
    fig.add_trace(go.Bar(
        x=labels, y=reductions, marker_color='#10b981',
        text=[f"{v:.2f} bln" for v in reductions], textposition='auto', name='Pengurangan'
    ), row=1, col=1)
    fig.add_trace(go.Bar(
        x=labels, y=rois,
        marker_color=['#16a34a' if r > 0 else '#dc2626' for r in rois],
        text=[f"{v:.0f}%" for v in rois], textposition='auto', name='ROI'
    ), row=1, col=2)
    fig.update_layout(height=420, template='plotly_white',
                      title_text='Dampak Penambahan Resource terhadap Proyek',
                      showlegend=False)
    return fig


# ============================================================================
# 5. ANALISIS RESOURCE OPTIMIZER
# ============================================================================
def hitung_resource_impact(results, stages, stage_name, resource_type, quantity, duration_months):
    RESOURCE_PARAMS = {
        'pekerja_khusus':   {'cost_per_month': 8_000_000,  'productivity_gain': 0.25},
        'alat_berat':       {'cost_per_month': 15_000_000, 'productivity_gain': 0.35},
        'insinyur':         {'cost_per_month': 12_000_000, 'productivity_gain': 0.20},
        'mandor_senior':    {'cost_per_month': 10_000_000, 'productivity_gain': 0.28},
        'tenaga_spesialis': {'cost_per_month': 18_000_000, 'productivity_gain': 0.40},
    }
    rp          = RESOURCE_PARAMS[resource_type]
    improvement = 1 - (rp['productivity_gain'] * min(quantity / 3, 1))

    temp = results.copy()
    temp[stage_name] = temp[stage_name] * improvement

    scenario_totals = []
    for idx in range(len(results)):
        st_times = {}
        for curr in stages:
            deps  = stages[curr].dependencies
            start = max((st_times[d] for d in deps), default=0)
            dur   = temp.loc[idx, curr] if curr == stage_name else results.loc[idx, curr]
            st_times[curr] = start + dur
        scenario_totals.append(max(st_times.values()))

    baseline_mean = float(results['Total_Duration'].mean())
    opt_mean      = float(np.mean(scenario_totals))
    reduction     = baseline_mean - opt_mean
    total_cost    = rp['cost_per_month'] * quantity * duration_months
    net_benefit   = reduction * 500_000_000 - total_cost
    roi           = (net_benefit / total_cost) * 100 if total_cost > 0 else 0

    return {
        'stage': stage_name, 'resource_type': resource_type,
        'quantity': quantity, 'duration_months': duration_months,
        'baseline_mean': baseline_mean, 'optimized_mean': opt_mean,
        'duration_reduction': reduction,
        'percent_improvement': (reduction / baseline_mean) * 100,
        'total_cost': total_cost, 'net_benefit': net_benefit, 'roi': roi,
        'scenario_totals': scenario_totals
    }


# ============================================================================
# 6. MAIN APP
# ============================================================================
def main():
    st.markdown(
        '<h1 class="main-header">🏗️ Simulasi Monte Carlo<br>Pembangunan Gedung FITE 5 Lantai</h1>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<p class="sub-title">Pemodelan & Simulasi Probabilistik Estimasi Waktu Konstruksi · Target 20 Bulan</p>',
        unsafe_allow_html=True
    )
    st.markdown("""
    <div class="info-box">
    Proyek pembangunan gedung FITE 5 lantai dengan fasilitas lengkap (ruang kelas, laboratorium komputer,
    laboratorium elektro, laboratorium mobile, laboratorium VR/AR, laboratorium game, ruang dosen, toilet,
    dan ruang serbaguna). <b>Target penyelesaian: 20 bulan.</b> Simulasi Monte Carlo memodelkan
    ketidakpastian durasi setiap tahapan dan menganalisis risiko keterlambatan.
    </div>
    """, unsafe_allow_html=True)

    # ---- SIDEBAR ----
    st.sidebar.markdown("## ⚙️ Konfigurasi Simulasi")
    num_simulations = st.sidebar.slider(
        'Jumlah Iterasi Simulasi:', 1000, 50000, 20000, 1000,
        help='Semakin banyak iterasi → hasil lebih akurat namun lebih lama.'
    )

    st.sidebar.markdown("""
    <div style="background:#1e3a5f;color:#bfdbfe;padding:0.6rem 0.8rem;border-radius:8px;
                border-left:3px solid #3b82f6;font-size:0.82rem;margin-bottom:0.5rem;">
    <b>🎯 Target Proyek: 20 Bulan</b><br>
    Most-likely path = 1+2+3+4.5+4+3+2+0.5 = 20.0 bln
    </div>""", unsafe_allow_html=True)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📋 Parameter Tahapan (Bulan)")

    user_config = {}
    for stage_name, cfg in DEFAULT_CONFIG.items():
        label = STAGE_LABELS[stage_name]
        with st.sidebar.expander(f"⚙️ {label}", expanded=False):
            opt = st.number_input("Optimistic",  min_value=0.5, max_value=24.0, step=0.5,
                                  value=float(cfg['base_params']['optimistic']),
                                  key=f"opt_{stage_name}")
            ml  = st.number_input("Most Likely", min_value=0.5, max_value=24.0, step=0.5,
                                  value=float(cfg['base_params']['most_likely']),
                                  key=f"ml_{stage_name}")
            pes = st.number_input("Pessimistic", min_value=0.5, max_value=36.0, step=0.5,
                                  value=float(cfg['base_params']['pessimistic']),
                                  key=f"pes_{stage_name}")
        user_config[stage_name] = {
            'base_params': {'optimistic': opt, 'most_likely': ml, 'pessimistic': pes},
            'risk_factors': cfg.get('risk_factors', {}),
            'dependencies': cfg.get('dependencies', [])
        }

    total_ml    = sum(user_config[s]['base_params']['most_likely'] for s in user_config)
    color_ml    = '#4ade80' if abs(total_ml - 20) <= 1 else '#fbbf24' if abs(total_ml - 20) <= 3 else '#f87171'
    label_ml    = "✅ Sesuai target" if abs(total_ml - 20) <= 1 else "⚠️ Di luar target 20 bln"
    st.sidebar.markdown(f"""
    <div style="background:#0f172a;color:{color_ml};padding:0.5rem 0.8rem;border-radius:8px;
                font-size:0.85rem;text-align:center;margin-top:0.5rem;">
    <b>Total Most-Likely: {total_ml:.1f} bulan</b><br>{label_ml}
    </div>""", unsafe_allow_html=True)

    run_btn = st.sidebar.button("🚀 Jalankan Simulasi", type="primary", use_container_width=True)
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    <div style="font-size:0.78rem;color:#94a3b8;">
    <b>Keterangan:</b><br>
    • <b>Optimistic</b> – estimasi terbaik<br>
    • <b>Most Likely</b> – estimasi realistis<br>
    • <b>Pessimistic</b> – estimasi terburuk<br>
    Durasi dalam <b>bulan</b>
    </div>""", unsafe_allow_html=True)

    # ---- SESSION STATE ----
    if 'results'   not in st.session_state: st.session_state.results   = None
    if 'simulator' not in st.session_state: st.session_state.simulator = None

    if run_btn:
        with st.spinner('⏳ Menjalankan simulasi Monte Carlo... harap tunggu...'):
            np.random.seed(42)
            sim = SimulasiMonteCarloBangunan(user_config, num_simulations)
            res = sim.run_simulation()
            st.session_state.results   = res
            st.session_state.simulator = sim
        st.success(f'✅ Simulasi selesai! {num_simulations:,} iterasi berhasil dijalankan.')

    # ---- HASIL ----
    if st.session_state.results is not None:
        results   = st.session_state.results
        simulator = st.session_state.simulator
        td        = results['Total_Duration']
        mean_d    = float(td.mean())
        median_d  = float(np.median(td))
        ci80      = np.percentile(td, [10, 90])
        ci95      = np.percentile(td, [2.5, 97.5])

        # --- KPI Cards ---
        st.markdown('<h2 class="sub-header">📈 Statistik Utama Proyek</h2>', unsafe_allow_html=True)
        c1, c2, c3, c4, c5 = st.columns(5)
        for col, val, label in [
            (c1, f"{mean_d:.1f} bln",               "Rata-rata Durasi"),
            (c2, f"{median_d:.1f} bln",              "Median Durasi"),
            (c3, f"{float(td.std()):.2f} bln",       "Standar Deviasi"),
            (c4, f"{ci80[0]:.1f}–{ci80[1]:.1f} bln","80% CI"),
            (c5, f"{ci95[0]:.1f}–{ci95[1]:.1f} bln","95% CI"),
        ]:
            col.markdown(f"""<div class="metric-card">
                <h3>{val}</h3><p>{label}</p></div>""", unsafe_allow_html=True)

        # Banner target
        prob_20      = float(np.mean(td <= 20))
        on_track     = mean_d <= 21
        bcolor       = '#14532d' if prob_20 >= 0.5 else '#451a03'
        btextcolor   = '#86efac' if prob_20 >= 0.5 else '#fde68a'
        st.markdown(f"""
        <div style="background:{bcolor};color:{btextcolor};padding:0.7rem 1.2rem;
                    border-radius:10px;margin:0.8rem 0;font-size:0.95rem;text-align:center;">
        🎯 <b>Probabilitas selesai tepat waktu (≤ 20 bulan): {prob_20:.1%}</b>
        &nbsp;|&nbsp; Rata-rata simulasi: <b>{mean_d:.1f} bulan</b>
        &nbsp;|&nbsp; {"✅ Proyek on-track" if on_track else "⚠️ Risiko melebihi target"}
        </div>""", unsafe_allow_html=True)

        st.markdown("")

        # --- TABS ---
        st.markdown('<h2 class="sub-header">📊 Visualisasi Hasil Simulasi</h2>', unsafe_allow_html=True)
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📈 Distribusi Durasi",
            "🎯 Prob. Penyelesaian",
            "🔍 Critical Path & Tahapan",
            "📊 Analisis Risiko",
            "💼 Analisis Resource"
        ])

        with tab1:
            fig_dist, stats = plot_distribusi(results)
            st.plotly_chart(fig_dist, use_container_width=True)
            with st.expander("📋 Detail Statistik"):
                ca, cb = st.columns(2)
                with ca:
                    st.write("**Statistik Deskriptif:**")
                    st.write(f"- Rata-rata : {stats['mean']:.2f} bulan")
                    st.write(f"- Median    : {stats['median']:.2f} bulan")
                    st.write(f"- Std Dev   : {stats['std']:.2f} bulan")
                    st.write(f"- Minimum   : {stats['min']:.2f} bulan")
                    st.write(f"- Maksimum  : {stats['max']:.2f} bulan")
                with cb:
                    st.write("**Confidence Intervals:**")
                    st.write(f"- 80% CI : [{stats['ci80'][0]:.2f}, {stats['ci80'][1]:.2f}] bulan")
                    st.write(f"- 95% CI : [{stats['ci95'][0]:.2f}, {stats['ci95'][1]:.2f}] bulan")

        with tab2:
            st.plotly_chart(plot_probabilitas_selesai(results), use_container_width=True)
            st.markdown("**Analisis Probabilitas Skenario Deadline (sesuai soal):**")
            cols = st.columns(3)
            for col, dl in zip(cols, [16, 20, 24]):
                prob = float(np.mean(td <= dl))
                col.metric(
                    label=f"Deadline {dl} bulan",
                    value=f"{prob:.1%}",
                    delta=f"Risiko terlambat: {1-prob:.1%}",
                    delta_color="inverse"
                )

        with tab3:
            critical_df = simulator.critical_path_probability()
            ca, cb = st.columns(2)
            with ca:
                st.plotly_chart(plot_critical_path(critical_df), use_container_width=True)
            with cb:
                st.plotly_chart(plot_boxplot(results, simulator.stages), use_container_width=True)
            with st.expander("🔍 Detail Analisis Critical Path"):
                df_show       = critical_df.copy()
                df_show.index = [STAGE_LABELS.get(i, i) for i in df_show.index]
                st.dataframe(df_show.sort_values('probability', ascending=False).round(4),
                             use_container_width=True)

        with tab4:
            risk_df = simulator.risk_contribution()
            ca, cb  = st.columns(2)
            with ca:
                st.plotly_chart(plot_risk_contribution(risk_df), use_container_width=True)
            with cb:
                st.plotly_chart(plot_heatmap(results, simulator.stages), use_container_width=True)
            with st.expander("📋 Detail Kontribusi Risiko"):
                df_risk       = risk_df.copy()
                df_risk.index = [STAGE_LABELS.get(i, i) for i in df_risk.index]
                st.dataframe(df_risk.sort_values('contribution_percent', ascending=False).round(4),
                             use_container_width=True)

        with tab5:
            st.markdown("""<div class="info-box">
            Analisis pengaruh penambahan resource terhadap percepatan penyelesaian proyek
            menuju target <b>20 bulan</b>.
            </div>""", unsafe_allow_html=True)

            st.markdown("#### 🔧 Tambahkan Skenario Resource")
            ra, rb, rc, rd = st.columns(4)
            sel_stage    = ra.selectbox("Tahapan", list(simulator.stages.keys()),
                                        format_func=lambda x: STAGE_LABELS.get(x, x))
            sel_resource = rb.selectbox("Jenis Resource",
                                        ['pekerja_khusus','alat_berat','insinyur',
                                         'mandor_senior','tenaga_spesialis'])
            sel_qty  = rc.number_input("Jumlah",                    min_value=1, max_value=10, value=2, step=1)
            sel_dur  = rd.number_input("Durasi Penambahan (bulan)", min_value=1, max_value=12, value=3, step=1)

            SCENARIOS_DEFAULT = [
                ('Struktur_Beton_Lantai_3_5',         'alat_berat',       2, 4),
                ('MEP_Mekanikal_Elektrikal_Plumbing', 'tenaga_spesialis', 2, 4),
                ('Instalasi_Peralatan_Lab',            'pekerja_khusus',  2, 2),
                ('Pondasi_Struktur',                   'insinyur',         1, 2),
                ('Finishing_Interior',                 'mandor_senior',    1, 3),
            ]
            if 'resource_scenarios' not in st.session_state:
                st.session_state.resource_scenarios = list(SCENARIOS_DEFAULT)

            col_b1, col_b2 = st.columns(2)
            if col_b1.button("➕ Tambah Skenario ke Daftar"):
                st.session_state.resource_scenarios.append(
                    (sel_stage, sel_resource, int(sel_qty), int(sel_dur))
                )
                st.success("Skenario ditambahkan!")
            if col_b2.button("🔄 Reset ke Skenario Default"):
                st.session_state.resource_scenarios = list(SCENARIOS_DEFAULT)

            st.markdown("---")
            st.markdown(f"**Daftar Skenario ({len(st.session_state.resource_scenarios)} skenario):**")

            with st.spinner("Menghitung dampak resource..."):
                scenario_results = []
                for s_stage, s_res, s_qty, s_dur in st.session_state.resource_scenarios:
                    r = hitung_resource_impact(
                        results, simulator.stages, s_stage, s_res, int(s_qty), int(s_dur)
                    )
                    scenario_results.append(r)

            df_scen = pd.DataFrame([{
                'No': i+1,
                'Tahapan': STAGE_LABELS.get(r['stage'], r['stage']),
                'Resource': r['resource_type'],
                'Qty': r['quantity'],
                'Durasi (bln)': r['duration_months'],
                'Pengurangan (bln)': round(r['duration_reduction'], 3),
                'Improvement (%)': round(r['percent_improvement'], 2),
                'Biaya (Rp)': f"Rp {r['total_cost']:,.0f}",
                'Net Benefit (Rp)': f"Rp {r['net_benefit']:,.0f}",
                'ROI (%)': round(r['roi'], 1)
            } for i, r in enumerate(scenario_results)])
            st.dataframe(df_scen, use_container_width=True)
            st.plotly_chart(plot_resource_impact(scenario_results), use_container_width=True)

            best_roi = max(scenario_results, key=lambda x: x['roi'])
            best_red = max(scenario_results, key=lambda x: x['duration_reduction'])
            st.markdown(f"""<div class="warning-box">
            <b>🏆 Rekomendasi Optimal:</b><br>
            • <b>ROI tertinggi:</b> {STAGE_LABELS.get(best_roi['stage'], best_roi['stage'])} —
              tambah {best_roi['quantity']} {best_roi['resource_type']} (ROI: {best_roi['roi']:.1f}%)<br>
            • <b>Pengurangan durasi terbesar:</b> {STAGE_LABELS.get(best_red['stage'], best_red['stage'])} —
              hemat {best_red['duration_reduction']:.2f} bulan
            </div>""", unsafe_allow_html=True)

        # --- Analisis Deadline ---
        st.markdown(
            '<h2 class="sub-header">🎯 Analisis Deadline & Rekomendasi Manajemen Risiko</h2>',
            unsafe_allow_html=True
        )
        ca, cb = st.columns(2)
        with ca:
            target = st.number_input(
                "Masukkan deadline target (bulan):",
                min_value=10, max_value=36, value=20, step=1
            )
            prob_t = float(np.mean(td <= target))
            risk_t = max(0.0, float(np.percentile(td, 95)) - target)
            st.metric(
                label=f"Probabilitas selesai dalam {target} bulan",
                value=f"{prob_t:.1%}",
                delta=f"Potensi keterlambatan 95th pct: {risk_t:.1f} bln" if risk_t > 0 else "✅ Aman",
                delta_color="inverse"
            )
        with cb:
            sbuf = float(np.percentile(td, 80)) - mean_d
            cres = float(np.percentile(td, 95)) - mean_d
            st.markdown(f"""<div class="info-box">
            <h4>🏗️ Rekomendasi Manajemen Risiko:</h4>
            • <b>Safety Buffer (80% confidence):</b> <b>{sbuf:.2f} bulan</b><br>
            • <b>Contingency Reserve (95% conf.):</b> <b>{cres:.2f} bulan</b><br><br>
            • <b>Estimasi jadwal yang direkomendasikan:</b><br>
              {mean_d:.1f} + {sbuf:.2f} = <b>{mean_d + sbuf:.1f} bulan</b>
            </div>""", unsafe_allow_html=True)

        # --- Statistik per Tahapan ---
        st.markdown('<h2 class="sub-header">📋 Statistik Durasi per Tahapan</h2>', unsafe_allow_html=True)
        stage_stats = pd.DataFrame()
        for sn in simulator.stages:
            sd = results[sn]
            stage_stats[STAGE_LABELS[sn]] = [
                round(float(sd.mean()), 2), round(float(sd.std()), 2),
                round(float(np.percentile(sd, 25)), 2),
                round(float(np.percentile(sd, 50)), 2),
                round(float(np.percentile(sd, 75)), 2)
            ]
        stage_stats.index = ['Mean', 'Std Dev', 'Q1 (25%)', 'Median (50%)', 'Q3 (75%)']
        st.dataframe(stage_stats.T, use_container_width=True)

    else:
        st.markdown("""
        <div style="text-align:center;padding:3rem 2rem;background:#1e293b;border-radius:12px;
                    border:1px solid #334155;">
            <h3 style="color:#60a5fa;">🚀 Siap memulai simulasi?</h3>
            <p style="color:#cbd5e1;">Atur parameter di <b style="color:#93c5fd;">sidebar kiri</b>,
            lalu klik <b style="color:#93c5fd;">"Jalankan Simulasi"</b>.</p>
            <p style="color:#94a3b8;">📊 Hasil visualisasi akan muncul di sini setelah proses selesai.</p>
        </div>""", unsafe_allow_html=True)

        st.markdown('<h2 class="sub-header">📋 Preview Konfigurasi Tahapan</h2>', unsafe_allow_html=True)
        rows = []
        cum  = 0.0
        for sn, cfg in DEFAULT_CONFIG.items():
            ml  = cfg['base_params']['most_likely']
            cum += ml
            rows.append({
                'Tahapan': STAGE_LABELS[sn],
                'Optimistic (bln)': cfg['base_params']['optimistic'],
                'Most Likely (bln)': ml,
                'Pessimistic (bln)': cfg['base_params']['pessimistic'],
                'Kumulatif (bln)': round(cum, 1)
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        total_ml_def = sum(DEFAULT_CONFIG[s]['base_params']['most_likely'] for s in DEFAULT_CONFIG)
        st.markdown(f"""
        <div style="background:#14532d;color:#86efac;padding:0.6rem 1rem;border-radius:8px;
                    text-align:center;font-size:0.95rem;margin-top:0.5rem;">
        ✅ <b>Total most-likely path: {total_ml_def:.1f} bulan</b> — Sesuai target 20 bulan
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style="text-align:center;color:#94a3b8;font-size:0.82rem;">
    <p><b>Simulasi Monte Carlo – Estimasi Waktu Pembangunan Gedung FITE 5 Lantai</b></p>
    <p>⚠️ Hasil simulasi ini bersifat estimasi probabilistik, bukan prediksi deterministik.</p>
    <p>Modul Praktikum 5 – Pemodelan dan Simulasi (MODSIM) 2026</p>
    </div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()