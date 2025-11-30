
# vegascope_app_fixed.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import io, os
from datetime import datetime
from reportlab.lib.pagesizes import landscape, A4
from reportlab.platypus import SimpleDocTemplate, Image as RLImage, Spacer, Table, TableStyle, Paragraph, PageBreak
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

st.set_page_config(layout="wide", page_title="VegaScope — Fixed Dashboard")
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------- Helpers ----------
def safe_norm(s: pd.Series) -> pd.Series:
    mn, mx = s.min(), s.max()
    if pd.isna(mn) or pd.isna(mx) or mx == mn:
        return pd.Series(0.5, index=s.index)
    return (s - mn) / (mx - mn)

def infer_and_rename(df: pd.DataFrame):
    colmap = {c.lower(): c for c in df.columns}
    mapping = {}
    candidates = {
        'consumption_kg_month': ['monthly consumption volume (kg/ltr)','monthly consumption','consumption_kg_month'],
        'production_tons': ['local production capacity (tons)','local production capacity','production_tons'],
        'price_inr': ['retail price (inr)','retail price','price_inr'],
        'growth_pct': ['demand growth rate %','demand growth rate','growth_pct'],
        'health_score': ['health conscious consumer score','health score','health_score'],
        'dist_eff': ['distribution efficiency index','distribution efficiency','dist_eff'],
        'product': ['vegan product type','product','vegan product'],
        'region': ['region name','region','region_name']
    }
    def find_any(keys):
        for k in keys:
            if k.lower() in colmap:
                return colmap[k.lower()]
        return None
    for std, keys in candidates.items():
        f = find_any(keys)
        if f:
            mapping[f] = std
    return df.rename(columns=mapping)

def process_df(raw: pd.DataFrame, weights: dict):
    df = infer_and_rename(raw.copy())

    required = ['consumption_kg_month','production_tons','price_inr','growth_pct','health_score','dist_eff','product','region']
    missing = [r for r in required if r not in df.columns]
    if missing:
        raise ValueError(f"Missing required input columns (couldn't infer): {missing}")

    # types & derived columns
    df['consumption_kg_month'] = df['consumption_kg_month'].astype(float)
    df['consumption_tons_month'] = df['consumption_kg_month'] / 1000.0
    df['production_tons'] = df['production_tons'].astype(float)
    df['price_inr'] = df['price_inr'].astype(float)
    df['growth_pct'] = df['growth_pct'].astype(float)
    df['health_score'] = df['health_score'].astype(float)
    df['dist_eff'] = df['dist_eff'].astype(float)

    # 1 Predicted demand
    df['predicted_next_month_demand_kg'] = (df['consumption_kg_month'] * (1 + df['growth_pct']/100)).round(3)

    # 4 Gap
    df['gap_tons'] = (df['consumption_tons_month'] - df['production_tons']).round(3)
    df['gap_direction'] = np.where(df['gap_tons']>0,'Shortage', np.where(df['gap_tons']<0,'Surplus/Excess','Balanced'))
    df['gap_pct_of_capacity'] = np.where(df['production_tons']!=0, (df['gap_tons']/df['production_tons']*100).round(2), np.nan)

    # normalized components
    cons_norm = safe_norm(df['consumption_kg_month'])
    growth_norm = safe_norm(df['growth_pct'])
    health_norm = safe_norm(df['health_score'])
    price_norm_inv = 1.0 - safe_norm(df['price_inr'])
    gap_norm = safe_norm(df['gap_tons'])
    dist_norm = safe_norm(df['dist_eff'])

    # 2 Demand potential score (weights passed in)
    w_cons = weights.get('consumption', 0.40)
    w_health = weights.get('health', 0.20)
    w_growth = weights.get('growth', 0.30)
    w_price = weights.get('price', 0.10)
    dp_norm = w_cons*cons_norm + w_health*health_norm + w_growth*growth_norm + w_price*price_norm_inv
    df['demand_potential_score'] = (dp_norm * 100).round(2)

    # 3 Product-region ranking
    df['product_region_demand_rank'] = df.groupby('product')['consumption_kg_month'].rank(ascending=False, method='dense').astype(int)

    # 5 Cultivation opportunity (weights passed in)
    w_dp = weights.get('dp', 0.35)
    w_gap = weights.get('gap', 0.25)
    w_gr = weights.get('gr', 0.20)
    w_dist = weights.get('dist', 0.20)
    opp_norm = w_dp*dp_norm + w_gap*gap_norm + w_gr*growth_norm + w_dist*dist_norm
    df['cultivation_opportunity_score'] = opp_norm.round(4)

    # 6 Region opportunity rank
    df['region_opportunity_rank'] = df['cultivation_opportunity_score'].rank(ascending=False, method='dense').astype(int)

    # 7 Price sensitivity
    df['price_sensitivity_kg_per_INR'] = np.where(df['price_inr']!=0, (df['consumption_kg_month']/df['price_inr']).round(4), np.nan)

    # 8 Health influence
    df['health_influence_factor'] = ((df['consumption_kg_month']*df['health_score'])/100.0).round(3)

    # 9 Distribution bottleneck
    ineff = 1.0 - dist_norm
    rel_gap = np.where(df['consumption_tons_month']!=0, np.abs(df['gap_tons'])/df['consumption_tons_month'], 0.0)
    raw_bottleneck = ineff * rel_gap
    df['distribution_bottleneck_score'] = safe_norm(pd.Series(raw_bottleneck)).round(4)

    return df

# ---------- plotting helpers ----------
def bar_top_by_region(df, value_col, title, top_n=10, horizontal=False, color_pos_neg=False):
    tmp = df.groupby('region', as_index=False)[value_col].sum().sort_values(value_col, ascending=False).head(top_n)
    if horizontal:
        tmp = tmp.sort_values(value_col)
        fig = px.bar(tmp, x=value_col, y='region', orientation='h', title=title, labels={value_col:title})
    else:
        fig = px.bar(tmp, x='region', y=value_col, title=title, labels={value_col:title})
        fig.update_layout(xaxis_tickangle=-45)
    if color_pos_neg:
        colors = ['crimson' if v>0 else 'seagreen' for v in tmp[value_col]]
        fig.update_traces(marker_color=colors)
    fig.update_layout(template="plotly_white")
    return fig

def product_grouped_bar(df):
    top_regions = df.groupby('region')['consumption_kg_month'].sum().nlargest(6).index.tolist()
    prod = df[df['region'].isin(top_regions)]
    fig = px.bar(prod, x='region', y='consumption_kg_month', color='product', barmode='group',
                 title='Product-wise Consumption (top regions)')
    fig.update_layout(template="plotly_white")
    return fig

def generate_insights(df):
    insights = []
    shortage = df[df['gap_tons'] > 0].sort_values('gap_tons', ascending=False)
    if not shortage.empty:
        top = shortage.iloc[0]
        insights.append(f"Top shortage: {top['region']} ({top['gap_tons']} tons). Consider boosting local production or re-routing supply.")
    else:
        insights.append("No significant shortages detected currently.")
    top_ops = df.sort_values('cultivation_opportunity_score', ascending=False).head(3)
    insights.append("Top cultivation opportunities: " + ", ".join([f"{r['region']} (score {r['cultivation_opportunity_score']})" for _, r in top_ops.iterrows()]))
    prod_top = df.groupby('product')['consumption_kg_month'].sum().sort_values(ascending=False).index[0]
    insights.append(f"Most consumed product overall: {prod_top}.")
    insights.append(f"Avg demand potential score: {df['demand_potential_score'].mean():.1f}/100")
    top_b = df.sort_values('distribution_bottleneck_score', ascending=False).iloc[0]
    insights.append(f"Highest bottleneck region: {top_b['region']} (score {top_b['distribution_bottleneck_score']}).")
    return insights

# ---------- App UI ----------
st.title("🌱 VegaScope — Fixed Interactive Dashboard")
st.markdown("Upload raw dataset (.xlsx) or use demo. Weights can be tuned; processing stops with clear errors if inputs are missing.")

# File upload / demo
uploaded = st.file_uploader("Upload Excel (.xlsx) file", type=['xlsx'])
use_demo = st.checkbox("Use demo synthetic data", value=False)

# Sidebar: scoring controls (define weights first so process_df can use them)
st.sidebar.header("Demand score weights (will auto-normalize)")
w_cons = st.sidebar.slider("Consumption weight", 0.0, 1.0, 0.40, 0.05)
w_health = st.sidebar.slider("Health weight", 0.0, 1.0, 0.20, 0.05)
w_growth = st.sidebar.slider("Growth weight", 0.0, 1.0, 0.30, 0.05)
w_price = st.sidebar.slider("Price weight", 0.0, 1.0, 0.10, 0.05)
total_dp = w_cons + w_health + w_growth + w_price
if total_dp == 0:
    st.sidebar.error("Demand weights sum to 0 — adjust sliders.")
# normalize
weights = {}
weights['consumption'] = w_cons / total_dp if total_dp>0 else 0.4
weights['health'] = w_health / total_dp if total_dp>0 else 0.2
weights['growth'] = w_growth / total_dp if total_dp>0 else 0.3
weights['price'] = w_price / total_dp if total_dp>0 else 0.1

st.sidebar.markdown("### Cultivation score weights")
w_dp = st.sidebar.slider("Demand component (cultivation)", 0.0, 1.0, 0.35, 0.05)
w_gap = st.sidebar.slider("Gap component (cultivation)", 0.0, 1.0, 0.25, 0.05)
w_gr = st.sidebar.slider("Growth component (cultivation)", 0.0, 1.0, 0.20, 0.05)
w_dist = st.sidebar.slider("Distribution component (cultivation)", 0.0, 1.0, 0.20, 0.05)
totc = w_dp + w_gap + w_gr + w_dist
if totc == 0:
    st.sidebar.error("Cultivation weights sum to 0 — adjust sliders.")
weights['dp'] = w_dp / totc if totc>0 else 0.35
weights['gap'] = w_gap / totc if totc>0 else 0.25
weights['gr'] = w_gr / totc if totc>0 else 0.20
weights['dist'] = w_dist / totc if totc>0 else 0.20

# Visual options
logo = st.sidebar.file_uploader("Upload logo (png/jpg)", type=['png','jpg','jpeg'])
top_n = st.sidebar.slider("Top N regions in charts", 5, 15, 8)
show_table = st.sidebar.checkbox("Show final data table", True)
export_pdf = st.sidebar.checkbox("Enable PDF export", False)

# Prepare raw_df (either demo or uploaded)
if use_demo:
    rng = np.random.RandomState(42)
    regions = [f"Region_{i}" for i in range(1,9)]
    products = ['Milk','Paneer','PlantMeat']
    rows = []
    for r in regions:
        for p in products:
            rows.append({
                'Region Name': r,
                'Vegan Product Type': p,
                'Monthly Consumption Volume (kg/ltr)': rng.uniform(300,2200),
                'Local Production Capacity (tons)': rng.uniform(0.5,12),
                'Retail Price (INR)': rng.choice([150,200,250,300]),
                'Demand Growth Rate %': rng.uniform(1,20),
                'Health Conscious Consumer Score': rng.uniform(40,98),
                'Distribution Efficiency Index': rng.uniform(50,98)
            })
    raw_df = pd.DataFrame(rows)
elif uploaded is not None:
    try:
        raw_df = pd.read_excel(uploaded)
    except Exception as e:
        st.error(f"Failed to read uploaded file: {e}")
        st.stop()
else:
    st.info("Upload a dataset or select 'Use demo synthetic data' to continue.")
    st.stop()

# Process dataset (guaranteed to produce df or stop)
try:
    df = process_df(raw_df, weights)
except Exception as e:
    st.error(f"Processing failed: {e}")
    st.stop()

# Header row
c1, c2, c3 = st.columns([0.8, 3, 1])
with c1:
    if logo:
        st.image(logo, width=110)
with c2:
    st.markdown("### VegaScope — AI-driven Vegan Market Insights")
    st.markdown("Upload → Analyze → Visualize. Adjust weights live to explore scenarios.")
with c3:
    st.markdown("*Run:* " + datetime.now().strftime("%Y-%m-%d %H:%M"))

# KPI cards (df guaranteed)
k1, k2, k3, k4 = st.columns(4)
top_short = df[df['gap_tons']>0].sort_values('gap_tons', ascending=False)
if not top_short.empty:
    ts = top_short.iloc[0]
    k1.metric("Top Shortage Region", ts['region'], f"{ts['gap_tons']} t")
else:
    k1.metric("Top Shortage Region", "None", "")
top_op = df.sort_values('cultivation_opportunity_score', ascending=False).iloc[0]
k2.metric("Top Cultivation Opportunity", top_op['region'], f"Score {top_op['cultivation_opportunity_score']}")
k3.metric("Avg Demand Potential", f"{df['demand_potential_score'].mean():.1f}/100")
k4.metric("Avg Bottleneck", f"{df['distribution_bottleneck_score'].mean():.3f}")

# Charts area
st.markdown("### Visual Dashboard")
left, right = st.columns([2,2])
with left:
    fig_pred = bar_top_by_region(df, 'predicted_next_month_demand_kg', 'Predicted Next-Month Demand by Region', top_n)
    st.plotly_chart(fig_pred, use_container_width=True)
    fig_gap = bar_top_by_region(df, 'gap_tons', 'Supply–Demand Gap by Region', top_n, horizontal=True, color_pos_neg=True)
    st.plotly_chart(fig_gap, use_container_width=True)
with right:
    fig_cult = bar_top_by_region(df, 'cultivation_opportunity_score', 'Cultivation Opportunity Score (avg) by Region', top_n)
    st.plotly_chart(fig_cult, use_container_width=True)
    fig_dp = bar_top_by_region(df, 'demand_potential_score', 'Demand Potential Score by Region (avg)', top_n)
    st.plotly_chart(fig_dp, use_container_width=True)

st.markdown("### Product & Behavior")
p1, p2 = st.columns(2)
with p1:
    st.plotly_chart(product_grouped_bar(df), use_container_width=True)
with p2:
    fig_price = px.scatter(df, x='price_inr', y='consumption_kg_month', color='region', size='consumption_kg_month', hover_data=['product'])
    fig_price.update_layout(title='Price vs Consumption', template='plotly_white')
    st.plotly_chart(fig_price, use_container_width=True)

p3, p4 = st.columns(2)
with p3:
    fig_health = px.scatter(df, x='health_score', y='consumption_kg_month', color='product', size='consumption_kg_month', hover_data=['region'])
    fig_health.update_layout(title='Health Score vs Consumption', template='plotly_white')
    st.plotly_chart(fig_health, use_container_width=True)
with p4:
    fig_bottle = bar_top_by_region(df, 'distribution_bottleneck_score', 'Distribution Bottleneck Score by Region', top_n)
    st.plotly_chart(fig_bottle, use_container_width=True)

# Insights
st.markdown("### AI-style Insights")
for i, s in enumerate(generate_insights(df), 1):
    st.write(f"{i}.** {s}")

# Final table & download
final_cols = [
    'region','product','predicted_next_month_demand_kg','demand_potential_score',
    'product_region_demand_rank','gap_tons','gap_direction','gap_pct_of_capacity',
    'cultivation_opportunity_score','region_opportunity_rank','price_sensitivity_kg_per_INR',
    'health_influence_factor','distribution_bottleneck_score'
]
final_df = df[final_cols].copy()

if show_table:
    st.markdown("### Final Output Table")
    st.dataframe(final_df)

def to_excel_bytes(df):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='VegaScope_Outputs', index=False)
    buf.seek(0)
    return buf

st.download_button("Download Processed Excel", data=to_excel_bytes(final_df), file_name=f"VegaScope_Outputs_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx")

# Optional PDF export (charts + table)
if export_pdf:
    st.info("Generating PDF (charts + table)...")
    fig_list = [fig_pred, fig_gap, fig_cult, fig_dp, product_grouped_bar(df), fig_price, fig_health, fig_bottle, fig_dp]
    chart_paths = []
    for idx, fig in enumerate(fig_list, 1):
        if fig is None: continue
        p = os.path.join(OUTPUT_DIR, f"chart_{idx}.png")
        fig.write_image(p, scale=2)
        chart_paths.append(p)

    pdf_buf = io.BytesIO()
    doc = SimpleDocTemplate(pdf_buf, pagesize=landscape(A4), leftMargin=18, rightMargin=18, topMargin=18, bottomMargin=18)
    story = []
    styles = getSampleStyleSheet()
    story.append(Paragraph("<b>VegaScope — Final Report</b>", styles['Title']))
    story.append(Spacer(1,8))
    story.append(Paragraph("Charts and final output table", styles['Normal']))
    story.append(Spacer(1,12))

    # add charts
    page_w, page_h = landscape(A4)
    max_w = page_w - 36; max_h = page_h - 100
    for p in chart_paths:
        img = RLImage(p)
        iw, ih = img.imageWidth, img.imageHeight
        ratio = min(max_w/iw, max_h/ih)
        img.drawWidth = iw*ratio
        img.drawHeight = ih*ratio
        story.append(img)
        story.append(PageBreak())

    # add table pages
    rows_per_page = 18
    data = [final_df.columns.tolist()] + final_df.astype(str).values.tolist()
    idx = 1
    while idx < len(data):
        chunk = [data[0]] + data[idx: idx + rows_per_page]
        table = Table(chunk, repeatRows=1, hAlign='CENTER')
        tblstyle = TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#2E7D32")),
            ('TEXTCOLOR', (0,0), (-1,0), colors.white),
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
            ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
            ('FONTSIZE', (0,0), (-1,0), 9),
            ('GRID', (0,0), (-1,-1), 0.25, colors.grey),
            ('BACKGROUND', (0,1), (-1,-1), colors.whitesmoke)
        ])
        table.setStyle(tblstyle)
        story.append(table)
        story.append(PageBreak())
        idx += rows_per_page

    doc.build(story)
    pdf_buf.seek(0)
    st.download_button("Download PDF report", data=pdf_buf, file_name=f"VegaScope_Report_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf", mime='application/pdf')
    st.success("PDF prepared.")

st.caption("Tip: run streamlit run vegascope_app_fixed.py and open http://localhost:8501")
