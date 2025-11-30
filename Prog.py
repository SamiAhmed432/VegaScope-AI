import os
import pandas as pd
import numpy as np
import plotly.express as px
from reportlab.lib.pagesizes import A4, landscape
from reportlab.platypus import SimpleDocTemplate, Image, Spacer, Table, TableStyle, Paragraph, PageBreak
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

# ---------------- CONFIG ----------------
INPUT_FILE = r"C:\Users\Sami Ahmed\Downloads\PS4A.xlsx"  # <-- change to your dataset path
OUTPUT_DIR = "outputs"
PDF_FILE = os.path.join(OUTPUT_DIR, "VegaScope_Final_Report_With_Charts.pdf")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------- Helpers ----------------
def safe_norm(s: pd.Series) -> pd.Series:
    mn, mx = s.min(), s.max()
    if pd.isna(mn) or pd.isna(mx) or mx == mn:
        return pd.Series(0.5, index=s.index)
    return (s - mn) / (mx - mn)

def ensure_processed(df: pd.DataFrame) -> pd.DataFrame:
    colmap = {c.lower(): c for c in df.columns}
    def find_any(keys):
        for k in keys:
            if k.lower() in colmap:
                return colmap[k.lower()]
        return None

    rename_candidates = {
        'consumption_kg_month': ['Monthly Consumption Volume (kg/ltr)', 'Monthly Consumption', 'consumption_kg_month'],
        'production_tons': ['Local Production Capacity (tons)', 'Local Production Capacity', 'production_tons'],
        'price_inr': ['Retail Price (INR)', 'Retail Price', 'price_inr'],
        'growth_pct': ['Demand Growth Rate %', 'Demand Growth Rate', 'growth_pct'],
        'health_score': ['Health Conscious Consumer Score', 'Health Score', 'health_score'],
        'dist_eff': ['Distribution Efficiency Index', 'Distribution Efficiency', 'dist_eff'],
        'product': ['Vegan Product Type', 'Product', 'product'],
        'region': ['Region Name', 'Region', 'region']
    }

    rename_map = {}
    for std, candidates in rename_candidates.items():
        found = find_any(candidates)
        if found:
            rename_map[found] = std

    df = df.rename(columns=rename_map)

    required = ['consumption_kg_month', 'production_tons', 'price_inr', 'growth_pct', 'health_score', 'dist_eff', 'product', 'region']
    missing = [r for r in required if r not in df.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")

    df['consumption_kg_month'] = df['consumption_kg_month'].astype(float)
    df['consumption_tons_month'] = df['consumption_kg_month'] / 1000.0
    df['production_tons'] = df['production_tons'].astype(float)
    df['price_inr'] = df['price_inr'].astype(float)
    df['growth_pct'] = df['growth_pct'].astype(float)
    df['health_score'] = df['health_score'].astype(float)
    df['dist_eff'] = df['dist_eff'].astype(float)

    df['predicted_next_month_demand_kg'] = (df['consumption_kg_month'] * (1 + df['growth_pct']/100)).round(3)
    df['gap_tons'] = (df['consumption_tons_month'] - df['production_tons']).round(3)
    df['gap_direction'] = np.where(df['gap_tons'] > 0, 'Shortage',
                                   np.where(df['gap_tons'] < 0, 'Surplus/Excess', 'Balanced'))
    df['gap_pct_of_capacity'] = np.where(df['production_tons'] != 0,
                                         (df['gap_tons'] / df['production_tons'] * 100).round(2), np.nan)

    cons_norm = safe_norm(df['consumption_kg_month'])
    growth_norm = safe_norm(df['growth_pct'])
    health_norm = safe_norm(df['health_score'])
    price_norm_inv = 1.0 - safe_norm(df['price_inr'])
    gap_norm = safe_norm(df['gap_tons'])
    dist_norm = safe_norm(df['dist_eff'])

    w_cons, w_health, w_growth, w_price = 0.40, 0.20, 0.30, 0.10
    dp_norm = w_cons*cons_norm + w_health*health_norm + w_growth*growth_norm + w_price*price_norm_inv
    df['demand_potential_score'] = (dp_norm * 100).round(2)

    df['product_region_demand_rank'] = df.groupby('product')['consumption_kg_month'].rank(ascending=False, method='dense').astype(int)

    w_dp, w_gap, w_gr, w_dist = 0.35, 0.25, 0.20, 0.20
    opp_norm = w_dp*dp_norm + w_gap*gap_norm + w_gr*growth_norm + w_dist*dist_norm
    df['cultivation_opportunity_score'] = opp_norm.round(4)

    df['region_opportunity_rank'] = df['cultivation_opportunity_score'].rank(ascending=False, method='dense').astype(int)
    df['price_sensitivity_kg_per_INR'] = np.where(df['price_inr'] != 0,
                                                  (df['consumption_kg_month'] / df['price_inr']).round(4), np.nan)
    df['health_influence_factor'] = ((df['consumption_kg_month'] * df['health_score']) / 100.0).round(3)

    ineff = 1.0 - dist_norm
    rel_gap = np.where(df['consumption_tons_month'] != 0,
                       np.abs(df['gap_tons']) / df['consumption_tons_month'], 0.0)
    raw_bottleneck = ineff * rel_gap
    df['distribution_bottleneck_score'] = safe_norm(pd.Series(raw_bottleneck)).round(4)

    return df

def save_plot(fig, name, scale=2):
    out = os.path.join(OUTPUT_DIR, f"{name}.png")
    fig.write_image(out, scale=scale)
    return out

# ---------------- Chart Functions ----------------
def chart_predicted_demand(df):
    tmp = df.groupby('region', as_index=False)['predicted_next_month_demand_kg'].sum().sort_values(
        'predicted_next_month_demand_kg', ascending=False).head(12)
    fig = px.bar(tmp, x='region', y='predicted_next_month_demand_kg',
                 title='Predicted Next-Month Demand by Region',
                 labels={'predicted_next_month_demand_kg':'Predicted demand (kg)','region':'Region'})
    fig.update_layout(xaxis_tickangle=-45, template="simple_white")
    return save_plot(fig, "predicted_next_month_demand_by_region")

def chart_supply_demand_gap(df):
    tmp = df[['region','gap_tons']].copy()
    tmp['gap_abs'] = tmp['gap_tons'].abs()
    tmp = tmp.sort_values('gap_abs', ascending=False).head(12).sort_values('gap_tons')
    colors_list = ['crimson' if v>0 else 'seagreen' for v in tmp['gap_tons']]
    fig = px.bar(tmp, x='gap_tons', y='region', orientation='h',
                 title='Supply–Demand Gap by Region (tons)',
                 labels={'gap_tons':'Gap (tons)', 'region':'Region'})
    fig.update_traces(marker_color=colors_list)
    fig.update_layout(template="simple_white")
    return save_plot(fig, "supply_demand_gap_by_region")

def chart_cultivation_opportunity(df):
    tmp = df.groupby('region', as_index=False)['cultivation_opportunity_score'].mean().sort_values(
        'cultivation_opportunity_score', ascending=False).head(12)
    fig = px.bar(tmp, x='region', y='cultivation_opportunity_score',
                 title='Cultivation Opportunity Score (avg) by Region',
                 labels={'cultivation_opportunity_score':'Opportunity Score','region':'Region'})
    fig.update_layout(xaxis_tickangle=-45, template="simple_white")
    return save_plot(fig, "cultivation_opportunity_by_region")

def chart_region_opportunity_rank(df):
    tmp = df[['region','region_opportunity_rank']].drop_duplicates().sort_values('region_opportunity_rank').head(12)
    fig = px.bar(tmp, x='region', y='region_opportunity_rank',
                 title='Region Opportunity Rank (1 = best)',
                 labels={'region_opportunity_rank':'Opportunity Rank','region':'Region'})
    fig.update_layout(xaxis_tickangle=-45, template="simple_white")
    return save_plot(fig, "region_opportunity_rank")

def chart_product_demand_ranking(df):
    top_regions = df.groupby('region')['consumption_kg_month'].sum().nlargest(6).index.tolist()
    prod = df[df['region'].isin(top_regions)]
    fig = px.bar(prod, x='region', y='consumption_kg_month', color='product', barmode='group',
                 title='Product-wise Regional Consumption (top regions)',
                 labels={'consumption_kg_month':'Consumption (kg/month)','region':'Region','product':'Product'})
    fig.update_layout(template="simple_white")
    return save_plot(fig, "product_wise_regional_demand")

def chart_price_vs_consumption(df):
    fig = px.scatter(df, x='price_inr', y='consumption_kg_month', color='region',
                     size='consumption_kg_month', hover_data=['product'],
                     title='Price vs Consumption (kg/month)',
                     labels={'price_inr':'Retail Price (INR)','consumption_kg_month':'Consumption (kg/month)'})
    fig.update_layout(template="simple_white")
    return save_plot(fig, "price_vs_consumption_scatter")

def chart_health_vs_consumption(df):
    fig = px.scatter(df, x='health_score', y='consumption_kg_month', color='product',
                     size='consumption_kg_month', hover_data=['region'],
                     title='Health Score vs Consumption',
                     labels={'health_score':'Health Score','consumption_kg_month':'Consumption (kg/month)'})
    fig.update_layout(template="simple_white")
    return save_plot(fig, "health_vs_consumption_scatter")

def chart_distribution_bottleneck(df):
    tmp = df.groupby('region', as_index=False)['distribution_bottleneck_score'].mean().sort_values(
        'distribution_bottleneck_score', ascending=False).head(12)
    fig = px.bar(tmp, x='region', y='distribution_bottleneck_score',
                 title='Distribution Bottleneck Score by Region',
                 labels={'distribution_bottleneck_score':'Bottleneck Score (0-1)','region':'Region'})
    fig.update_layout(xaxis_tickangle=-45, template="simple_white")
    return save_plot(fig, "distribution_bottleneck_by_region")

def chart_demand_potential_score(df):
    tmp = df.groupby('region', as_index=False)['demand_potential_score'].mean().sort_values(
        'demand_potential_score', ascending=False).head(12)
    fig = px.bar(tmp, x='region', y='demand_potential_score',
                 title='Demand Potential Score by Region (avg)',
                 labels={'demand_potential_score':'Demand Potential (0-100)','region':'Region'})
    fig.update_layout(xaxis_tickangle=-45, template="simple_white")
    return save_plot(fig, "demand_potential_by_region")

# ---------------- Build PDF ----------------
def build_pdf(chart_paths, final_df, pdf_path):
    doc = SimpleDocTemplate(pdf_path, pagesize=landscape(A4), leftMargin=18, rightMargin=18, topMargin=18, bottomMargin=18)
    story = []
    styles = getSampleStyleSheet()

    title = Paragraph("<b>VegaScope — Final Report</b>", styles['Title'])
    story.append(title)
    story.append(Spacer(1, 8))

    subtitle = Paragraph("Automatically generated insights from raw vegan market dataset.", styles['Normal'])
    story.append(subtitle)
    story.append(Spacer(1, 12))

    page_width, page_height = landscape(A4)
    max_width = page_width - 40
    max_height = page_height - 120

    for p in chart_paths:
        img = Image(p)
        orig_w, orig_h = img.imageWidth, img.imageHeight
        ratio = min(max_width / orig_w, max_height / orig_h)
        img.drawWidth = orig_w * ratio
        img.drawHeight = orig_h * ratio
        img.hAlign = 'CENTER'
        story.append(img)
        story.append(PageBreak())

    df_table = final_df.copy().round(3)
    columns = list(df_table.columns)
    data = [columns] + df_table.astype(str).values.tolist()
    rows_per_page = 18
    index = 1

    while index < len(data):
        chunk = [columns] + data[index:index+rows_per_page]
        table = Table(chunk, repeatRows=1, hAlign='CENTER')
        table_style = TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#2E7D32")),
            ('TEXTCOLOR', (0,0), (-1,0), colors.white),
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
            ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
            ('FONTSIZE', (0,0), (-1,0), 9),
            ('GRID', (0,0), (-1,-1), 0.25, colors.grey),
            ('BACKGROUND', (0,1), (-1,-1), colors.whitesmoke)
        ])
        table.setStyle(table_style)
        story.append(table)
        story.append(PageBreak())
        index += rows_per_page

    doc.build(story)

# ---------------- MAIN ----------------
if __name__ == "__main__":
    raw = pd.read_excel(INPUT_FILE)
    df = ensure_processed(raw)

    charts = [
        chart_predicted_demand(df),
        chart_supply_demand_gap(df),
        chart_cultivation_opportunity(df),
        chart_region_opportunity_rank(df),
        chart_product_demand_ranking(df),
        chart_price_vs_consumption(df),
        chart_health_vs_consumption(df),
        chart_distribution_bottleneck(df),
        chart_demand_potential_score(df)
    ]

    final_df = df[[
        'region','product','predicted_next_month_demand_kg','demand_potential_score',
        'product_region_demand_rank','gap_tons','gap_direction','gap_pct_of_capacity',
        'cultivation_opportunity_score','region_opportunity_rank',
        'price_sensitivity_kg_per_INR','health_influence_factor','distribution_bottleneck_score'
    ]]

    build_pdf(charts, final_df, PDF_FILE)

    print("\n====================================================")
    print("📄 VegaScope AI Report Generated Successfully!")
    print("📍 Location:", PDF_FILE)
    print("====================================================\n")
