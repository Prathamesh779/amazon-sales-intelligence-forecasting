import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from xgboost import XGBRegressor
from datetime import timedelta

# --- 1. ENTERPRISE PAGE SETUP & CSS ---
st.set_page_config(page_title="Amazon RevOps | Enterprise", layout="wide", initial_sidebar_state="expanded", page_icon="⚡")

st.markdown("""
    <style>
    #MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}
    .block-container { padding-top: 1rem; padding-bottom: 0rem; max-width: 98%; }
    h1, h2, h3 {color: #0f172a;}
    
    /* Premium KPI Cards */
    div[data-testid="metric-container"] {
        background-color: #ffffff; border: 1px solid #e2e8f0; padding: 15px 20px; 
        border-radius: 10px; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        border-left: 5px solid #2563eb; transition: transform 0.2s ease;
    }
    div[data-testid="metric-container"]:hover { transform: translateY(-2px); box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1); }
    
    /* Alert Boxes */
    .alert-box { padding: 12px; border-radius: 8px; margin-bottom: 12px; font-size: 14px; display: flex; align-items: center; gap: 10px;}
    .alert-danger { background-color: #fef2f2; border: 1px solid #fecaca; color: #991b1b; }
    .alert-success { background-color: #f0fdf4; border: 1px solid #bbf7d0; color: #166534; }
    .alert-warning { background-color: #fffbeb; border: 1px solid #fde68a; color: #92400e; }
    </style>
""", unsafe_allow_html=True)

# --- 2. ADVANCED DATA ENGINEERING ---
@st.cache_data
def load_and_engineer_data():
    df = pd.read_csv('../Dataset/Amazon Sale Report.csv', low_memory=False)
    
    # Smart Column Mapping (Handles different CSV versions)
    col_map = {
        'date': next((c for c in df.columns if 'date' in c.lower()), 'Date'),
        'rev': next((c for c in df.columns if 'amount' in c.lower()), 'Amount'),
        'status': next((c for c in df.columns if 'status' in c.lower() and 'courier' not in c.lower()), 'Status'),
        'state': next((c for c in df.columns if 'state' in c.lower()), None),
        'b2b': next((c for c in df.columns if 'b2b' in c.lower()), None),
        'fulfill': next((c for c in df.columns if 'fulfilment' in c.lower() or 'fulfillment' in c.lower()), None),
        'qty': next((c for c in df.columns if 'qty' in c.lower()), None)
    }
    
    clean_df = df.dropna(subset=[col_map['date'], col_map['rev']]).copy()
    clean_df[col_map['rev']] = pd.to_numeric(clean_df[col_map['rev']], errors='coerce')
    clean_df[col_map['date']] = pd.to_datetime(clean_df[col_map['date']], errors='coerce')
    clean_df = clean_df.dropna(subset=[col_map['date'], col_map['rev']])
    
    # Feature Engineering
    clean_df['DayOfWeek'] = clean_df[col_map['date']].dt.day_name()
    if col_map['qty']:
        clean_df['Unit_Price'] = clean_df[col_map['rev']] / clean_df[col_map['qty']].replace(0, 1)
        
    return clean_df, df, col_map

with st.spinner("Initializing Enterprise Data Engine..."):
    clean_df, raw_df, cols = load_and_engineer_data()
    
    # --- 3. MASTER CONTROL PANEL (SIDEBAR) ---
    with st.sidebar:
        st.image("https://upload.wikimedia.org/wikipedia/commons/a/a9/Amazon_logo.svg", width=150)
        st.markdown("## ⚙️ RevOps Engine")
        
        st.markdown("### 🎯 Market Segment")
        all_categories = clean_df['Category'].dropna().unique().tolist()
        selected_cats = st.multiselect("Product Category", options=all_categories, default=all_categories[:5])
        
        st.markdown("### 🧠 AI Parameters")
        forecast_horizon = st.slider("Forecast Horizon (Days)", min_value=7, max_value=90, value=30, step=1)
        
        st.divider()
        st.markdown("### 🚦 System Health")
        
        # Advanced Alerting System
        status_counts = raw_df[raw_df['Category'].isin(selected_cats)][cols['status']].value_counts()
        total_orders = status_counts.sum()
        cancel_rate = (status_counts.filter(like='Cancelled').sum() / total_orders) * 100 if total_orders > 0 else 0
        
        if cancel_rate > 12:
            st.markdown(f'<div class="alert-box alert-danger">🚨 <b>CRITICAL:</b> Cancellation rate is {cancel_rate:.1f}%. Immediate logistics audit required.</div>', unsafe_allow_html=True)
        elif cancel_rate > 5:
            st.markdown(f'<div class="alert-box alert-warning">⚠️ <b>WARNING:</b> Cancellation rate creeping up ({cancel_rate:.1f}%).</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="alert-box alert-success">✅ <b>OPTIMAL:</b> Logistics operating within normal parameters ({cancel_rate:.1f}% churn).</div>', unsafe_allow_html=True)

    if not selected_cats:
        st.error("SYSTEM HALTED: Please select at least one Product Category to run analytics.")
        st.stop()
        
    filtered_df = clean_df[clean_df['Category'].isin(selected_cats)]
    valid_df = filtered_df[~filtered_df[cols['status']].str.contains('Cancelled', case=False, na=False)]
    
    # --- 4. XGBOOST MACHINE LEARNING & FEATURE IMPORTANCE ---
    daily_data = valid_df.groupby(cols['date'])[cols['rev']].sum().reset_index().sort_values(cols['date']).reset_index(drop=True)
    daily_data['day_of_week'] = daily_data[cols['date']].dt.dayofweek
    daily_data['month'] = daily_data[cols['date']].dt.month
    daily_data['day'] = daily_data[cols['date']].dt.day
    daily_data['is_weekend'] = daily_data['day_of_week'].isin([5, 6]).astype(int)
    daily_data['time_index'] = np.arange(len(daily_data))
    
    # Adding rolling averages for model features
    daily_data['rolling_7d'] = daily_data[cols['rev']].rolling(window=7, min_periods=1).mean()
    
    features = ['day_of_week', 'month', 'day', 'is_weekend', 'time_index', 'rolling_7d']
    X = daily_data[features]
    y = daily_data[cols['rev']]
    
    model = XGBRegressor(n_estimators=150, max_depth=6, learning_rate=0.05, random_state=42)
    model.fit(X, y)
    
    # Extract Feature Importance
    importance_df = pd.DataFrame({'Feature': features, 'Importance': model.feature_importances_}).sort_values(by='Importance', ascending=True)
    
    last_date = daily_data[cols['date']].max()
    future_dates = [last_date + timedelta(days=i) for i in range(1, forecast_horizon + 1)]
    future_df = pd.DataFrame({cols['date']: future_dates})
    future_df['day_of_week'] = future_df[cols['date']].dt.dayofweek
    future_df['month'] = future_df[cols['date']].dt.month
    future_df['day'] = future_df[cols['date']].dt.day
    future_df['is_weekend'] = future_df['day_of_week'].isin([5, 6]).astype(int)
    future_df['time_index'] = daily_data['time_index'].max() + np.arange(1, forecast_horizon + 1)
    # Forward fill the last known rolling average for the forecast
    future_df['rolling_7d'] = daily_data['rolling_7d'].iloc[-1] 
    
    future_df['Forecast'] = [max(0, p) for p in model.predict(future_df[features])]

    # --- 5. ENTERPRISE UI & WORKSPACES ---
    st.markdown("<h1>⚡ Global Revenue Operations Console</h1>", unsafe_allow_html=True)
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "💰 Financial CFO View", 
        "🧠 AI Forecast & Drivers", 
        "📦 Logistics & Demographics", 
        "🔥 Product Heatmap",
        "🗄️ Database & Export"
    ])

    # --- TAB 1: FINANCIAL CFO VIEW (WATERFALL & KPIs) ---
    with tab1:
        st.write("")
        # Financial Calculations
        gross_rev = filtered_df[cols['rev']].sum()
        cancelled_rev = filtered_df[filtered_df[cols['status']].str.contains('Cancelled', case=False, na=False)][cols['rev']].sum()
        net_rev = gross_rev - cancelled_rev
        aov = net_rev / len(valid_df) if len(valid_df) > 0 else 0
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Gross Merchandise Value (GMV)", f"${gross_rev:,.0f}")
        col2.metric("Revenue Leakage (Cancellations)", f"-${cancelled_rev:,.0f}")
        col3.metric("Net Realized Revenue", f"${net_rev:,.0f}", f"{(net_rev/gross_rev)*100:.1f}% retention")
        col4.metric("Avg Order Value (Net)", f"${aov:.2f}")
        
        st.write("---")
        col_wf, col_pie = st.columns([6, 4])
        
        with col_wf:
            st.markdown("**💸 Revenue Leakage Waterfall**")
            fig_wf = go.Figure(go.Waterfall(
                name="Revenue", orientation="v",
                measure=["relative", "relative", "total"],
                x=["Gross Revenue", "Cancellations / RTO", "Net Realized Revenue"],
                y=[gross_rev, -cancelled_rev, net_rev],
                textposition="outside",
                text=[f"${gross_rev/1000:.0f}k", f"-${cancelled_rev/1000:.0f}k", f"${net_rev/1000:.0f}k"],
                connector={"line":{"color":"rgb(63, 63, 63)"}},
                decreasing={"marker":{"color":"#ef4444"}},
                increasing={"marker":{"color":"#10b981"}},
                totals={"marker":{"color":"#3b82f6"}}
            ))
            fig_wf.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', margin=dict(t=30, b=0, l=0, r=0))
            st.plotly_chart(fig_wf, use_container_width=True)
            
        with col_pie:
            if cols['b2b'] is not None:
                st.markdown("**🏢 B2B Wholesale vs B2C Consumer Split**")
                b2b_sales = valid_df.groupby(cols['b2b'])[cols['rev']].sum().reset_index()
                # Map booleans to strings if needed
                b2b_sales[cols['b2b']] = b2b_sales[cols['b2b']].astype(str).map({'True': 'B2B (Wholesale)', 'False': 'B2C (Consumer)', 'true': 'B2B', 'false': 'B2C'})
                
                fig_b2b = px.pie(b2b_sales, values=cols['rev'], names=cols['b2b'], hole=0.5, color_discrete_sequence=['#8b5cf6', '#3b82f6'])
                fig_b2b.update_layout(height=400, margin=dict(t=30, b=0, l=0, r=0))
                st.plotly_chart(fig_b2b, use_container_width=True)

    # --- TAB 2: AI FORECAST & MACHINE LEARNING ---
    with tab2:
        st.write("")
        col_ai_chart, col_ai_exp = st.columns([7, 3])
        
        with col_ai_chart:
            st.markdown(f"**🚀 XGBoost {forecast_horizon}-Day Revenue Projection**")
            fig_ai = go.Figure()
            fig_ai.add_trace(go.Scatter(x=daily_data[cols['date']].tail(60), y=daily_data[cols['rev']].tail(60), mode='lines', name='Actual', line=dict(color='#0f172a', width=2)))
            fig_ai.add_trace(go.Scatter(x=future_df[cols['date']], y=future_df['Forecast'], mode='lines', name='AI Prediction', line=dict(color='#2563eb', width=3, dash='dot'), fill='tozeroy', fillcolor='rgba(37, 99, 235, 0.1)'))
            fig_ai.add_vline(x=last_date, line_dash="dash", line_color="#cbd5e1", annotation_text="Today")
            fig_ai.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', hovermode='x unified', margin=dict(t=30, b=0, l=0, r=0))
            st.plotly_chart(fig_ai, use_container_width=True)
            
        with col_ai_exp:
            st.markdown("**🧠 Model Feature Importance**")
            st.caption("What variables are driving the AI's decisions?")
            fig_imp = px.bar(importance_df, x='Importance', y='Feature', orientation='h', color='Importance', color_continuous_scale='Blues')
            fig_imp.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', margin=dict(t=30, b=0, l=0, r=0), coloraxis_showscale=False)
            st.plotly_chart(fig_imp, use_container_width=True)

    # --- TAB 3: LOGISTICS & DEMOGRAPHICS ---
    with tab3:
        st.write("")
        col_geo, col_ful = st.columns([6, 4])
        
        with col_geo:
            if cols['state']:
                st.markdown("**🌍 Regional GMV Dominance (Treemap)**")
                state_data = valid_df.groupby(cols['state'])[cols['rev']].sum().reset_index()
                state_data = state_data[state_data[cols['rev']] > 0].nlargest(20, cols['rev'])
                fig_geo = px.treemap(state_data, path=[cols['state']], values=cols['rev'], color=cols['rev'], color_continuous_scale='Teal')
                fig_geo.update_layout(height=400, margin=dict(t=30, b=0, l=0, r=0))
                st.plotly_chart(fig_geo, use_container_width=True)
                
        with col_ful:
            if cols['fulfill']:
                st.markdown("**📦 Fulfillment Network Efficiency**")
                ful_data = valid_df.groupby(cols['fulfill'])[cols['rev']].sum().reset_index()
                fig_ful = px.pie(ful_data, values=cols['rev'], names=cols['fulfill'], color_discrete_sequence=['#f59e0b', '#10b981'])
                fig_ful.update_layout(height=400, margin=dict(t=30, b=0, l=0, r=0))
                st.plotly_chart(fig_ful, use_container_width=True)

    # --- TAB 4: PRODUCT HEATMAP ---
    with tab4:
        st.write("")
        st.markdown("**🔥 Category Performance by Day of Week**")
        st.caption("Identifies peak purchasing days for specific product categories to optimize marketing spend.")
        
        # Create a cross-tabulation for the Heatmap
        heatmap_data = pd.crosstab(valid_df['DayOfWeek'], valid_df['Category'], values=valid_df[cols['rev']], aggfunc='sum').fillna(0)
        # Order days correctly
        days_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        heatmap_data = heatmap_data.reindex(days_order)
        
        fig_heat = px.imshow(heatmap_data, text_auto='.0f', aspect="auto", color_continuous_scale='YlOrRd')
        fig_heat.update_layout(height=500, margin=dict(t=30, b=0, l=0, r=0))
        st.plotly_chart(fig_heat, use_container_width=True)

    # --- TAB 5: DATABASE & EXPORT ---
    with tab5:
        st.write("")
        st.markdown("### 🗄️ Raw Data Interrogation")
        st.dataframe(filtered_df.head(1000), use_container_width=True, height=400)
        
        col_ex1, col_ex2 = st.columns(2)
        col_ex1.download_button("📥 Export Filtered Dataset (CSV)", data=filtered_df.to_csv(index=False).encode('utf-8'), file_name="amazon_filtered_data.csv", mime="text/csv", use_container_width=True)
        col_ex2.download_button("📥 Export AI Forecast (CSV)", data=future_df.to_csv(index=False).encode('utf-8'), file_name="amazon_ai_forecast.csv", mime="text/csv", use_container_width=True)