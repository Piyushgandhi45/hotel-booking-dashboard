import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np 

# --- Configuration ---
FILE_NAME = 'hotel_bookings.csv' 
COLOR_THEME = 'plotly_dark'
# Note: For a fully dark theme experience, run Streamlit with: 
# streamlit run your_script.py --theme.base "dark"
st.set_page_config(layout="wide")

# Define color palettes
COLOR_DISCRETE_PALETTE = px.colors.qualitative.Bold 
COLOR_CANCELLATION = ['#28a745', '#dc3545'] # Green for Not Canceled, Red for Canceled
COLOR_PRIMARY_SEQUENCE = px.colors.sequential.Teal

# ----------------------------------------------------------------------
# --- Helper Function: Robust Column Finder (Handles Column Name Variations) ---
# ----------------------------------------------------------------------
def find_column_robustly(df_cols, possibilities, component, is_mandatory=True):
    """
    Checks the dataframe columns against a list of common possibilities
    (in lowercase) to find the correct column name.
    """
    df_cols_map = {col.lower(): col for col in df_cols} 
    
    for col_lower in possibilities:
        if col_lower in df_cols_map:
            return df_cols_map[col_lower]
    
    if is_mandatory:
        st.error(f"FATAL ERROR: Could not find the mandatory column for: '{component}'.")
        st.markdown("### 🛑 ACTION REQUIRED 🛑")
        st.error(f"The script checked for the following (in lowercase): *{', '.join(possibilities)}*.")
        st.error(f"Please check your original CSV file's headers and update the corresponding list in the 'load_data' function.")
        st.stop()
        return None
    return None

# ------------------------------------------------------------
# --- Data Loading & Cleaning Function (Highly Resilient) ---
# ------------------------------------------------------------
@st.cache_data
def load_data(file_name):
    try:
        df = pd.read_csv(file_name)
    except FileNotFoundError:
        st.error(f"Error: '{file_name}' not found. Please ensure the file is in the same folder.")
        st.stop()
        return None

    original_cols = df.columns.tolist()
    df.columns = df.columns.str.lower()
    
    # 1. Robust Column Standardization 
    adr_col_original = find_column_robustly(original_cols, ['adr', 'average_daily_rate'], 'ADR', is_mandatory=True)
    df = df.rename(columns={adr_col_original.lower(): 'avg_price_per_room'})

    hotel_type_col_original = find_column_robustly(original_cols, ['hotel', 'type_of_hotel', 'hotel_type'], 'type of hotel', is_mandatory=True)
    df = df.rename(columns={hotel_type_col_original.lower(): 'type_of_hotel'})

    is_cancelled_col_original = find_column_robustly(original_cols, ['is_canceled', 'is_cancelled'], 'is_cancelled', is_mandatory=True)
    df = df.rename(columns={is_cancelled_col_original.lower(): 'is_cancelled'})
    
    market_segment_col_original = find_column_robustly(original_cols, ['market_segment', 'market'], 'market_segment', is_mandatory=True)
    df = df.rename(columns={market_segment_col_original.lower(): 'market_segment'})

    lead_time_col_original = find_column_robustly(original_cols, ['lead_time', 'leadtime'], 'lead_time', is_mandatory=True)
    df = df.rename(columns={lead_time_col_original.lower(): 'lead_time'})

    country_col_original = find_column_robustly(original_cols, ['country'], 'country', is_mandatory=True)
    df = df.rename(columns={country_col_original.lower(): 'country'})
    
    # 2. Date Column Handling 
    year_cols_possibilities = ['year', 'arrival_year', 'arrival_date_year', 'arrival_date_yr'] 
    month_cols_possibilities = ['month', 'arrival_month', 'arrival_date_month', 'arrival_mnth']
    day_col = find_column_robustly(original_cols, ['day', 'arrival_day', 'arrival_date_day_of_month', 'arrival_day_of_month', 'arrivalday', 'day_of_month', 'arrival_date_day'], 'arrival day', is_mandatory=False) 
    
    # Robustly find the correct column names for year and month
    year_col = find_column_robustly(original_cols, year_cols_possibilities, 'arrival year', is_mandatory=True)
    month_col = find_column_robustly(original_cols, month_cols_possibilities, 'arrival month', is_mandatory=True)

    if day_col is None:
        day_col_lower = 'synthetic_day_1' 
        df[day_col_lower] = 1
    else:
        day_col_lower = day_col.lower()
    
    # Use the found (and now defined) column names
    year_col_lower = year_col.lower()
    month_col_lower = month_col.lower()
    
    try:
        month_part = df[month_col_lower].astype(str).str.strip().str.capitalize()
        
        df['arrival_date'] = pd.to_datetime(
            df[year_col_lower].astype(str) + '-' + 
            month_part + '-' + 
            df[day_col_lower].astype(str), 
            format='%Y-%B-%d', 
            errors='coerce'
        )
    except Exception as e:
        st.error(f"Date Parsing Error: Failed to combine columns. Error: {e}")
        st.stop()
        return None
        
    # 3. Final Data Cleaning and Feature Engineering 
    df.dropna(subset=['arrival_date', 'avg_price_per_room', 'country'], inplace=True) 
    
    # CRITICAL CLEANING: Filter outliers
    df = df[df['avg_price_per_room'].between(5, 600, inclusive='both')]
    df = df[df['lead_time'] >= 0]
    
    # Feature Engineering for Charts
    df['arrival_month_ym'] = df['arrival_date'].dt.strftime('%Y-%m') 
    df['arrival_month_y'] = df['arrival_date'].dt.strftime('%Y')
    df['arrival_month_m'] = df['arrival_date'].dt.strftime('%m')
    df['Hotel_Type'] = df['type_of_hotel'].apply(lambda x: 'City Hotel' if x == 'City Hotel' else ('Resort Hotel' if x == 'Resort Hotel' else 'Unknown'))
    # Use the new green/red palette here
    df['is_cancelled_text'] = df['is_cancelled'].apply(lambda x: 'Canceled' if x == 1 else 'Not Canceled')
    df['revenue'] = df['avg_price_per_room'] 
    df['market_segment'] = df['market_segment'].str.replace('_', ' ').str.title().str.strip()
    
    return df

df = load_data(FILE_NAME)

if df is None:
    st.stop()
    
# ------------------------------------
# --- 1. KPI Calculations & Deltas ---
# ------------------------------------
total_bookings = len(df)
cancellation_count = df['is_cancelled'].sum()
overall_cancellation_rate = cancellation_count / total_bookings if total_bookings > 0 else 0
total_avg_adr = df['avg_price_per_room'].mean()

# --- KPI Deltas / Simulation (for arrow design) ---
target_bookings = 100000 
target_cancellation_rate = 0.20 # 20% is a common benchmark
target_adr = 100.0

# KPI 1: Total Bookings (Higher is Better)
bookings_delta = total_bookings - target_bookings
bookings_delta_str = f"{bookings_delta:,}"
bookings_delta_color = "normal" if bookings_delta > 0 else "inverse" 

# KPI 2: Total Confirmed Bookings (Cancellations are losses/negative change)
confirmed_delta_str = f"-{cancellation_count:,}" # Show cancellations as the negative delta
confirmed_delta_color = "inverse" # Inverse (Red) because cancellations are bad

# KPI 3: Overall Cancellation Rate (Lower is Better, so a positive delta is bad)
cancellation_delta = overall_cancellation_rate - target_cancellation_rate
cancellation_delta_percent = f"{cancellation_delta:.2%}"
cancellation_delta_color = "inverse" if cancellation_delta > 0 else "normal" 

# KPI 4: Avg Daily Rate (ADR) (Higher is Better)
adr_delta = total_avg_adr - target_adr
adr_delta_str = f"${adr_delta:,.2f}"
adr_delta_color = "normal" if adr_delta > 0 else "inverse" 


# ------------------------------------
# --- 2. Dashboard Layout & KPIs ---
# ------------------------------------
st.title("🏆 Best Output Hotel Booking Dashboard (Optimized)")
st.markdown("A clean, robust layout focusing on essential metrics for reliable visualization.")
st.markdown("---")

# KPI Cards with Arrows and Conditional Color
kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)

# KPI 1: Total Bookings Processed
kpi_col1.metric(
    "Total Bookings Processed", 
    f"{total_bookings:,}", 
    delta=bookings_delta_str, 
    delta_color=bookings_delta_color # Green if above target, Red if below
)

# KPI 2: Total Confirmed Bookings
kpi_col2.metric(
    "Total Confirmed Bookings", 
    f"{total_bookings - cancellation_count:,}",
    delta=confirmed_delta_str, # Always red arrow pointing down for lost bookings
    delta_color=confirmed_delta_color 
)

# KPI 3: Overall Cancellation Rate
kpi_col3.metric(
    "Overall Cancellation Rate", 
    f"{overall_cancellation_rate:.2%}",
    delta=cancellation_delta_percent, # Red if above target (higher risk), Green if below
    delta_color=cancellation_delta_color
)

# KPI 4: Avg Daily Rate (ADR)
kpi_col4.metric(
    "Avg Daily Rate (ADR)", 
    f"${total_avg_adr:,.2f}",
    delta=adr_delta_str, # Green if above target, Red if below
    delta_color=adr_delta_color
)

st.markdown("---")

# ----------------------------------------------------
# --- 3. Data Aggregations for Charts ---
# ----------------------------------------------------

# Data for Chart 1 (Lead Time Group Bar Chart)
# Define bins and labels for lead time groups
bins = [0, 7, 30, 90, 180, 365, df['lead_time'].max()]
labels = ['Same Week (0-7)', 'Same Month (8-30)', '1-3 Months (31-90)', '3-6 Months (91-180)', '6-12 Months (181-365)', '1+ Year']

# Use pd.cut to create lead time bins
df['lead_time_bin'] = pd.cut(df['lead_time'], bins=bins, labels=labels, right=False, include_lowest=True)

lead_time_by_type = df.groupby(['lead_time_bin', 'Hotel_Type']).size().reset_index(name='Booking_Count')
# Ensure the bins are ordered for correct plotting
lead_time_by_type['lead_time_bin'] = pd.Categorical(lead_time_by_type['lead_time_bin'], categories=labels, ordered=True)
lead_time_by_type = lead_time_by_type.sort_values('lead_time_bin')


# Data for Chart 2 (Cancellation Volume)
cancellation_by_type = df.groupby(['Hotel_Type', 'is_cancelled_text']).size().reset_index(name='Booking_Count')

# Data for Chart 4 (Monthly Trend Stacked Bar Chart)
monthly_bookings_by_type = df.groupby(['arrival_month_ym', 'Hotel_Type']).size().reset_index(name='Booking_Count')


# Data for Chart 5 (ADR Trend)
adr_trend = df.groupby(['arrival_month_ym', 'arrival_month_m'])['avg_price_per_room'].mean().reset_index(name='Current_ADR')
adr_trend['Last_Year_ADR'] = adr_trend['Current_ADR'].shift(12) 

# Data for Chart 3 (Market Segment)
market_segment_counts = df['market_segment'].value_counts().nlargest(5).reset_index()
market_segment_counts.columns = ['Market_Segment', 'Count']

# ----------------------------------------------------
# --- 4. Chart Layout (2x3 Grid) ---
# ----------------------------------------------------

# Row 1: Distribution and Segment Breakdown
chart_col1, chart_col2, chart_col3 = st.columns(3)

# CHART 1/5: Lead Time Distribution -> GROUPED BAR CHART
with chart_col1:
    st.markdown("##### 1. Booking Volume by Lead Time Group (Bar Chart)")
    
    fig_lead_time_bar = px.bar(
        lead_time_by_type,
        x='lead_time_bin',
        y='Booking_Count',
        color='Hotel_Type',
        barmode='group',
        template=COLOR_THEME,
        color_discrete_sequence=COLOR_DISCRETE_PALETTE,
        title='Booking Count by Lead Time Group and Hotel Type'
    )
    fig_lead_time_bar.update_xaxes(title_text='Lead Time Group')
    fig_lead_time_bar.update_yaxes(title_text='Total Bookings')
    st.plotly_chart(fig_lead_time_bar, use_container_width=True)

# CHART 2/5: Cancellation Volume by Hotel Type -> STACKED BAR CHART 
with chart_col2:
    st.markdown("##### 2. Cancellation Volume by Hotel Type (Stacked Bar)")
    
    fig_stacked_bar = px.bar(
        cancellation_by_type,
        x='Hotel_Type',
        y='Booking_Count',
        color='is_cancelled_text',
        template=COLOR_THEME,
        color_discrete_sequence=COLOR_CANCELLATION, # Uses the new Green/Red
        labels={'Booking_Count': 'Total Bookings', 'is_cancelled_text': 'Status'},
        title='Canceled vs. Not Canceled Bookings by Hotel Type'
    )
    fig_stacked_bar.update_xaxes(title_text="")
    fig_stacked_bar.update_layout(barmode='stack', legend_title_text='Booking Status')
    st.plotly_chart(fig_stacked_bar, use_container_width=True)

# CHART 3/5: Market Segment Share -> PIE CHART 
with chart_col3:
    st.markdown("##### 3. Top 5 Market Segment Share (Donut Chart)")
    
    fig_pie = px.pie(
        market_segment_counts,
        names='Market_Segment',
        values='Count',
        color='Market_Segment',
        color_discrete_sequence=COLOR_DISCRETE_PALETTE,
        template=COLOR_THEME,
        hole=0.4, 
        title='Booking Share by Market Segment'
    )
    fig_pie.update_traces(textinfo='percent+label')
    fig_pie.update_layout(margin=dict(t=50, b=0, l=0, r=0))
    st.plotly_chart(fig_pie, use_container_width=True)

st.markdown("---")

# Row 2: Trends and Geographical Breakdown
chart_col4, chart_col5, chart_col6 = st.columns(3) 

# CHART 4/5: Monthly Booking Volume Trend -> STACKED BAR CHART
with chart_col4:
    st.markdown("##### 4. Monthly Booking Volume (Stacked Bar)")
    
    fig_stacked_trend = px.bar(
        monthly_bookings_by_type,
        x='arrival_month_ym',
        y='Booking_Count',
        color='Hotel_Type',
        labels={'Booking_Count': 'Booking Volume', 'arrival_month_ym': 'Arrival Month'},
        template=COLOR_THEME,
        color_discrete_sequence=COLOR_DISCRETE_PALETTE,
        title='Monthly Booking Volume Stacked by Hotel Type'
    )
    fig_stacked_trend.update_xaxes(dtick="M3", tickformat="%Y-%m", title_text="Time")
    fig_stacked_trend.update_yaxes(title_text="Total Booking Volume")
    fig_stacked_trend.update_layout(barmode='stack', legend_title_text='Hotel Type')
    st.plotly_chart(fig_stacked_trend, use_container_width=True)

# CHART 5/5: ADR Trend vs. Last Year ADR -> COMPARATIVE LINE CHART
with chart_col5:
    st.markdown("##### 5. ADR vs. Last Year ADR (Comparative Line Chart)")
    
    # Filter out initial blank rows created by the .shift(12) simulation
    adr_plot_data = adr_trend.dropna(subset=['Last_Year_ADR']) 

    fig_adr_comp = go.Figure()

    fig_adr_comp.add_trace(go.Scatter(
        x=adr_plot_data['arrival_month_ym'], 
        y=adr_plot_data['Current_ADR'], 
        name='Current Year ADR',
        mode='lines+markers',
        line=dict(color=COLOR_CANCELLATION[0], width=2) # Using a distinct color (Green)
    ))
    fig_adr_comp.add_trace(go.Scatter(
        x=adr_plot_data['arrival_month_ym'], 
        y=adr_plot_data['Last_Year_ADR'], 
        name='Simulated Last Year ADR',
        mode='lines',
        line=dict(color=COLOR_CANCELLATION[1], width=2, dash='dot') # Using a distinct color (Red)
    ))

    fig_adr_comp.update_layout(
        title='ADR Comparison: Current vs. Last Year (Simulated)',
        template=COLOR_THEME,
        xaxis=dict(title='Time (Arrival Month)', dtick="M3", tickformat="%Y-%m"),
        yaxis=dict(title='Average Daily Rate ($)'),
        legend=dict(x=0.01, y=1.1, orientation="h")
    )
    st.plotly_chart(fig_adr_comp, use_container_width=True)

