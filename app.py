import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from textblob import TextBlob
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="Voice of the Learner",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# CUSTOM CSS - MODERN GEOMETRIC THEME (FINAL)
# ============================================
st.markdown("""
    <style>
    /* Import Google Font - Poppins */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800;900&display=swap');

    /* Only apply Poppins to actual text containers, NOT buttons or generic divs */
    h1, h2, h3, h4, h5, h6, p, label, input, textarea, .stMarkdown {
        font-family: 'Poppins', sans-serif !important;
    }

    /* Explicitly fix the Sidebar Toggle Button to use the correct icon font */
    button[kind="header"] {
        font-family: 'Material Symbols Rounded', sans-serif !important;
    }

    [data-testid="stSidebarCollapsedControl"] {
        font-family: 'Material Symbols Rounded', sans-serif !important;
    }

    /* ============================================ */
    /* GLOBAL LAYOUT */
    /* ============================================ */
    .main {
        background-color: #F4F6F9;
        font-family: 'Poppins', sans-serif;
        position: relative;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        position: relative;
        z-index: 1;
    }

    /* ============================================ */
    /* STREAMLIT TOOLBAR - SIMPLE & VISIBLE */
    /* ============================================ */
    [data-testid="stToolbar"] {
        right: 2rem;
        visibility: visible !important;
        z-index: 9999999 !important;
    }

    [data-testid="stToolbar"] button {
        color: #000000 !important;
    }

    /* Hide Streamlit branding and Deploy button */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    [data-testid="stDeployButton"] {visibility: hidden;}
    .stDeployButton {display: none !important;}

    /* ============================================ */
    /* TYPOGRAPHY - ONLY HEADERS GET BLUE BAR */
    /* ============================================ */
    h1, h2, h3 {
        color: #172B4D !important;
        font-family: 'Poppins', sans-serif !important;
    }

    /* Main Title - NO blue bar */
    h1 {
        font-weight: 800;
        font-size: 3rem;
        text-align: center;
        margin-bottom: 0.5rem;
    }

    /* Section Headers - WITH blue bar */
    h2 {
        font-weight: 700;
        font-size: 1.75rem;
        margin-bottom: 1.5rem;
        margin-top: 2.5rem;
        border-left: 5px solid #2962FF !important;
        padding-left: 20px !important;
    }

    /* Subsection Headers - WITH blue bar and proper spacing */
    h3 {
        font-weight: 600;
        font-size: 1.3rem;
        margin-bottom: 1rem;
        border-left: 5px solid #2962FF !important;
        padding-left: 15px !important;
    }

    p, span, div, label {
        color: #172B4D;
        font-family: 'Poppins', sans-serif;
    }

    /* ============================================ */
    /* CUSTOM METRIC CARDS - HTML BASED */
    /* ============================================ */
    /* Metrics are now rendered with custom HTML */
    /* No st.metric styling needed */

    /* ============================================ */
    /* CHART CONTAINERS - NO BLUE BAR! */
    /* ============================================ */
    div[data-testid="stPlotlyChart"] {
        background-color: #FFFFFF;
        padding: 1.5rem;
        border-radius: 16px;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.08);
        border-left: none !important;
    }

    /* ============================================ */
    /* SIDEBAR */
    /* ============================================ */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #FFFFFF 0%, #F8F9FB 100%);
        border-right: 1px solid #E0E6ED;
        z-index: 10;
    }

    section[data-testid="stSidebar"] h3 {
        color: #2962FF !important;
        border-left: none !important;
        padding-left: 0 !important;
    }

    /* ============================================ */
    /* DATAFRAME */
    /* ============================================ */
    div[data-testid="stDataFrame"] {
        background-color: #FFFFFF;
        padding: 1rem;
        border-radius: 12px;
        box-shadow: 0 2px 12px rgba(0, 0, 0, 0.06);
        border-left: 4px solid #2962FF;
    }

    /* ============================================ */
    /* BUTTONS */
    /* ============================================ */
    .stDownloadButton button {
        background: linear-gradient(135deg, #2962FF 0%, #1E88E5 100%);
        color: #FFFFFF !important;
        font-weight: 600;
        border-radius: 10px;
        padding: 0.6rem 2rem;
        border: none;
        font-size: 0.95rem;
        box-shadow: 0 4px 12px rgba(41, 98, 255, 0.25);
    }

    .stDownloadButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(41, 98, 255, 0.35);
    }

    /* ============================================ */
    /* INFO BOXES IN SIDEBAR */
    /* ============================================ */
    .info-box {
        background: linear-gradient(135deg, #E8F4FD 0%, #D1E9F6 100%);
        padding: 1.2rem;
        border-radius: 12px;
        border-left: 4px solid #2962FF;
        margin-top: 1rem;
    }

    .info-box p {
        margin: 0.4rem 0;
        color: #172B4D !important;
        font-size: 0.9rem;
    }

    .info-box strong {
        color: #2962FF !important;
        font-weight: 600;
    }

    /* ============================================ */
    /* ENSURE TEXT VISIBILITY */
    /* ============================================ */
    .stMarkdown {
        color: #172B4D !important;
    }

    [data-testid="stMarkdownContainer"] {
        color: #172B4D !important;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================
# DATA LOADING & SENTIMENT ANALYSIS
# ============================================
@st.cache_data
def load_data():
    """Load the feedback dataset"""
    df = pd.read_csv('feedback_data.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    return df

def analyze_sentiment(text):
    """Analyze sentiment using TextBlob"""
    blob = TextBlob(str(text))
    polarity = blob.sentiment.polarity

    if polarity > 0.1:
        return 'Positive', polarity
    elif polarity < -0.1:
        return 'Negative', polarity
    else:
        return 'Neutral', polarity

# ============================================
# MAIN APPLICATION
# ============================================
try:
    df = load_data()

    # Apply sentiment analysis
    df[['Sentiment', 'Polarity']] = df['Feedback'].apply(
        lambda x: pd.Series(analyze_sentiment(x))
    )

    # ============================================
    # HEADER
    # ============================================
    st.title("Voice of the Learner")
    st.markdown("<p style='text-align: center; color: #2962FF; font-size: 1.15rem; margin-bottom: 2.5rem;'>Professional Training Feedback Analytics & Sentiment Intelligence Platform</p>", unsafe_allow_html=True)

    # ============================================
    # SIDEBAR
    # ============================================
    with st.sidebar:
        st.markdown("### Filter Controls")
        st.markdown("")

        # Course filter
        all_courses = ['All Courses'] + sorted(df['Course_Name'].unique().tolist())
        selected_course = st.selectbox(
            "Select Course",
            options=all_courses
        )

        st.markdown("---")

        # Apply filters
        if selected_course != 'All Courses':
            filtered_df = df[df['Course_Name'] == selected_course].copy()
        else:
            filtered_df = df.copy()

        # Dataset info
        st.markdown("### Dataset Overview")
        st.markdown(f"""
        <div class='info-box'>
            <p><strong>Total Feedback:</strong> {len(filtered_df)} entries</p>
            <p><strong>Date Range:</strong><br>{filtered_df['Date'].min().strftime('%B %d, %Y')} to<br>{filtered_df['Date'].max().strftime('%B %d, %Y')}</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("")
        st.markdown("### Quick Stats")
        total_courses = filtered_df['Course_Name'].nunique()
        total_roles = filtered_df['Role'].nunique()
        st.markdown(f"""
        <div class='info-box'>
            <p><strong>Courses:</strong> {total_courses}</p>
            <p><strong>Roles:</strong> {total_roles}</p>
        </div>
        """, unsafe_allow_html=True)

    # ============================================
    # KEY PERFORMANCE INDICATORS (CUSTOM HTML)
    # ============================================
    st.markdown("## Key Performance Indicators")

    # Calculate metrics
    total_feedback = len(filtered_df)
    positive_count = len(filtered_df[filtered_df['Sentiment'] == 'Positive'])
    negative_count = len(filtered_df[filtered_df['Sentiment'] == 'Negative'])
    neutral_count = len(filtered_df[filtered_df['Sentiment'] == 'Neutral'])

    # Calculate percentages
    positive_pct = (positive_count/total_feedback*100)
    negative_pct = (negative_count/total_feedback*100)
    neutral_pct = (neutral_count/total_feedback*100)

    # Display compact custom HTML metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div style='background-color: #FFFFFF; padding: 15px 20px; border-radius: 12px; box-shadow: 0 2px 5px rgba(0, 0, 0, 0.05); text-align: center;'>
            <div style='font-size: 12px; color: #6B778C; font-weight: 600; letter-spacing: 0.5px; text-transform: uppercase; margin-bottom: 8px;'>Total Feedback</div>
            <div style='font-size: 32px; color: #172B4D; font-weight: 700; line-height: 1.2; font-family: Poppins;'>{total_feedback}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div style='background-color: #FFFFFF; padding: 15px 20px; border-radius: 12px; box-shadow: 0 2px 5px rgba(0, 0, 0, 0.05); text-align: center;'>
            <div style='font-size: 12px; color: #6B778C; font-weight: 600; letter-spacing: 0.5px; text-transform: uppercase; margin-bottom: 8px;'>Positive</div>
            <div style='font-size: 32px; color: #172B4D; font-weight: 700; line-height: 1.2; font-family: Poppins;'>{positive_count}</div>
            <div style='font-size: 13px; font-weight: 500; color: #36B37E; margin-top: 4px;'>{positive_pct:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div style='background-color: #FFFFFF; padding: 15px 20px; border-radius: 12px; box-shadow: 0 2px 5px rgba(0, 0, 0, 0.05); text-align: center;'>
            <div style='font-size: 12px; color: #6B778C; font-weight: 600; letter-spacing: 0.5px; text-transform: uppercase; margin-bottom: 8px;'>Negative</div>
            <div style='font-size: 32px; color: #172B4D; font-weight: 700; line-height: 1.2; font-family: Poppins;'>{negative_count}</div>
            <div style='font-size: 13px; font-weight: 500; color: #FF5630; margin-top: 4px;'>{negative_pct:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div style='background-color: #FFFFFF; padding: 15px 20px; border-radius: 12px; box-shadow: 0 2px 5px rgba(0, 0, 0, 0.05); text-align: center;'>
            <div style='font-size: 12px; color: #6B778C; font-weight: 600; letter-spacing: 0.5px; text-transform: uppercase; margin-bottom: 8px;'>Neutral</div>
            <div style='font-size: 32px; color: #172B4D; font-weight: 700; line-height: 1.2; font-family: Poppins;'>{neutral_count}</div>
            <div style='font-size: 13px; font-weight: 500; color: #6554C0; margin-top: 4px;'>{neutral_pct:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ============================================
    # VISUALIZATIONS
    # ============================================
    col_left, col_right = st.columns(2, gap="large")

    with col_left:
        st.markdown("### Sentiment Distribution")
        st.markdown("")

        # Sentiment counts
        sentiment_counts = filtered_df['Sentiment'].value_counts()

        # Color mapping
        color_map = {
            'Positive': '#2962FF',
            'Neutral': '#1E88E5',
            'Negative': '#0D47A1'
        }

        colors = [color_map.get(label, '#2962FF') for label in sentiment_counts.index]

        # Pie chart with white text on dark backgrounds
        fig_pie = go.Figure(data=[go.Pie(
            labels=sentiment_counts.index,
            values=sentiment_counts.values,
            hole=0.4,
            marker=dict(
                colors=colors,
                line=dict(color='#FFFFFF', width=3)
            ),
            textinfo='label+percent',
            textfont=dict(size=14, color='#FFFFFF', family='Poppins', weight=600)
        )])

        fig_pie.update_layout(
            showlegend=True,
            height=380,
            margin=dict(t=10, b=10, l=10, r=10),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(family='Poppins', color='#172B4D'),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=-0.15,
                xanchor="center",
                x=0.5
            )
        )

        st.plotly_chart(fig_pie, use_container_width=True)

    with col_right:
        st.markdown("### Feedback Word Cloud")
        st.markdown("")

        # Generate word cloud
        text = ' '.join(filtered_df['Feedback'].astype(str))

        wordcloud = WordCloud(
            width=1000,
            height=500,
            background_color='white',
            colormap='Blues',
            max_words=100,
            relative_scaling=0.5,
            min_font_size=10
        ).generate(text)

        # Display
        fig_wc, ax = plt.subplots(figsize=(10, 5))
        fig_wc.patch.set_facecolor('white')
        ax.set_facecolor('white')
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        plt.tight_layout(pad=0)

        st.pyplot(fig_wc)

    st.markdown("<br>", unsafe_allow_html=True)

    # ============================================
    # COURSE ANALYSIS
    # ============================================
    st.markdown("## Course-Level Sentiment Analysis")

    sentiment_by_course = filtered_df.groupby(['Course_Name', 'Sentiment']).size().reset_index(name='Count')

    fig_bar = px.bar(
        sentiment_by_course,
        x='Course_Name',
        y='Count',
        color='Sentiment',
        barmode='group',
        color_discrete_map={
            'Positive': '#2962FF',
            'Neutral': '#1E88E5',
            'Negative': '#0D47A1'
        }
    )

    fig_bar.update_layout(
        xaxis_title="Course Name",
        yaxis_title="Feedback Count",
        height=420,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#172B4D', family='Poppins', size=11),
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor='#E0E6ED'),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ============================================
    # FEEDBACK TABLE
    # ============================================
    st.markdown("## Detailed Feedback Explorer")

    sentiment_filter = st.multiselect(
        "Filter by Sentiment",
        options=['Positive', 'Negative', 'Neutral'],
        default=['Positive', 'Negative', 'Neutral']
    )

    st.markdown("")

    display_df = filtered_df[filtered_df['Sentiment'].isin(sentiment_filter)][
        ['Date', 'Course_Name', 'Feedback', 'Role', 'Sentiment', 'Polarity']
    ].sort_values('Date', ascending=False)

    display_df['Polarity'] = display_df['Polarity'].round(3)

    st.dataframe(display_df, use_container_width=True, height=400)

    st.markdown("<br>", unsafe_allow_html=True)

    # Download button
    col_d1, col_d2, col_d3 = st.columns([1, 1, 1])
    with col_d2:
        csv = display_df.to_csv(index=False)
        st.download_button(
            label="Export Data to CSV",
            data=csv,
            file_name="voice_of_learner_export.csv",
            mime="text/csv",
            use_container_width=True
        )

except FileNotFoundError:
    st.error("❌ Error: feedback_data.csv not found.")
except Exception as e:
    st.error(f"❌ An error occurred: {str(e)}")

# Footer
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
    <div style='text-align: center; color: #8993A4; padding: 2rem 0; border-top: 1px solid #E0E6ED;'>
        <p style='margin: 0; font-weight: 600; color: #172B4D;'>Voice of the Learner Analytics Platform</p>
        <p style='margin: 0.3rem 0 0 0; font-size: 0.85rem;'>Powered by Streamlit • TextBlob • AI Insights</p>
    </div>
""", unsafe_allow_html=True)
