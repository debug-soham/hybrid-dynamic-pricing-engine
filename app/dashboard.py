import streamlit as st
import requests
import plotly.graph_objects as go
import pandas as pd

# 1. Config and Aesthetics Setup
st.set_page_config(
    page_title="Hybrid Dynamic Pricing & Valuation Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium CSS styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Outfit:wght@500;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .main-title {
        font-family: 'Outfit', sans-serif;
        font-weight: 800;
        font-size: 2.5rem;
        color: #ffffff;
        margin-bottom: 0.2rem;
        margin-top: -1rem;
    }

    .subtitle {
        color: #7f8c8d;
        font-size: 1.05rem;
        margin-bottom: 1.8rem;
    }

    .metric-card {
        background: rgba(255, 255, 255, 0.95);
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);
        margin-bottom: 1.5rem;
    }

    .price-label {
        font-size: 0.95rem;
        font-weight: 600;
        color: #7f8c8d;
        text-transform: uppercase;
        letter-spacing: 0.1em;
    }

    .price-value {
        font-size: 3rem;
        font-weight: 800;
        color: #2c3e50;
        margin-top: 0.3rem;
    }

    .section-header {
        font-family: 'Outfit', sans-serif;
        font-size: 1.4rem;
        font-weight: 700;
        color: #ffffff;
        margin-top: 1rem;
        margin-bottom: 1rem;
        border-left: 4px solid #3a7bd5;
        padding-left: 0.6rem;
    }
</style>
""", unsafe_allow_html=True)

# 2. Main Title Layout
st.markdown('<div class="main-title">Hybrid Dynamic Pricing & Valuation Engine</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">A multimodal valuation pipeline combining tabular properties and text NLP features using LightGBM and SHAP</div>', unsafe_allow_html=True)

# API endpoint URL
API_URL = "http://127.0.0.1:8000"

# 3. Sidebar Input Form (Tabular Specs)
st.sidebar.markdown("### isting Specifications")

sqft = st.sidebar.slider("Square Footage (sqft)", min_value=500, max_value=5000, value=1500, step=50)
bedrooms = st.sidebar.selectbox("Bedrooms", options=[1, 2, 3, 4, 5], index=2)
bathrooms = st.sidebar.selectbox("Bathrooms", options=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0], index=2)
condition_rating = st.sidebar.slider("Condition Rating (1-5)", min_value=1, max_value=5, value=4)
neighborhood_tier = st.sidebar.selectbox("Neighborhood Tier", options=["Urban", "Suburban", "Rural"], index=1)

# 4. Main Panel Layout
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown('<div class="section-header">Listing Copy & Reviews</div>', unsafe_allow_html=True)

    # Description Text Input
    description = st.text_area(
        "Listing Description",
        value="Stunning luxury home with panoramic city views and premium finishes.",
        height=120,
        placeholder="Enter listing description highlighting key features...",
        help="The description text is processed via TF-IDF and scanned for pricing modifier keywords."
    )

    # Review Snippet Input
    review_snippet = st.text_area(
        "User/Inspector Review Snippet",
        value="Beautiful, clean, and spacious property. Highly recommended!",
        height=80,
        placeholder="Enter inspector/customer review notes...",
        help="Review sentiment is processed using VADER sentiment analysis to calculate price shifts."
    )

    # Execution Button
    predict_btn = st.button("Evaluate Valuation & Explain", use_container_width=True)

# Helper function to query the API
def call_api_explain(payload):
    try:
        response = requests.post(f"{API_URL}/explain", json=payload)
        if response.status_code == 200:
            return response.json(), None
        else:
            return None, f"API Error: {response.json().get('detail', 'Unknown error')}"
    except requests.exceptions.ConnectionError:
        return None, "Unable to connect to the backend FastAPI server. Please make sure the API is running at http://127.0.0.1:8000."

# 5. Prediction Execution & Outputs Display
with col2:
    st.markdown('<div class="section-header"> Valuation & Explanations</div>', unsafe_allow_html=True)

    payload = {
        "sqft": sqft,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "condition_rating": condition_rating,
        "neighborhood_tier": neighborhood_tier,
        "description": description,
        "review_snippet": review_snippet
    }

    # If the user clicks prediction, or by default we show a placeholder message
    if predict_btn:
        with st.spinner("Analyzing listing details..."):
            data, error = call_api_explain(payload)

            if error:
                st.error(error)
                st.info("Run `uvicorn api.main:app --reload` to start the backend service.")
            else:
                price = data.get("predicted_price")
                shap_list = data.get("shap_explanation", [])
                opt = data.get("keyword_optimization", {})

                # Dynamic valuation card
                st.markdown(f"""
                <div class="metric-card">
                    <div class="price-label">Estimated Fair Value</div>
                    <div class="price-value">${price:,.2f}</div>
                </div>
                """, unsafe_allow_html=True)

                # Expandable optimization tip card
                with st.expander("Description Keyword Optimizer", expanded=True):
                    for tip in opt.get("tips", []):
                        if "Warning" in tip:
                            st.warning(tip)
                        elif "Consider" in tip:
                            st.info(tip)
                        else:
                            st.success(tip)

                # SHAP visualization
                st.markdown("### Pricing Driver Contributions")

                # Process SHAP data for plotly
                df_shap = pd.DataFrame(shap_list)
                # Keep significant contributors (absolute SHAP > 100) or top 10
                df_shap['abs_val'] = df_shap['shap_value'].abs()
                df_shap = df_shap.sort_values(by='abs_val', ascending=True).tail(10)

                if not df_shap.empty:
                    # Color codes: Green for positive contribution, Red for negative
                    colors = ['#2ecc71' if x >= 0 else '#e74c3c' for x in df_shap['shap_value']]

                    fig = go.Figure(go.Bar(
                        x=df_shap['shap_value'],
                        y=df_shap['feature'],
                        orientation='h',
                        marker_color=colors,
                        hovertemplate='Contribution: $%{x:,.2f}<extra></extra>'
                    ))

                    fig.update_layout(
                        title=dict(
                            text="Feature impact on price relative to baseline",
                            font=dict(size=12, family="Inter")
                        ),
                        margin=dict(l=10, r=10, t=30, b=10),
                        xaxis=dict(
                            title="Valuation Impact ($)",
                            gridcolor="#f0f2f6",
                            zerolinecolor="#7f8c8d"
                        ),
                        yaxis=dict(
                            showgrid=False
                        ),
                        plot_bgcolor='white',
                        paper_bgcolor='white',
                        height=350
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.write("No significant drivers detected.")
    else:
        # Default state details
        st.info("Set the properties in the sidebar and enter your listing description/reviews, then click **Evaluate Valuation & Explain**.")
