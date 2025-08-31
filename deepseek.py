import streamlit as st
import pandas as pd
import plotly.express as px
from datetime import datetime
import json
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Page config
st.set_page_config(page_title="PDQ Analytics Dashboard", layout="wide")

# Initialize DeepSeek R1 model
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/deepseek-coder-1.3b-base")
    model = AutoModelForCausalLM.from_pretrained("deepseek-ai/deepseek-coder-1.3b-base")
    return tokenizer, model

tokenizer, model = load_model()

# Sidebar
st.sidebar.title("PDQ Dashboard")
analysis_type = st.sidebar.selectbox(
    "Select Analysis Type",
    ["Customer Segmentation", "A/B Testing", "Delivery Analytics", "Revenue Insights"]
)

# Sample data generator
def generate_sample_data():
    dates = pd.date_range(start='2024-01-01', end='2024-01-31', freq='D')
    data = {
        'date': dates,
        'segment': ['High Value', 'New', 'Regular', 'Churning'] * (len(dates) // 4),
        'conversion_rate': [round(0.1 + 0.05 * i, 2) for i in range(len(dates))],
        'revenue': [1000 + i * 100 for i in range(len(dates))],
        'cart_abandonment': [0.3 - 0.01 * i for i in range(len(dates))]
    }
    return pd.DataFrame(data)

# DeepSeek R1 Analysis Function
def analyze_with_deepseek(prompt, data_summary):
    input_text = f"""Analyze the following e-commerce data and provide insights:
    {data_summary}
    
    Prompt: {prompt}
    """
    inputs = tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True)
    
    with torch.no_grad():
        outputs = model.generate(
            inputs["input_ids"],
            max_length=200,
            num_return_sequences=1,
            temperature=0.7
        )
    
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# Main content
st.title("PDQ Analytics Dashboard")

if analysis_type == "Customer Segmentation":
    st.header("Customer Segmentation Analysis")
    
    df = generate_sample_data()
    
    # Segment distribution
    fig_segments = px.pie(df, names='segment', title='Customer Segment Distribution')
    st.plotly_chart(fig_segments)
    
    # Conversion rates by segment
    segment_conv = df.groupby('segment')['conversion_rate'].mean().reset_index()
    fig_conv = px.bar(segment_conv, x='segment', y='conversion_rate',
                     title='Conversion Rate by Segment')
    st.plotly_chart(fig_conv)
    
    # DeepSeek Analysis
    if st.button("Generate Segment Insights"):
        data_summary = df.describe().to_string()
        insights = analyze_with_deepseek(
            "What are the key patterns in customer segmentation?",
            data_summary
        )
        st.write("### AI-Generated Insights")
        st.write(insights)

elif analysis_type == "A/B Testing":
    st.header("A/B Testing Results")
    
    # Sample A/B test data
    test_data = pd.DataFrame({
        'variant': ['A', 'B'],
        'conversion_rate': [0.15, 0.18],
        'revenue_per_user': [45, 52]
    })
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_conv = px.bar(test_data, x='variant', y='conversion_rate',
                         title='Conversion Rate by Variant')
        st.plotly_chart(fig_conv)
    
    with col2:
        fig_rev = px.bar(test_data, x='variant', y='revenue_per_user',
                        title='Revenue per User by Variant')
        st.plotly_chart(fig_rev)

elif analysis_type == "Delivery Analytics":
    st.header("Delivery Performance Analytics")
    
    df = generate_sample_data()
    
    # Delivery time distribution
    delivery_times = pd.DataFrame({
        'delivery_method': ['Standard', 'Express', 'Same Day'],
        'avg_delivery_time': [72, 24, 4],
        'customer_satisfaction': [0.75, 0.85, 0.95]
    })
    
    fig_delivery = px.scatter(delivery_times, x='avg_delivery_time',
                            y='customer_satisfaction', size=[20, 15, 10],
                            text='delivery_method',
                            title='Delivery Performance Matrix')
    st.plotly_chart(fig_delivery)

else:  # Revenue Insights
    st.header("Revenue Analytics")
    
    df = generate_sample_data()
    
    # Revenue trend
    fig_revenue = px.line(df, x='date', y='revenue',
                         title='Daily Revenue Trend')
    st.plotly_chart(fig_revenue)
    
    # Cart abandonment correlation
    fig_abandon = px.scatter(df, x='cart_abandonment', y='revenue',
                           title='Revenue vs Cart Abandonment Rate')
    st.plotly_chart(fig_abandon)
    
    # Key metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Revenue", f"${df['revenue'].sum():,.2f}")
    with col2:
        st.metric("Avg Daily Revenue", f"${df['revenue'].mean():,.2f}")
    with col3:
        st.metric("Revenue Growth", f"{((df['revenue'].iloc[-1] / df['revenue'].iloc[0] - 1) * 100):.1f}%")

# Requirements.txt content to be saved separately:
"""
streamlit
pandas
plotly
torch
transformers
"""