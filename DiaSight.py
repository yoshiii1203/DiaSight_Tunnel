import os
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st
from typing import Dict, List, Tuple, Union
from io import BytesIO
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image as RLImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
import pickle
import requests
from huggingface_hub import hf_hub_download
import urllib.parse


# -------------------------------
# 1) DiabetesRiskPredictor class
# -------------------------------
class DiabetesRiskPredictor:
    """
    Unified model wrapper for deployment with Streamlit/FastAPI
    Handles all preprocessing, feature engineering, and prediction steps
    """
    def __init__(self):
        self.model = None
        self.model_type = None
        self.tau0 = None
        self.tau1 = None
        self.temperature = 1.0
        self.selected_features = None
        self.feature_stats = None
        self.scaler = None
        self.label_encoders = None
        self.is_ensemble = False
        self.catboost_model = None
        self.elasticnet_model = None
        self.weight_catboost = None
        self.weight_elasticnet = None
        self.temperature_catboost = 1.0
        self.temperature_elasticnet = 1.0


    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute interaction features in backend"""
        df = df.copy()
        if 'age' in df.columns and 'hb1ac' in df.columns:
            df['age_hba1c_interaction'] = df['age'] * df['hb1ac']
        elif 'age' in df.columns and 'hba1c' in df.columns:
            df['age_hba1c_interaction'] = df['age'] * df['hba1c']
        if 'duration' in df.columns and 'egfr' in df.columns:
            df['duration_egfr_ratio'] = df['duration'] / (df['egfr'] + 1e-6)
        if 'ldl' in df.columns and 'hdl' in df.columns:
            df['ldl_hdl_ratio'] = df['ldl'] / (df['hdl'] + 1e-6)
        df = df.replace([np.inf, -np.inf], np.nan)
        return df


    def _apply_temperature_scaling(self, probs: np.ndarray, temperature: float) -> np.ndarray:
        if temperature == 1.0:
            return probs
        try:
            logits = np.log(probs + 1e-15)
            calibrated_logits = logits / temperature
            exp_logits = np.exp(calibrated_logits - np.max(calibrated_logits, axis=1, keepdims=True))
            calibrated_probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            return calibrated_probs
        except:
            return probs


    def _apply_thresholds(self, probs: np.ndarray) -> np.ndarray:
        p0, p1, p2 = probs.T
        preds = np.where(p0 > self.tau0, 0, np.where(p1 > self.tau1, 1, 2))
        return preds


    def _preprocess_input(self, X: pd.DataFrame) -> pd.DataFrame:
        X_processed = X.copy()
        if self.scaler is not None:
            try:
                if hasattr(self.scaler, 'feature_names_in_'):
                    scale_features = [f for f in self.scaler.feature_names_in_ if f in X_processed.columns]
                else:
                    scale_features = self.selected_features if self.selected_features else X_processed.columns
                if scale_features:
                    X_processed[scale_features] = self.scaler.transform(X_processed[scale_features])
            except Exception as e:
                print(f"Warning: Scaling failed, using unscaled data: {e}")
        if self.label_encoders is not None:
            for feature, encoder in self.label_encoders.items():
                if feature in X_processed.columns:
                    try:
                        X_processed[feature] = encoder.transform(X_processed[feature])
                    except Exception as e:
                        print(f"Warning: Label encoding failed for {feature}: {e}")
        return X_processed


    def predict_proba(self, X: Union[pd.DataFrame, dict]) -> np.ndarray:
        if isinstance(X, dict):
            X = pd.DataFrame([X])
        elif isinstance(X, pd.Series):
            X = X.to_frame().T
        if not isinstance(X, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame, Series, or dictionary")
        X_processed = self._engineer_features(X)


        if self.selected_features:
            missing_features = set(self.selected_features) - set(X_processed.columns)
            if missing_features:
                for feat in missing_features:
                    if self.feature_stats and feat in self.feature_stats.get('means', {}):
                        X_processed[feat] = self.feature_stats['means'][feat]
                    else:
                        X_processed[feat] = 0
            X_processed = X_processed[self.selected_features]


        if self.feature_stats:
            for col in X_processed.columns:
                if col in self.feature_stats.get('means', {}):
                    X_processed[col] = X_processed[col].fillna(self.feature_stats['means'][col])
        X_processed = X_processed.fillna(0)
        X_processed = self._preprocess_input(X_processed)


        if self.is_ensemble:
            catboost_probs = self.catboost_model.predict_proba(X_processed)
            elasticnet_probs = self.elasticnet_model.predict_proba(X_processed)
            catboost_probs = self._apply_temperature_scaling(catboost_probs, self.temperature_catboost)
            elasticnet_probs = self._apply_temperature_scaling(elasticnet_probs, self.temperature_elasticnet)
            probs = self.weight_catboost * catboost_probs + self.weight_elasticnet * elasticnet_probs
        else:
            probs = self.model.predict_proba(X_processed)
            probs = self._apply_temperature_scaling(probs, self.temperature)
        return probs


    def predict(self, X: Union[pd.DataFrame, dict]) -> np.ndarray:
        probs = self.predict_proba(X)
        return self._apply_thresholds(probs)


    def predict_with_confidence(self, X: Union[pd.DataFrame, dict]) -> Dict:
        probs = self.predict_proba(X)
        preds = self._apply_thresholds(probs)
        results = {
            'predictions': preds,
            'probabilities': probs,
            'confidence': np.max(probs, axis=1),
            'risk_scores': probs[:, 2] * 100,
            'class_names': ['No DR', 'Mild DR', 'Severe DR']
        }
        return results


    def get_feature_importance(self) -> Dict:
        if self.model_type == "CatBoost" and hasattr(self.model, 'get_feature_importance'):
            importance = self.model.get_feature_importance()
            return dict(zip(self.selected_features, importance))
        elif hasattr(self.model, 'feature_importances_'):
            return dict(zip(self.selected_features, self.model.feature_importances_))
        else:
            return {}


# -------------------------------
# 2) Configuration and Constants
# -------------------------------
class ClinicalConfig:
    FEATURE_DESCRIPTIONS = {
        'age': 'Patient age in years',
        'hb1ac': 'Glycated hemoglobin (HbA1c) - measures average blood glucose over 2-3 months (%)',
        'hba1c': 'Glycated hemoglobin (HbA1c) - measures average blood glucose over 2-3 months (%)',
        'duration': 'Duration of diabetes in years',
        'egfr': 'Estimated Glomerular Filtration Rate - kidney function indicator (mL/min/1.73m²)',
        'ldl': 'Low-density lipoprotein cholesterol (bad cholesterol) (mmol/L)',
        'hdl': 'High-density lipoprotein cholesterol (good cholesterol) (mmol/L)',
        'chol': 'Total cholesterol level (mmol/L)',
        'sbp': 'Systolic blood pressure (top number) (mmHg)',
        'dbp': 'Diastolic blood pressure (bottom number) (mmHg)',
        'hbp': 'History of high blood pressure (1=Yes, 2=No)',
        'sex': 'Patient sex (1=Male, 2=Female)',
        'uric': 'Uric acid level (µmol/L)',
        'bun': 'Blood urea nitrogen (mg/dL)',
        'urea': 'Urea level (mg/dL)',
        'trig': 'Triglycerides (mmol/L)',
        'ucr': 'Urine creatinine (mg/dL)',
        'alt': 'Alanine aminotransferase (U/L)',
        'ast': 'Aspartate aminotransferase (U/L)'
    }


    NORMAL_RANGES = {
        'age': (14, 100), 'hb1ac': (5.2, 18.3), 'hba1c': (5.2, 18.3),
        'duration': (1, 59), 'egfr': (7.24, 375), 'ldl': (1.01, 7.03),
        'hdl': (0.38, 3.43), 'chol': (1.36, 13.7), 'sbp': (80, 219),
        'dbp': (50, 127), 'uric': (0.32, 731), 'bun': (2.06, 353),
        'urea': (1.2, 528), 'trig': (0.44, 85), 'ucr': (0.84, 123),
        'alt': (1, 439), 'ast': (2, 359), 'sex': (1, 2), 'hbp': (1, 2)
    }


    RISK_THRESHOLDS = {'low': 30, 'moderate': 70, 'high': 90}


# -------------------------------
# 3) Load Model from HuggingFace
# -------------------------------
@st.cache_resource
def load_model_from_huggingface():
    """Load DiaSight model from HuggingFace"""
    try:
        model_path = hf_hub_download(
            repo_id="kateikyoushi/DiaSight_Model_Architecture",
            filename="DiaSight_Model.pkl"
        )
        predictor = joblib.load(model_path)
        return predictor
    except Exception as e:
        st.error(f"Failed to load model from HuggingFace: {str(e)}")
        return None


# -------------------------------
# 4) Load YAKAP Clinics Data
# -------------------------------
@st.cache_data
def load_yakap_clinics():
    """Load YAKAP clinics data from CSV"""
    try:
        df = pd.read_csv("YAKAP_CLINICS.csv")
        return df
    except Exception as e:
        st.error(f"Failed to load YAKAP_CLINICS.csv: {str(e)}")
        return None


def generate_referral_email(clinic_data: dict, patient_data: dict, lab_results: dict, prediction_data: dict):
    """Generate mailto link with referral information"""
    email = clinic_data.get('Email Address', '')
    facility_name = clinic_data.get('Name of health facility', '')

    # Email subject
    subject = f"Patient Referral for Diabetic Retinopathy Screening - {patient_data.get('patient_id', 'N/A')}"

    # Email body
    pred_idx = int(prediction_data['predictions'][0])
    risk_score = float(prediction_data['risk_scores'][0])
    confidence = float(prediction_data['confidence'][0])
    pred_label = prediction_data['class_names'][pred_idx]

    body = f"""Dear {clinic_data.get('Head of the facility', 'Sir/Madam')},

I am writing to refer a patient for Diabetic Retinopathy screening and evaluation.

PATIENT INFORMATION:
Patient ID: {patient_data.get('patient_id', 'N/A')}
Referral Date: {datetime.now().strftime('%Y-%m-%d')}

DIASIGHT RISK ASSESSMENT:
Risk Classification: {pred_label}
Severe DR Risk Score: {risk_score:.1f}%
Model Confidence: {confidence:.1%}

LABORATORY RESULTS:
"""

    # Add lab results
    for key, value in lab_results.items():
        if key in ClinicalConfig.FEATURE_DESCRIPTIONS:
            desc = ClinicalConfig.FEATURE_DESCRIPTIONS[key]
            formatted_value = f"{value:.2f}" if isinstance(value, float) else str(value)
            body += f"{key.upper()}: {formatted_value} - {desc}\n"

    body += f"""

REASON FOR REFERRAL:
This patient has been assessed using DiaSight, an AI-powered risk stratification tool for Diabetic Retinopathy. Based on routine laboratory results, the patient has been identified as requiring further evaluation.

We kindly request:
1. Comprehensive diabetic eye examination
2. Ophthalmologist consultation for definitive diagnosis
3. Appropriate management and follow-up recommendations

FACILITY INFORMATION:
Referring via DiaSight to: {facility_name}
Address: {clinic_data.get('Street Address', '')}, {clinic_data.get('Municipality', '')}

Please advise on the next steps for this patient's care.

Thank you for your attention to this referral.

Best regards,
DiaSight Risk Assessment System

---
This is an automated referral generated by DiaSight.
For questions, please contact the referring physician.
"""

    # URL encode the email components
    subject_encoded = urllib.parse.quote(subject)
    body_encoded = urllib.parse.quote(body)

    mailto_link = f"mailto:{email}?subject={subject_encoded}&body={body_encoded}"

    return {'link': mailto_link, 'subject': subject, 'body': body}


# -------------------------------
# 5) PDF Export Function
# -------------------------------
def generate_pdf_report(patient_data: dict, result: dict, inputs: dict, 
                       recommendations: list, timestamp: datetime) -> BytesIO:
    """Generate PDF lab report"""
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    story = []
    styles = getSampleStyleSheet()


    # Title
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#1f77b4'),
        spaceAfter=30,
        alignment=TA_CENTER
    )
    story.append(Paragraph("DiaSight Laboratory Report", title_style))
    story.append(Spacer(1, 0.3*inch))


    # Report Info
    report_info = f"""
    <b>Report Date:</b> {timestamp.strftime('%Y-%m-%d %H:%M:%S')}<br/>
    <b>Patient ID:</b> {patient_data.get('patient_id', 'N/A')}<br/>
    """
    story.append(Paragraph(report_info, styles['Normal']))
    story.append(Spacer(1, 0.3*inch))


    # Results
    pred_idx = int(result['predictions'][0])
    risk_score = float(result['risk_scores'][0])
    confidence = float(result['confidence'][0])
    pred_label = result['class_names'][pred_idx]


    result_style = ParagraphStyle(
        'ResultStyle',
        parent=styles['Heading2'],
        fontSize=16,
        textColor=colors.HexColor('#d9534f') if pred_idx == 2 else colors.HexColor('#5cb85c'),
        spaceAfter=10
    )
    story.append(Paragraph(f"<b>Prediction:</b> {pred_label}", result_style))
    story.append(Paragraph(f"<b>Severe DR Risk:</b> {risk_score:.1f}%", styles['Normal']))
    story.append(Paragraph(f"<b>Confidence:</b> {confidence:.1%}", styles['Normal']))
    story.append(Spacer(1, 0.3*inch))


    # Patient Data
    story.append(Paragraph("<b>Patient Laboratory Values</b>", styles['Heading2']))
    data = [['Parameter', 'Value', 'Unit']]
    for key, value in inputs.items():
        if key in ClinicalConfig.FEATURE_DESCRIPTIONS:
            desc = ClinicalConfig.FEATURE_DESCRIPTIONS[key]
            unit = desc.split('(')[-1].replace(')', '') if '(' in desc else ''
            data.append([key.upper(), f"{value:.2f}" if isinstance(value, float) else str(value), unit])


    table = Table(data, colWidths=[2*inch, 1.5*inch, 2*inch])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    story.append(table)
    story.append(Spacer(1, 0.3*inch))


    # Recommendations
    story.append(Paragraph("<b>Clinical Recommendations</b>", styles['Heading2']))
    for rec in recommendations:
        story.append(Paragraph(f"• {rec}", styles['Normal']))
        story.append(Spacer(1, 0.1*inch))


    story.append(Spacer(1, 0.5*inch))
    story.append(Paragraph("<i>Report generated by DiaSight - AI-Powered Risk Stratification Tool</i>", 
                          styles['Italic']))


    doc.build(story)
    buffer.seek(0)
    return buffer


# -------------------------------
# 6) Utility Functions
# -------------------------------
def create_risk_gauge(probs: np.ndarray, pred_idx: int):
    """Create risk gauge visualization"""
    if pred_idx == 0:
        risk_text = "Low Risk"
    elif pred_idx == 1:
        risk_text = "Moderate Risk"
    else:
        risk_text = "High Risk"

    value = probs[pred_idx] * 100

    fig = go.Figure()
    fig.add_trace(go.Indicator(
        mode = "gauge+number",
        value = value,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': risk_text},
        gauge = {
            'axis': {'range': [None, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 30], 'color': "lightgreen"},
                {'range': [30, 70], 'color': "yellow"},
                {'range': [70, 100], 'color': "red"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    fig.update_layout(height=350)
    return fig


def create_probability_bars(class_names: List[str], probabilities: np.ndarray):
    """Create probability distribution bars"""
    colors_list = ['green', 'orange', 'red']
    fig = go.Figure(data=[
        go.Bar(
            x=class_names,
            y=probabilities,
            marker_color=colors_list,
            text=[f'{p:.1%}' for p in probabilities],
            textposition='auto',
        )
    ])
    fig.update_layout(
        title="Class Probabilities",
        yaxis_title="Probability",
        yaxis=dict(range=[0, 1]),
        height=400
    )
    return fig


def generate_clinical_recommendations(prediction: int, risk_score: float, inputs: dict):
    """Generate clinical recommendations"""
    recommendations = []


    if prediction == 2:
        recommendations.extend([
            "🚨 URGENT: Refer to ophthalmologist immediately",
            "📋 Consider comprehensive diabetic eye exam within 1-2 weeks",
            "💊 Optimize glycemic control (target HbA1c <7%)",
            "🩺 Monitor blood pressure closely (target <140/90 mmHg)"
        ])
    elif prediction == 1:
        recommendations.extend([
            "👁️ Schedule ophthalmologist consultation within 3-6 months",
            "📊 Monitor HbA1c quarterly, target <7%",
            "🔄 Annual comprehensive eye exam recommended",
            "💪 Encourage lifestyle modifications"
        ])
    else:
        recommendations.extend([
            "✅ Continue current diabetes management",
            "👁️ Annual eye screening sufficient",
            "🎯 Maintain current glycemic control",
            "🏃‍♂️ Continue healthy lifestyle habits"
        ])


    hba1c_val = inputs.get('hb1ac') or inputs.get('hba1c')
    if hba1c_val and hba1c_val > 8.0:
        recommendations.append("⚠️ HbA1c elevated: Consider medication adjustment")


    if 'sbp' in inputs and inputs['sbp'] > 140:
        recommendations.append("⚠️ Blood pressure elevated: Review antihypertensive therapy")


    if 'ldl' in inputs and inputs['ldl'] > 4.1:
        recommendations.append("💊 Consider statin therapy for LDL >4.1 mmol/L")


    return recommendations


# -------------------------------
# 7) Main Application
# -------------------------------
def main():
    st.set_page_config(
        page_title="DiaSight - AI-Powered DR Risk Stratification",
        page_icon="👁️",
        layout="wide",
        initial_sidebar_state="expanded"
    )


    # Logo placeholder
    logo_col1, logo_col2, logo_col3 = st.columns([1, 2, 1])
    with logo_col2:
        # Try to load logo if available, otherwise show placeholder
        try:
            st.image("DiaSight_Logo_Vector.svg", use_container_width=True)
        except:
            st.info("📌 Logo Placeholder (1920 x 589 px) - Upload DiaSight_Logo_Vector.svg")    


    # Title
    st.markdown("<h1 style='text-align: left;'>Lab Results 🧪</h1>", unsafe_allow_html=True)


    # Initialize session state
    if 'current_inputs' not in st.session_state:
        st.session_state.current_inputs = {}
    if 'last_prediction' not in st.session_state:
        st.session_state.last_prediction = None

    # Load model
    predictor = load_model_from_huggingface()
    if predictor is None:
        st.error("Failed to load model.")
        return

    confidence_threshold = 0.7


    # Get features
    selected_features = predictor.selected_features or [
        "age", "hb1ac", "duration", "egfr", "ldl", "hdl", 
        "chol", "sbp", "dbp", "hbp", "sex"
    ]
    class_names = ['No DR', 'Mild DR', 'Severe DR']
    feature_stats = predictor.feature_stats or {}


    # Create tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🏥 Patient Assessment", 
        "💡 Clinical Recommendations", 
        "📈 Detailed Analysis", 
        "ℹ️ About Diabetic Retinopathy",
        "🚀 About the Startup"
    ])


    with tab1:
        st.header("Patient Assessment")


        col_left, col_right = st.columns([1.2, 1])


        with col_left:
            st.subheader("Patient Information")


            inputs = {}


            # Demographics
            st.markdown("##### Demographics")
            col1, col2 = st.columns(2)
            with col1:
                if 'age' in selected_features:
                    default_age = feature_stats.get('means', {}).get('age', 60.0)
                    inputs['age'] = st.number_input(
                        "Age (years)", min_value=14, max_value=100,
                        value=int(max(14, min(100, default_age))),
                        help=ClinicalConfig.FEATURE_DESCRIPTIONS.get('age', '')
                    )
            with col2:
                if 'sex' in selected_features:
                    inputs['sex'] = st.selectbox(
                        "Sex", options=[1, 2],
                        format_func=lambda x: "Male" if x == 1 else "Female",
                        help=ClinicalConfig.FEATURE_DESCRIPTIONS.get('sex', '')
                    )


            # Diabetes Parameters
            st.markdown("##### Diabetes Parameters")
            col1, col2 = st.columns(2)
            with col1:
                hba1c_key = 'hb1ac' if 'hb1ac' in selected_features else 'hba1c'
                if hba1c_key in selected_features:
                    default_hba1c = feature_stats.get('means', {}).get(hba1c_key, 7.0)
                    inputs[hba1c_key] = st.number_input(
                        "HbA1c (%)", min_value=5.2, max_value=18.3,
                        value=float(max(5.2, min(18.3, default_hba1c))), step=0.1,
                        help=ClinicalConfig.FEATURE_DESCRIPTIONS.get(hba1c_key, '')
                    )
            with col2:
                if 'duration' in selected_features:
                    default_duration = feature_stats.get('means', {}).get('duration', 10.0)
                    inputs['duration'] = st.number_input(
                        "Diabetes Duration (years)", min_value=1, max_value=59,
                        value=int(max(1, min(59, default_duration))),
                        help=ClinicalConfig.FEATURE_DESCRIPTIONS.get('duration', '')
                    )


            # Vital Signs
            st.markdown("##### Vital Signs")
            col1, col2, col3 = st.columns(3)
            with col1:
                if 'sbp' in selected_features:
                    default_sbp = feature_stats.get('means', {}).get('sbp', 130.0)
                    inputs['sbp'] = st.number_input(
                        "SBP (mmHg)", min_value=80, max_value=219,
                        value=int(max(80, min(219, default_sbp))),
                        help=ClinicalConfig.FEATURE_DESCRIPTIONS.get('sbp', '')
                    )
            with col2:
                if 'dbp' in selected_features:
                    default_dbp = feature_stats.get('means', {}).get('dbp', 80.0)
                    inputs['dbp'] = st.number_input(
                        "DBP (mmHg)", min_value=50, max_value=127,
                        value=int(max(50, min(127, default_dbp))),
                        help=ClinicalConfig.FEATURE_DESCRIPTIONS.get('dbp', '')
                    )
            with col3:
                if 'hbp' in selected_features:
                    inputs['hbp'] = st.selectbox(
                        "Hypertension History", options=[1, 2],
                        format_func=lambda x: "Yes" if x == 1 else "No",
                        help=ClinicalConfig.FEATURE_DESCRIPTIONS.get('hbp', '')
                    )


            # Laboratory Values - Lipid Panel
            st.markdown("##### Lipid Panel")
            col1, col2 = st.columns(2)
            with col1:
                if 'chol' in selected_features:
                    default_val = feature_stats.get('means', {}).get('chol', 4.5)
                    inputs['chol'] = st.number_input(
                        "Total Cholesterol (mmol/L)", min_value=1.36, max_value=13.7,
                        value=float(max(1.36, min(13.7, default_val))), step=0.1,
                        help=ClinicalConfig.FEATURE_DESCRIPTIONS.get('chol', '')
                    )
                if 'ldl' in selected_features:
                    default_val = feature_stats.get('means', {}).get('ldl', 2.5)
                    inputs['ldl'] = st.number_input(
                        "LDL (mmol/L)", min_value=1.01, max_value=7.03,
                        value=float(max(1.01, min(7.03, default_val))), step=0.1,
                        help=ClinicalConfig.FEATURE_DESCRIPTIONS.get('ldl', '')
                    )
            with col2:
                if 'hdl' in selected_features:
                    default_val = feature_stats.get('means', {}).get('hdl', 1.3)
                    inputs['hdl'] = st.number_input(
                        "HDL (mmol/L)", min_value=0.38, max_value=3.43,
                        value=float(max(0.38, min(3.43, default_val))), step=0.1,
                        help=ClinicalConfig.FEATURE_DESCRIPTIONS.get('hdl', '')
                    )
                if 'trig' in selected_features:
                    default_val = feature_stats.get('means', {}).get('trig', 1.2)
                    inputs['trig'] = st.number_input(
                        "Triglycerides (mmol/L)", min_value=0.44, max_value=85.0,
                        value=float(max(0.44, min(85.0, default_val))), step=0.1,
                        help=ClinicalConfig.FEATURE_DESCRIPTIONS.get('trig', '')
                    )


            # Kidney Function
            st.markdown("##### Kidney Function")
            col1, col2 = st.columns(2)
            with col1:
                if 'egfr' in selected_features:
                    default_val = feature_stats.get('means', {}).get('egfr', 90.0)
                    inputs['egfr'] = st.number_input(
                        "eGFR (mL/min/1.73m²)", min_value=7.24, max_value=375.0,
                        value=float(max(7.24, min(375.0, default_val))), step=1.0,
                        help=ClinicalConfig.FEATURE_DESCRIPTIONS.get('egfr', '')
                    )
                if 'bun' in selected_features:
                    default_val = feature_stats.get('means', {}).get('bun', 15.0)
                    inputs['bun'] = st.number_input(
                        "BUN (mg/dL)", min_value=2.06, max_value=353.0,
                        value=float(max(2.06, min(353.0, default_val))), step=1.0,
                        help=ClinicalConfig.FEATURE_DESCRIPTIONS.get('bun', '')
                    )
            with col2:
                if 'urea' in selected_features:
                    default_val = feature_stats.get('means', {}).get('urea', 15.0)
                    inputs['urea'] = st.number_input(
                        "Urea (mg/dL)", min_value=1.2, max_value=528.0,
                        value=float(max(1.2, min(528.0, default_val))), step=1.0,
                        help=ClinicalConfig.FEATURE_DESCRIPTIONS.get('urea', '')
                    )
                if 'ucr' in selected_features:
                    default_val = feature_stats.get('means', {}).get('ucr', 1.0)
                    inputs['ucr'] = st.number_input(
                        "Urine Creatinine (mg/dL)", min_value=0.84, max_value=123.0,
                        value=float(max(0.84, min(123.0, default_val))), step=0.1,
                        help=ClinicalConfig.FEATURE_DESCRIPTIONS.get('ucr', '')
                    )


            # Other Labs
            st.markdown("##### Other Laboratory Values")
            col1, col2, col3 = st.columns(3)
            with col1:
                if 'uric' in selected_features:
                    default_val = feature_stats.get('means', {}).get('uric', 300.0)
                    inputs['uric'] = st.number_input(
                        "Uric Acid (µmol/L)", min_value=0.32, max_value=731.0,
                        value=float(max(0.32, min(731.0, default_val))), step=1.0,
                        help=ClinicalConfig.FEATURE_DESCRIPTIONS.get('uric', '')
                    )
            with col2:
                if 'alt' in selected_features:
                    default_val = feature_stats.get('means', {}).get('alt', 25.0)
                    inputs['alt'] = st.number_input(
                        "ALT (U/L)", min_value=1.0, max_value=439.0,
                        value=float(max(1.0, min(439.0, default_val))), step=1.0,
                        help=ClinicalConfig.FEATURE_DESCRIPTIONS.get('alt', '')
                    )
            with col3:
                if 'ast' in selected_features:
                    default_val = feature_stats.get('means', {}).get('ast', 25.0)
                    inputs['ast'] = st.number_input(
                        "AST (U/L)", min_value=2.0, max_value=359.0,
                        value=float(max(2.0, min(359.0, default_val))), step=1.0,
                        help=ClinicalConfig.FEATURE_DESCRIPTIONS.get('ast', '')
                    )


            st.session_state.current_inputs = inputs


            st.markdown("---")
            if st.button("🔍 Analyze Risk", type="primary", use_container_width=True):
                with st.spinner("Analyzing patient data..."):
                    try:
                        result = predictor.predict_with_confidence(inputs)
                        st.session_state.last_prediction = {
                            'result': result,
                            'inputs': inputs.copy(),
                            'predictor': predictor,
                            'class_names': class_names,
                            'feature_stats': feature_stats,
                            'timestamp': datetime.now()
                        }
                        st.rerun()
                    except Exception as e:
                        st.error(f"Prediction failed: {str(e)}")


        with col_right:
            st.subheader("Risk Assessment Results")


            if st.session_state.last_prediction is None:
                st.info("👈 Enter patient information and click 'Analyze Risk' to see results")
            else:
                pred_data = st.session_state.last_prediction
                result = pred_data['result']


                pred_idx = int(result['predictions'][0])
                probs = result['probabilities'][0]
                confidence = float(result['confidence'][0])
                risk_score = float(result['risk_scores'][0])
                pred_label = class_names[pred_idx]


                if pred_idx == 0:
                    st.success(f"✅ **Low Risk - {pred_label}**")
                elif pred_idx == 1:
                    st.warning(f"⚠️ **Moderate Risk - {pred_label}**")
                else:
                    st.error(f"🚨 **High Risk - {pred_label}**")


                st.plotly_chart(create_risk_gauge(probs, pred_idx), use_container_width=True)
                st.plotly_chart(create_probability_bars(class_names, probs), use_container_width=True)


    with tab2:
        st.header("Clinical Recommendations & Referrals")


        if st.session_state.last_prediction is None:
            st.info("Please complete patient assessment first.")
        else:
            pred_data = st.session_state.last_prediction
            result = pred_data['result']
            inputs = pred_data['inputs']


            pred_idx = int(result['predictions'][0])
            risk_score = float(result['risk_scores'][0])


            recommendations = generate_clinical_recommendations(pred_idx, risk_score, inputs)


            st.subheader("📋 Recommended Actions")
            for rec in recommendations:
                st.markdown(f"• {rec}")

            st.markdown("---")

            # YAKAP Clinics Referral Section
            st.subheader("🏥 Find YAKAP Clinic for Referral")
            st.markdown("Search for nearby YAKAP-accredited clinics to refer this patient for diabetic retinopathy screening.")

            # Load YAKAP clinics data
            yakap_df = load_yakap_clinics()

            if yakap_df is not None:
                # Search filters
                col_search1, col_search2 = st.columns(2)

                with col_search1:
                    # Province selector with type-ahead
                    provinces = sorted(yakap_df['Province'].unique().tolist())
                    selected_province = st.selectbox(
                        "🗺️ Select Province",
                        options=[""] + provinces,
                        format_func=lambda x: "Select a province..." if x == "" else x,
                        key="province_select"
                    )

                with col_search2:
                    # Municipality selector (optional)
                    if selected_province:
                        municipalities = sorted(yakap_df[yakap_df['Province'] == selected_province]['Municipality'].unique().tolist())
                        selected_municipality = st.selectbox(
                            "🏘️ Select Municipality (Optional)",
                            options=[""] + municipalities,
                            format_func=lambda x: "All municipalities" if x == "" else x,
                            key="municipality_select"
                        )
                    else:
                        selected_municipality = ""
                        st.selectbox(
                            "🏘️ Select Municipality (Optional)",
                            options=[""],
                            format_func=lambda x: "Select province first",
                            disabled=True,
                            key="municipality_select_disabled"
                        )

                # Filter clinics based on selection
                if selected_province:
                    filtered_clinics = yakap_df[yakap_df['Province'] == selected_province]

                    if selected_municipality:
                        filtered_clinics = filtered_clinics[filtered_clinics['Municipality'] == selected_municipality]

                    st.markdown(f"**Found {len(filtered_clinics)} clinic(s)**")

                    if len(filtered_clinics) > 0:
                        st.markdown("---")

                        # Display each clinic as a card
                        for idx, clinic in filtered_clinics.iterrows():
                            # Create container for card
                            with st.container():
                                # Clinic name as header
                                st.markdown(f"### 🏥 {clinic['Name of health facility']}")

                                # Organize information in columns
                                info_col1, info_col2 = st.columns([2, 1])

                                with info_col1:
                                    st.markdown(f"""
                                    **📍 Address:**  
                                    {clinic['Street Address']}, {clinic['Municipality']}

                                    **👨‍⚕️ Head of Facility:**  
                                    {clinic['Head of the facility']}

                                    **📧 Email:**  
                                    {clinic['Email Address']}
                                    """)

                                with info_col2:
                                    st.markdown(f"""
                                    **🏛️ Sector:**  
                                    {clinic['Sector of health facility']}

                                    **📅 Accreditation Expiry:**  
                                    {clinic['Expiry Date']}

                                    **📞 Contact:**  
                                    {clinic['Telephone number']}
                                    """)

                                # Email referral button
                                patient_id = st.session_state.get('patient_id_for_referral', 'N/A')

                                clinic_data = {
                                    'Name of health facility': clinic['Name of health facility'],
                                    'Email Address': clinic['Email Address'],
                                    'Street Address': clinic['Street Address'],
                                    'Municipality': clinic['Municipality'],
                                    'Head of the facility': clinic['Head of the facility']
                                }

                                patient_data = {'patient_id': patient_id}

                                mailto_data = generate_referral_email(
                                    clinic_data, 
                                    patient_data, 
                                    inputs, 
                                    result
                                )

                                st.markdown(
                                    f'<a href="{mailto_data["link"]}" target="_blank">'
                                    f'<button style="background-color:#4CAF50;color:white;padding:10px 20px;'
                                    f'border:none;border-radius:5px;cursor:pointer;width:100%;">'
                                    f'📧 Email Referral to {clinic["Name of health facility"]}'
                                    f'</button></a>',
                                    unsafe_allow_html=True
                                )

                                with st.expander("📋 Copy Email Content (if button doesn't work)"):
                                    st.text_input("To:", value=clinic['Email Address'], key=f"email_to_{idx}")
                                    st.text_input("Subject:", value=mailto_data['subject'], key=f"email_subject_{idx}")
                                    st.text_area("Body:", value=mailto_data['body'], height=300, key=f"email_body_{idx}")

                                st.caption(f"💡 If the button doesn't work, use the expandable section above to copy the email content and send manually.")

                                st.markdown("---")
                    else:
                        st.info("No clinics found for the selected location. Try a different municipality or province.")
                else:
                    st.info("👆 Please select a province to search for YAKAP clinics.")
            else:
                st.warning("⚠️ Unable to load YAKAP clinics database. Please ensure YAKAP_CLINICS.csv is in the same directory.")

            # Patient ID input for referrals
            st.markdown("---")
            patient_id_ref = st.text_input(
                "Patient ID for Referral", 
                value=st.session_state.get('patient_id_for_referral', ''),
                key='patient_id_for_referral',
                help="Enter patient ID to include in referral emails"
            )


    with tab3:
        st.header("Detailed Analysis")


        if st.session_state.last_prediction is None:
            st.info("Please complete patient assessment first.")
        else:
            # Display SHAP Summary
            st.subheader("Feature Importance - SHAP Analysis")
            try:
                st.image("Shap Summary.svg", caption="SHAP Summary Plot", use_container_width=False, width=553)
            except:
                st.info("📊 SHAP Summary Placeholder (552.9923 x 706.2623 px) - Upload 'Shap Summary.svg'")


            st.markdown("---")
            st.subheader("Patient Laboratory Profile")


            pred_data = st.session_state.last_prediction
            inputs = pred_data['inputs']


            # Display input values as table
            data_rows = []
            for key, value in inputs.items():
                if key in ClinicalConfig.FEATURE_DESCRIPTIONS:
                    desc = ClinicalConfig.FEATURE_DESCRIPTIONS[key]
                    data_rows.append({
                        'Parameter': key.upper(),
                        'Value': f"{value:.2f}" if isinstance(value, float) else str(value),
                        'Description': desc
                    })


            df_display = pd.DataFrame(data_rows)
            st.dataframe(df_display, use_container_width=True, hide_index=True)


    with tab4:
        st.header("About Diabetic Retinopathy")


        st.markdown("""
        ### What is Diabetic Retinopathy?


        Diabetic Retinopathy (DR) is a serious complication of diabetes affecting the eyes. It occurs when high blood sugar 
        levels damage the blood vessels in the retina, potentially leading to vision loss and blindness.


        ### The Challenge in the Philippines


        - Over **4.7 million Filipino adults** have diabetes
        - Nearly **2.5 million cases** remain undiagnosed
        - More than **1.1 million Filipinos** may have DR
        - DR often has no early symptoms until damage is permanent


        ### Why DiaSight?


        Traditional DR screening requires expensive retinal imaging equipment that is often unavailable in rural and 
        underserved areas. DiaSight addresses this gap by using routine laboratory tests that are already part of 
        standard diabetes care in the Philippines.


        ### How DiaSight Works


        DiaSight uses machine learning to analyze routine lab results including:
        - Blood glucose control (HbA1c)
        - Blood pressure readings
        - Cholesterol levels (LDL, HDL, Total)
        - Kidney function markers (eGFR, BUN, Urea)
        - Liver function tests


        These tests are already covered by PhilHealth Konsulta Package, making DR risk assessment accessible to all.


        ### Early Detection Saves Vision


        Early detection and treatment can prevent up to **95% of vision loss** from diabetic retinopathy. DiaSight helps 
        identify high-risk patients who need urgent referral to ophthalmologists.


        ### Our Mission


        DiaSight aims to make DR screening accessible, affordable, and equitable for all Filipinos, especially those in 
        underserved communities who lack access to specialized eye care equipment.
        """)


    with tab5:
        st.header("DiaSight: A Journey of Innovation and Impact")

        st.markdown("### National AI Fest 2025 | August 11-13, Iloilo Convention Center")
        st.markdown("🥈 **1st Runner-Up**")
        # SHOW 4 IMAGES HERE: 1_AIFEST, 2_AIFEST, 3_AIFEST, 11_AIFEST
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            try:
                st.image("assets/1_AIFEST.jpg", use_container_width=True)
            except:
                st.info("Image: 1_AIFEST.jpg")
        with col2:
            try:
                st.image("assets/2_AIFEST.jpg", use_container_width=True)
            except:
                st.info("Image: 2_AIFEST.jpg")
        with col3:
            try:
                st.image("assets/3_AIFEST.jpg", use_container_width=True)
            except:
                st.info("Image: 3_AIFEST.jpg")
        with col4:
            try:
                st.image("assets/11_AIFEST.jpg", use_container_width=True)
            except:
                st.info("Image: 11_AIFEST.jpg")

        st.markdown("""
        Our journey began at the inaugural National AI Fest, organized by DOST Region VI with support from AWS, PCIEERD, PCHRD, and the Analytics Association of the Philippines. Under the theme "Coding a Better Future: Responsible AI for Cities and Communities," we competed against the nation's brightest innovators and earned 1st Runner-Up recognition.

        The festival wasn't just about competition—it opened doors to invaluable mentorship. We spent three intensive days learning from Dr. Romulo de Castro, a renowned bioinformatician and genomics expert specializing in AI for cancer research, and Mr. Andres Montiel of Packworks. Their guidance shaped how we think about AI's real-world impact in healthcare.
        """)

        st.markdown("---")

        st.markdown("### AI.DEAS for Impact 2025 | September 9-10, Region 6")
        st.markdown("🏆 **Champion** | ⭐ **Special Award for Visionary Innovators**")
        # SHOW IMAGE HERE: 4_AIDEAS
        try:
            st.image("assets/4_AIDEAS.jpg", use_container_width=True)
        except:
            st.info("Image: 4_AIDEAS.jpg")

        st.markdown("""
        Just weeks later, we took home the championship at DICT's AI.DEAS for Impact hackathon in Bacolod. This regional competition, co-organized with the Analytics Association of the Philippines, challenged teams to develop ethical, applicable AI solutions for real societal problems.

        We didn't just win—we earned the Special Award for Visionary Innovators, recognizing our potential to transform diabetic retinopathy screening in the Philippines. This double victory validated our mission: making advanced healthcare accessible through AI, especially for underserved communities.
        """)

        st.markdown("---")

        st.markdown("### PSC X Regional Pitching Competition | October 24, Western Visayas")
        st.markdown("🏆 **Champion** | 🎤 **Best Pitch** | 💡 **Most Innovative Concept**")
        # SHOW IMAGE HERE: 5_PSCX
        try:
            st.image("assets/5_PSCX.jpg", use_container_width=True)
        except:
            st.info("Image: 5_PSCX.jpg")

        st.markdown("""
        At DICT's Philippine Startup Challenge X Regional Pitching, we swept the competition with a triple crown: Champion, Best Pitch, and Innovative Awardee. Competing against startups across Western Visayas, we demonstrated not just technical excellence but also business viability and market readiness.

        This clean sweep earned us a spot to represent Region VI at the national finals—a crucial step toward scaling DiaSight nationwide.
        """)

        st.markdown("---")

        st.markdown("### WESTnovation Challenge 2025 | November 14, WVSU Iloilo")
        st.markdown("🏆 **Champion** | 🚀 **Most Market-Ready Innovation**")
        # SHOW IMAGE HERE: 6_WESTNOV, 7_WESTNOV
        col1, col2 = st.columns(2)
        with col1:
            try:
                st.image("assets/6_WESTNOV.jpg", use_container_width=True)
            except:
                st.info("Image: 6_WESTNOV.jpg")
        with col2:
            try:
                st.image("assets/7_WESTNOV.jpg", use_container_width=True)
            except:
                st.info("Image: 7_WESNOV.jpg")

        st.markdown("""
        Organized by DOST R6, DEPDev R6, and DevCon Iloilo, the WESTnovation Challenge tested our innovation's commercial potential. We proved that DiaSight wasn't just a research project—it's a market-ready solution ready to deploy.

        Winning "Most Market-Ready Innovation" alongside the championship title showed that we've bridged the gap between academic research and real-world implementation. Our AI tool can work today, in clinics today, saving vision today.
        """)

        st.markdown("---")

        st.markdown("### Innovation in Action: BINHI-TBI Partnership")
        st.markdown("📝 **Contract Signing**")
        # Show image here: 8_INCUBATE
        try:
            st.image("assets/8_INCUBATE.jpg", use_container_width=True)
        except:
            st.info("Image: 8_INCUBATE.jpg")

        st.markdown("""
        Recognition turned into reality when we signed with West Visayas State University's BINHI Technology Business Incubator in partnership with DOST. As a student-led startup, this marked our transition from competition winners to officially incubated innovators with institutional backing to scale our impact.
        """)

        st.markdown("---")

        st.markdown("### 26th International Symposium on Advanced Intelligent Systems | November 6-9, Cheongju, South Korea")
        st.markdown("📄 **Published Research (Top 5%)**")
        # Show images here: 9_KOREA, 10_KOREA
        col1, col2 = st.columns(2)
        with col1:
            try:
                st.image("assets/9_KOREA.jpg", use_container_width=True)
            except:
                st.info("Image: 9_KOREA.jpg")
        with col2:
            try:
                st.image("assets/10_KOREA.jpg", use_container_width=True)
            except:
                st.info("Image: 10_KOREA.jpg")

        st.markdown("""
        Our journey reached the international stage at the 26th International Symposium on Advanced Intelligent Systems at Chungbuk National University. Our paper, "Non-Invasive Diabetic Retinopathy Risk Stratification with XAI-Enabled Ensemble Machine Learning on Augmented EHRs," placed in the top 5% of submissions.

        Co-organized by KIIS (Korean Institute of Intelligent Systems), IEEE, the Japan Society for Fuzzy Theory and Intelligent Informatics, and the Taiwan Fuzzy Systems Association, ISIS 2025 brought together the world's leading minds in AI and intelligent systems. Presenting alongside established researchers validated our approach: combining explainable AI with ensemble learning to make DR screening accessible without expensive imaging equipment. Presenting to medical professionals, biomedical engineers, and experts in the field of AI and computing.
        """)


    # Export functionality
    if st.session_state.last_prediction is not None:
        st.markdown("---")
        st.subheader("Export Results")


        pred_data = st.session_state.last_prediction
        result = pred_data['result']
        inputs = pred_data['inputs']
        timestamp = pred_data['timestamp']


        pred_idx = int(result['predictions'][0])
        risk_score = float(result['risk_scores'][0])


        recommendations = generate_clinical_recommendations(pred_idx, risk_score, inputs)


        col1, col2 = st.columns(2)


        patient_id = st.text_input("Patient ID (optional)", key='patient_id_export')


        patient_data = {'patient_id': patient_id}


        with col1:
            if st.button("📄 Generate PDF Report", use_container_width=True):
                pdf_buffer = generate_pdf_report(patient_data, result, inputs, 
                                                 recommendations, timestamp)
                st.download_button(
                    label="Download PDF Report",
                    data=pdf_buffer,
                    file_name=f"DiaSight_Report_{timestamp.strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )


        with col2:
            if st.button("📊 Download CSV Summary", use_container_width=True):
                summary_df = pd.DataFrame([{
                    'Patient_ID': patient_id or 'N/A',
                    'Timestamp': timestamp.isoformat(),
                    'Prediction': class_names[pred_idx],
                    'Risk_Score_Percent': risk_score,
                    'Confidence_Percent': float(result['confidence'][0]) * 100,
                    **{f'Input_{k}': v for k, v in inputs.items()}
                }])


                st.download_button(
                    label="Download CSV",
                    data=summary_df.to_csv(index=False),
                    file_name=f"DiaSight_Summary_{timestamp.strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )


    # Footer
    st.markdown("---")
    st.caption("DiaSight - AI-Powered Risk Stratification Tool for Diabetic Retinopathy")
    st.caption("⚠️ For clinical decision support only. Not a substitute for professional medical judgment.")


if __name__ == "__main__":
    main()