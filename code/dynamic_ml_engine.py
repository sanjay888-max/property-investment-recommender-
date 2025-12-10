"""Dynamic ML Engine with Real-time Training and Predictions"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, accuracy_score
import joblib
import os
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import streamlit as st

class DynamicMLEngine:
    def __init__(self, model_dir: str = "models"):
        self.model_dir = model_dir
        self.price_model = None
        self.investment_classifier = None
        self.feature_columns = []
        self.last_training_time = None
        self.model_performance = {}
        
        # Create model directory
        os.makedirs(model_dir, exist_ok=True)
        
        # Try to load existing models
        self.load_models()
    
    def prepare_features(self, df: pd.DataFrame, is_training: bool = False) -> pd.DataFrame:
        """Prepare features for ML models"""
        features_df = df.copy()
        
        # Ensure required columns exist
        required_cols = ['price_aed', 'area_sqm', 'bedrooms', 'bathrooms']
        for col in required_cols:
            if col not in features_df.columns:
                features_df[col] = 0
        
        # Feature engineering
        features_df['price_per_sqm'] = features_df['price_aed'] / (features_df['area_sqm'] + 1)
        features_df['bed_bath_ratio'] = features_df['bedrooms'] / (features_df['bathrooms'] + 1)
        features_df['total_rooms'] = features_df['bedrooms'] + features_df['bathrooms']
        
        # Check if this is the simple model format (4 features)
        if hasattr(self, 'feature_columns') and len(self.feature_columns) == 4:
            # Simple model format: bedrooms, bathrooms, area_sqm, property_type_encoded
            feature_cols = ['bedrooms', 'bathrooms', 'area_sqm']
            
            # Add property type encoding for simple model
            if 'property_type' in features_df.columns or 'type' in features_df.columns:
                prop_type_col = 'property_type' if 'property_type' in features_df.columns else 'type'
                from sklearn.preprocessing import LabelEncoder
                le = LabelEncoder()
                # Fit on common property types
                common_types = ['Apartment', 'Villa', 'Townhouse', 'Penthouse', 'Hotel Apartment']
                le.fit(common_types)
                
                # Transform property types, handling unknown types
                prop_types = features_df[prop_type_col].fillna('Apartment')
                encoded_types = []
                for ptype in prop_types:
                    try:
                        encoded_types.append(le.transform([ptype])[0])
                    except:
                        encoded_types.append(le.transform(['Apartment'])[0])  # Default to Apartment
                
                features_df['property_type_encoded'] = encoded_types
                feature_cols.append('property_type_encoded')
            
            self.feature_columns = feature_cols
            return features_df[feature_cols].fillna(0)
        
        # Original complex model format
        feature_cols = [
            'area_sqm', 'bedrooms', 'bathrooms', 'price_per_sqm',
            'bed_bath_ratio', 'total_rooms'
        ]
        
        if is_training:
            # During training, create encodings and store them
            if 'property_type' in features_df.columns:
                type_dummies = pd.get_dummies(features_df['property_type'], prefix='type')
                features_df = pd.concat([features_df, type_dummies], axis=1)
                self.property_types = list(type_dummies.columns)
            
            if 'community' in features_df.columns:
                top_communities = features_df['community'].value_counts().head(10).index
                self.top_communities = list(top_communities)
                for community in top_communities:
                    features_df[f'community_{community}'] = (features_df['community'] == community).astype(int)
            
            # Add encoded features to feature list
            encoded_cols = [col for col in features_df.columns if col.startswith(('type_', 'community_'))]
            feature_cols.extend(encoded_cols)
            
            # Store feature columns for prediction
            self.feature_columns = [col for col in feature_cols if col in features_df.columns]
        
        else:
            # During prediction, use stored encodings
            if hasattr(self, 'property_types') and 'property_type' in features_df.columns:
                # Create all property type columns with zeros
                for col in self.property_types:
                    features_df[col] = 0
                
                # Set appropriate column to 1 based on property type
                for idx, row in features_df.iterrows():
                    prop_type = row.get('property_type', '')
                    matching_col = f'type_{prop_type}'
                    if matching_col in self.property_types:
                        features_df.loc[idx, matching_col] = 1
            
            if hasattr(self, 'top_communities') and 'community' in features_df.columns:
                # Create all community columns with zeros
                for community in self.top_communities:
                    features_df[f'community_{community}'] = 0
                
                # Set appropriate column to 1 based on community
                for idx, row in features_df.iterrows():
                    community = row.get('community', '')
                    if community in self.top_communities:
                        features_df.loc[idx, f'community_{community}'] = 1
            
            # Add missing encoded features with zeros if they don't exist
            if hasattr(self, 'feature_columns'):
                for col in self.feature_columns:
                    if col not in features_df.columns and (col.startswith('type_') or col.startswith('community_')):
                        features_df[col] = 0
        
        # Ensure all required features exist
        for col in self.feature_columns:
            if col not in features_df.columns:
                features_df[col] = 0
        
        return features_df[self.feature_columns].fillna(0)
    
    def create_investment_labels(self, df: pd.DataFrame) -> pd.Series:
        """Create investment classification labels"""
        # Calculate investment score based on multiple factors
        scores = []
        
        for _, row in df.iterrows():
            score = 0
            
            # Price per sqm factor
            price_per_sqm = row.get('price_per_sqm', 0)
            if price_per_sqm < 10000:
                score += 30
            elif price_per_sqm < 15000:
                score += 20
            elif price_per_sqm < 20000:
                score += 10
            
            # Area factor
            area = row.get('area_sqm', 0)
            if area > 150:
                score += 20
            elif area > 100:
                score += 15
            elif area > 50:
                score += 10
            
            # Property type factor
            prop_type = str(row.get('property_type', '')).lower()
            if 'villa' in prop_type:
                score += 25
            elif 'penthouse' in prop_type:
                score += 20
            elif 'townhouse' in prop_type:
                score += 15
            elif 'apartment' in prop_type:
                score += 10
            
            scores.append(score)
        
        # Convert to categories
        scores = np.array(scores)
        labels = []
        for score in scores:
            if score >= 60:
                labels.append('Excellent')
            elif score >= 40:
                labels.append('Good')
            elif score >= 20:
                labels.append('Average')
            else:
                labels.append('Poor')
        
        return pd.Series(labels)
    
    def train_models(self, df: pd.DataFrame, retrain: bool = False) -> Dict:
        """Train or retrain ML models"""
        
        # Check if retraining is needed
        if not retrain and self.price_model is not None and self.investment_classifier is not None:
            hours_since_training = 0
            if self.last_training_time:
                hours_since_training = (datetime.now() - self.last_training_time).total_seconds() / 3600
            
            if hours_since_training < 1:  # Don't retrain if trained within last hour
                return self.model_performance
        
        st.info("Training ML models with current data...")
        
        # Prepare features
        X = self.prepare_features(df, is_training=True)
        
        if len(X) < 10:
            st.error("Not enough data to train models")
            return {}
        
        # Price prediction model
        y_price = df['price_aed']
        
        # Investment classification model
        y_investment = self.create_investment_labels(df)
        
        # Split data
        X_train, X_test, y_price_train, y_price_test = train_test_split(
            X, y_price, test_size=0.2, random_state=42
        )
        
        _, _, y_inv_train, y_inv_test = train_test_split(
            X, y_investment, test_size=0.2, random_state=42
        )
        
        # Train price prediction model
        self.price_model = RandomForestRegressor(
            n_estimators=100, 
            random_state=42, 
            n_jobs=-1,
            max_depth=10
        )
        self.price_model.fit(X_train, y_price_train)
        
        # Train investment classifier
        self.investment_classifier = RandomForestClassifier(
            n_estimators=100, 
            random_state=42, 
            n_jobs=-1,
            max_depth=10
        )
        self.investment_classifier.fit(X_train, y_inv_train)
        
        # Evaluate models
        price_pred = self.price_model.predict(X_test)
        inv_pred = self.investment_classifier.predict(X_test)
        
        price_mae = mean_absolute_error(y_price_test, price_pred)
        inv_accuracy = accuracy_score(y_inv_test, inv_pred)
        
        self.model_performance = {
            'price_mae': price_mae,
            'investment_accuracy': inv_accuracy,
            'training_samples': len(X_train),
            'test_samples': len(X_test),
            'features_count': len(self.feature_columns)
        }
        
        self.last_training_time = datetime.now()
        
        # Save models
        self.save_models()
        
        st.success(f"Models trained! Price MAE: {price_mae:,.0f} AED, Classification Accuracy: {inv_accuracy:.1%}")
        
        return self.model_performance
    
    def predict_price(self, property_data: pd.DataFrame) -> np.ndarray:
        """Predict property prices"""
        if self.price_model is None:
            return np.array([])
        
        X = self.prepare_features(property_data, is_training=False)
        return self.price_model.predict(X)
    
    def predict_investment_class(self, property_data: pd.DataFrame) -> np.ndarray:
        """Predict investment classification"""
        if self.investment_classifier is None:
            return np.array([])
        
        X = self.prepare_features(property_data, is_training=False)
        return self.investment_classifier.predict(X)
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance from price model"""
        if self.price_model is None:
            return pd.DataFrame()
        
        importance = self.price_model.feature_importances_
        
        # Handle case where feature_columns is empty or mismatched
        if not self.feature_columns or len(self.feature_columns) != len(importance):
            # Use generic feature names
            feature_names = [f'feature_{i}' for i in range(len(importance))]
        else:
            feature_names = self.feature_columns
        
        return pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
    
    def generate_ml_recommendations(self, df: pd.DataFrame, investor_profile: Dict, 
                                  top_n: int = 10) -> List[Dict]:
        """Generate ML-based recommendations"""
        
        if self.price_model is None or self.investment_classifier is None:
            return []
        
        # Predict prices and investment classes
        predicted_prices = self.predict_price(df)
        investment_classes = self.predict_investment_class(df)
        
        recommendations = []
        
        for idx, (_, row) in enumerate(df.iterrows()):
            if idx >= len(predicted_prices):
                continue
            
            # Calculate ML-based score
            ml_score = self._calculate_ml_score(
                row.to_dict(),
                predicted_prices[idx],
                investment_classes[idx],
                investor_profile
            )
            
            recommendation = {
                'property': row.to_dict(),
                'predicted_price': predicted_prices[idx],
                'actual_price': row.get('price_aed', 0),
                'price_difference': predicted_prices[idx] - row.get('price_aed', 0),
                'investment_class': investment_classes[idx],
                'ml_score': ml_score,
                'is_undervalued': predicted_prices[idx] > row.get('price_aed', 0) * 1.1
            }
            
            recommendations.append(recommendation)
        
        # Sort by ML score
        recommendations.sort(key=lambda x: x['ml_score'], reverse=True)
        
        return recommendations[:top_n]
    
    def _calculate_ml_score(self, property_data: Dict, predicted_price: float, 
                           investment_class: str, investor_profile: Dict) -> float:
        """Calculate ML-based investment score"""
        
        base_score = 50
        actual_price = property_data.get('price_aed', 0)
        
        # Price prediction factor (undervalued properties get higher scores)
        if actual_price > 0:
            price_ratio = predicted_price / actual_price
            if price_ratio > 1.2:  # Significantly undervalued
                base_score += 30
            elif price_ratio > 1.1:  # Moderately undervalued
                base_score += 20
            elif price_ratio > 1.05:  # Slightly undervalued
                base_score += 10
            elif price_ratio < 0.9:  # Overvalued
                base_score -= 20
        
        # Investment class factor
        class_scores = {
            'Excellent': 25,
            'Good': 15,
            'Average': 5,
            'Poor': -15
        }
        base_score += class_scores.get(investment_class, 0)
        
        # Budget alignment
        budget = investor_profile.get('budget', 5000000)
        if actual_price <= budget * 0.8:
            base_score += 15
        elif actual_price <= budget:
            base_score += 10
        else:
            base_score -= 25
        
        # Risk tolerance alignment
        risk_tolerance = investor_profile.get('risk_tolerance', 'medium')
        if risk_tolerance == 'low' and investment_class in ['Excellent', 'Good']:
            base_score += 10
        elif risk_tolerance == 'high' and investment_class == 'Poor':
            base_score += 5  # High risk, potentially high reward
        
        return max(0, min(100, base_score))
    
    def save_models(self):
        """Save trained models to disk"""
        if self.price_model is not None:
            joblib.dump(self.price_model, os.path.join(self.model_dir, 'price_model.pkl'))
        
        if self.investment_classifier is not None:
            joblib.dump(self.investment_classifier, os.path.join(self.model_dir, 'investment_classifier.pkl'))
        
        # Save metadata
        metadata = {
            'feature_columns': self.feature_columns,
            'last_training_time': self.last_training_time,
            'model_performance': self.model_performance,
            'property_types': getattr(self, 'property_types', []),
            'top_communities': getattr(self, 'top_communities', [])
        }
        joblib.dump(metadata, os.path.join(self.model_dir, 'metadata.pkl'))
    
    def load_models(self):
        """Load trained models from disk"""
        try:
            price_model_path = os.path.join(self.model_dir, 'price_model.pkl')
            classifier_path = os.path.join(self.model_dir, 'investment_classifier.pkl')
            metadata_path = os.path.join(self.model_dir, 'metadata.pkl')
            
            if os.path.exists(price_model_path):
                self.price_model = joblib.load(price_model_path)
            
            if os.path.exists(classifier_path):
                self.investment_classifier = joblib.load(classifier_path)
            
            if os.path.exists(metadata_path):
                metadata = joblib.load(metadata_path)
                self.feature_columns = metadata.get('feature_columns', [])
                self.last_training_time = metadata.get('last_training_time')
                self.model_performance = metadata.get('model_performance', {})
                self.property_types = metadata.get('property_types', [])
                self.top_communities = metadata.get('top_communities', [])
            elif os.path.exists(price_model_path):
                # If model exists but no metadata, assume simple model format
                self.feature_columns = ['bedrooms', 'bathrooms', 'area_sqm', 'property_type_encoded']
                self.model_performance = {'price_mae': 0, 'investment_accuracy': 0}
        
        except Exception as e:
            print(f"Error loading models: {e}")
    
    def get_model_status(self) -> Dict:
        """Get current model status"""
        status = {
            'price_model_loaded': self.price_model is not None,
            'classifier_loaded': self.investment_classifier is not None,
            'last_training_time': self.last_training_time,
            'performance': self.model_performance,
            'feature_count': len(self.feature_columns)
        }
        
        if self.last_training_time:
            hours_since_training = (datetime.now() - self.last_training_time).total_seconds() / 3600
            status['hours_since_training'] = hours_since_training
            status['needs_retraining'] = hours_since_training > 24  # Retrain daily
        
        return status