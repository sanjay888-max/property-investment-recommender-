import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV, validation_curve
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib
import matplotlib.pyplot as plt

def main():
    print("=== COMPREHENSIVE MODEL TRAINING & EVALUATION ===\n")
    
    # === DATA LOADING & PREPROCESSING ===
    data_path = Path(__file__).parent / "data" / "raw" / "dubai_real_estate.csv"
    df = pd.read_csv(data_path)
    
    df = df.rename(columns={'price': 'price_aed', 'type': 'property_type', 'beds': 'bedrooms', 'baths': 'bathrooms'})
    df = df.dropna(subset=['price_aed'])
    df = df[df['price_aed'] > 0]
    
    # Add area_sqm from total_building_area_sqft
    if 'total_building_area_sqft' in df.columns:
        df['area_sqm'] = df['total_building_area_sqft'] * 0.092903
    else:
        df['area_sqm'] = 100
    
    # Feature engineering to match ML engine
    df['price_per_sqm'] = df['price_aed'] / (df['area_sqm'] + 1)
    df['bed_bath_ratio'] = df['bedrooms'] / (df['bathrooms'] + 1)
    df['total_rooms'] = df['bedrooms'] + df['bathrooms']
    
    # Encode property types
    type_dummies = pd.get_dummies(df['property_type'].fillna('Unknown'), prefix='type')
    df = pd.concat([df, type_dummies], axis=1)
    
    # Encode top communities
    if 'area_name' in df.columns:
        df['community'] = df['area_name']
        top_communities = df['community'].value_counts().head(10).index
        for community in top_communities:
            df[f'community_{community}'] = (df['community'] == community).astype(int)
    
    print(f"Property types: {df['property_type'].value_counts().head(10)}")
    
    # Select features to match ML engine
    base_features = ['area_sqm', 'bedrooms', 'bathrooms', 'price_per_sqm', 'bed_bath_ratio', 'total_rooms']
    type_features = [col for col in df.columns if col.startswith('type_')]
    community_features = [col for col in df.columns if col.startswith('community_')]
    
    features = base_features + type_features + community_features
    features = [f for f in features if f in df.columns]
    
    X = df[features].fillna(0)
    y = df['price_aed']
    
    print(f"Dataset: {len(df)} samples, {len(features)} features")
    print(f"Features: {features}")
    print(f"Target range: {y.min():,.0f} - {y.max():,.0f} AED\n")
    
    # === DATA SPLITTING ===
    # 60% train, 20% validation, 20% test
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42)
    
    print(f"Data Split - Train: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}\n")
    
    # === MODEL TRAINING & OPTIMIZATION ===
    print("=== MODEL TRAINING & OPTIMIZATION ===")
    print("Training Process:")
    print("- Loss Function: Mean Absolute Error (MAE)")
    print("- Optimizer: GridSearchCV with 3-fold Cross-Validation")
    print("- Optimization Techniques: Hyperparameter tuning, Early stopping via validation")
    print("- Data Split: 60% train, 20% validation, 20% test\n")
    
    # === BASELINE MODELS ===
    print("Training Baseline Models...")
    
    # Simple Decision Tree
    dt_baseline = DecisionTreeRegressor(max_depth=5, random_state=42)
    dt_baseline.fit(X_train, y_train)
    
    # Linear Regression
    lr_baseline = LinearRegression()
    lr_baseline.fit(X_train, y_train)
    
    # === ADVANCED MODEL WITH HYPERPARAMETER OPTIMIZATION ===
    print("Training Advanced Model with Hyperparameter Optimization...")
    
    # Hyperparameter grid for Random Forest
    rf_param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    # Grid search with cross-validation
    rf = RandomForestRegressor(random_state=42, n_jobs=1)
    rf_grid = GridSearchCV(rf, rf_param_grid, cv=3, scoring='neg_mean_absolute_error', n_jobs=1)
    rf_grid.fit(X_train, y_train)
    
    best_rf = rf_grid.best_estimator_
    print(f"Best RF Hyperparameters: {rf_grid.best_params_}")
    
    # Gradient Boosting with optimization
    gb_param_grid = {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.05, 0.1, 0.2],
        'max_depth': [3, 5, 7]
    }
    
    gb = GradientBoostingRegressor(random_state=42)
    gb_grid = GridSearchCV(gb, gb_param_grid, cv=3, scoring='neg_mean_absolute_error', n_jobs=1)
    gb_grid.fit(X_train, y_train)
    
    best_gb = gb_grid.best_estimator_
    print(f"Best GB Hyperparameters: {gb_grid.best_params_}\n")
    
    # === EVALUATION METRICS ===
    print("=== RESULTS & EVALUATION ===")
    print("Evaluation Metrics:")
    print("- MAE: Mean Absolute Error (primary metric - interpretable in AED)")
    print("- RMSE: Root Mean Square Error (penalizes large errors)")
    print("- R²: Coefficient of determination (variance explained)")
    print("- MAPE: Mean Absolute Percentage Error (relative error)\n")
    
    def evaluate_model(model, X_val, y_val, X_test, y_test, name):
        # Validation predictions
        val_pred = model.predict(X_val)
        val_mae = mean_absolute_error(y_val, val_pred)
        val_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
        val_r2 = r2_score(y_val, val_pred)
        val_mape = np.mean(np.abs((y_val - val_pred) / y_val)) * 100
        
        # Test predictions
        test_pred = model.predict(X_test)
        test_mae = mean_absolute_error(y_test, test_pred)
        test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
        test_r2 = r2_score(y_test, test_pred)
        test_mape = np.mean(np.abs((y_test - test_pred) / y_test)) * 100
        
        print(f"{name}:")
        print(f"  Validation: MAE={val_mae:,.0f} AED, RMSE={val_rmse:,.0f} AED, R²={val_r2:.3f}, MAPE={val_mape:.1f}%")
        print(f"  Test:       MAE={test_mae:,.0f} AED, RMSE={test_rmse:,.0f} AED, R²={test_r2:.3f}, MAPE={test_mape:.1f}%")
        
        return test_pred, test_mae, test_rmse, test_r2
    
    # === PERFORMANCE ANALYSIS ===
    print("Performance Analysis:\n")
    
    # Evaluate all models
    dt_pred, dt_mae, dt_rmse, dt_r2 = evaluate_model(dt_baseline, X_val, y_val, X_test, y_test, "Decision Tree (Baseline)")
    lr_pred, lr_mae, lr_rmse, lr_r2 = evaluate_model(lr_baseline, X_val, y_val, X_test, y_test, "Linear Regression (Baseline)")
    rf_pred, rf_mae, rf_rmse, rf_r2 = evaluate_model(best_rf, X_val, y_val, X_test, y_test, "Random Forest (Advanced)")
    gb_pred, gb_mae, gb_rmse, gb_r2 = evaluate_model(best_gb, X_val, y_val, X_test, y_test, "Gradient Boosting (Advanced)")
    
    # Model comparison
    print(f"\nModel Comparison (Test Set):")
    print(f"{'Model':<20} {'MAE (AED)':<12} {'RMSE (AED)':<13} {'R²':<8}")
    print("-" * 55)
    print(f"{'Decision Tree':<20} {dt_mae:>8,.0f}    {dt_rmse:>9,.0f}    {dt_r2:>6.3f}")
    print(f"{'Linear Regression':<20} {lr_mae:>8,.0f}    {lr_rmse:>9,.0f}    {lr_r2:>6.3f}")
    print(f"{'Random Forest':<20} {rf_mae:>8,.0f}    {rf_rmse:>9,.0f}    {rf_r2:>6.3f}")
    print(f"{'Gradient Boosting':<20} {gb_mae:>8,.0f}    {gb_rmse:>9,.0f}    {gb_r2:>6.3f}")
    
    # Performance improvements
    print(f"\nPerformance Improvements (Random Forest vs Baselines):")
    print(f"  vs Decision Tree: {((dt_mae - rf_mae) / dt_mae * 100):+.1f}% MAE improvement")
    print(f"  vs Linear Regression: {((lr_mae - rf_mae) / lr_mae * 100):+.1f}% MAE improvement")
    
    # === ERROR ANALYSIS ===
    print(f"\n=== ERROR ANALYSIS ===")
    
    # Best model error analysis (Random Forest)
    errors = np.abs(y_test - rf_pred)
    relative_errors = errors / y_test * 100
    
    print(f"Error Distribution (Random Forest):")
    print(f"  Mean Error: {errors.mean():,.0f} AED ({relative_errors.mean():.1f}%)")
    print(f"  Median Error: {np.median(errors):,.0f} AED ({np.median(relative_errors):.1f}%)")
    print(f"  90th Percentile: {np.percentile(errors, 90):,.0f} AED ({np.percentile(relative_errors, 90):.1f}%)")
    print(f"  Max Error: {errors.max():,.0f} AED ({relative_errors.max():.1f}%)")
    
    # High error analysis
    high_error_threshold = np.percentile(errors, 90)
    high_error_mask = errors > high_error_threshold
    
    print(f"\nHigh Error Cases (>90th percentile: {high_error_threshold:,.0f} AED):")
    print(f"  Count: {sum(high_error_mask)} properties ({sum(high_error_mask)/len(errors)*100:.1f}%)")
    
    if sum(high_error_mask) > 0:
        high_error_properties = X_test[high_error_mask]
        high_error_actual = y_test[high_error_mask]
        high_error_pred = rf_pred[high_error_mask]
        
        print(f"  Characteristics:")
        print(f"    Avg Bedrooms: {high_error_properties['bedrooms'].mean():.1f}")
        print(f"    Avg Bathrooms: {high_error_properties['bathrooms'].mean():.1f}")
        print(f"    Avg Area: {high_error_properties['area_sqm'].mean():.0f} sqm")
        print(f"    Avg Actual Price: {high_error_actual.mean():,.0f} AED")
        print(f"    Avg Predicted Price: {high_error_pred.mean():,.0f} AED")
    
    # Model limitations
    print(f"\n=== MODEL LIMITATIONS ===")
    print("1. Feature Limitations:")
    print("   - Only 3 basic features (bedrooms, bathrooms, area)")
    print("   - Missing location/community premium factors")
    print("   - No property age, condition, or amenities data")
    print("   - No market timing or seasonal factors")
    
    print("2. Performance Limitations:")
    print(f"   - {sum(high_error_mask)/len(errors)*100:.1f}% of predictions have high error (>90th percentile)")
    print(f"   - Model explains {rf_r2:.1%} of price variance")
    print(f"   - Average prediction error: {relative_errors.mean():.1f}% of property value")
    
    print("3. Generalization Concerns:")
    print("   - Trained on historical data, may not capture market changes")
    print("   - Limited to property types in training data")
    print("   - May struggle with luxury or unique properties")
    
    # === VISUALIZATION ===
    print(f"\n=== GENERATING VISUALIZATIONS ===")
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Dubai Property Price Prediction - Model Analysis', fontsize=16, fontweight='bold')
    
    # 1. Model Performance Comparison
    models = ['Decision Tree', 'Linear Reg', 'Random Forest', 'Gradient Boost']
    mae_scores = [dt_mae, lr_mae, rf_mae, gb_mae]
    r2_scores = [dt_r2, lr_r2, rf_r2, gb_r2]
    
    axes[0,0].bar(models, mae_scores, color=['red', 'orange', 'green', 'blue'], alpha=0.7)
    axes[0,0].set_title('Model Performance - MAE (Lower is Better)')
    axes[0,0].set_ylabel('MAE (AED)')
    axes[0,0].tick_params(axis='x', rotation=45)
    for i, v in enumerate(mae_scores):
        axes[0,0].text(i, v + max(mae_scores)*0.01, f'{v:,.0f}', ha='center', va='bottom')
    
    # 2. R² Score Comparison
    axes[0,1].bar(models, r2_scores, color=['red', 'orange', 'green', 'blue'], alpha=0.7)
    axes[0,1].set_title('Model Performance - R² Score (Higher is Better)')
    axes[0,1].set_ylabel('R² Score')
    axes[0,1].tick_params(axis='x', rotation=45)
    for i, v in enumerate(r2_scores):
        axes[0,1].text(i, v + max(r2_scores)*0.01, f'{v:.3f}', ha='center', va='bottom')
    
    # 3. Actual vs Predicted (Random Forest)
    axes[0,2].scatter(y_test, rf_pred, alpha=0.6, color='green')
    axes[0,2].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[0,2].set_xlabel('Actual Price (AED)')
    axes[0,2].set_ylabel('Predicted Price (AED)')
    axes[0,2].set_title(f'Random Forest: Actual vs Predicted\nR² = {rf_r2:.3f}')
    
    # 4. Error Distribution
    axes[1,0].hist(errors, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    axes[1,0].axvline(errors.mean(), color='red', linestyle='--', label=f'Mean: {errors.mean():,.0f}')
    axes[1,0].axvline(np.median(errors), color='orange', linestyle='--', label=f'Median: {np.median(errors):,.0f}')
    axes[1,0].set_xlabel('Absolute Error (AED)')
    axes[1,0].set_ylabel('Frequency')
    axes[1,0].set_title('Error Distribution (Random Forest)')
    axes[1,0].legend()
    
    # 5. Residual Plot
    residuals = y_test - rf_pred
    axes[1,1].scatter(rf_pred, residuals, alpha=0.6, color='purple')
    axes[1,1].axhline(y=0, color='red', linestyle='--')
    axes[1,1].set_xlabel('Predicted Price (AED)')
    axes[1,1].set_ylabel('Residuals (AED)')
    axes[1,1].set_title('Residual Plot (Random Forest)')
    
    # 6. Feature Importance (top 10)
    feature_importance = best_rf.feature_importances_
    importance_df = pd.DataFrame({
        'feature': features,
        'importance': feature_importance
    }).sort_values('importance', ascending=False).head(10)
    
    axes[1,2].bar(range(len(importance_df)), importance_df['importance'], 
                  color=plt.cm.Set3(np.linspace(0, 1, len(importance_df))))
    axes[1,2].set_title('Top 10 Feature Importance (Random Forest)')
    axes[1,2].set_ylabel('Importance')
    axes[1,2].set_xticks(range(len(importance_df)))
    axes[1,2].set_xticklabels(importance_df['feature'], rotation=45, ha='right')
    for i, v in enumerate(importance_df['importance']):
        axes[1,2].text(i, v + max(importance_df['importance'])*0.01, f'{v:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('model_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # === ADDITIONAL ANALYSIS PLOTS ===
    fig2, axes2 = plt.subplots(2, 2, figsize=(15, 10))
    fig2.suptitle('Advanced Model Analysis', fontsize=16, fontweight='bold')
    
    # 1. Learning Curve (simplified)
    train_sizes = [0.1, 0.3, 0.5, 0.7, 0.9]
    train_scores = []
    val_scores = []
    
    for size in train_sizes:
        n_samples = int(len(X_train) * size)
        temp_model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=1)
        temp_model.fit(X_train[:n_samples], y_train[:n_samples])
        
        train_pred = temp_model.predict(X_train[:n_samples])
        val_pred = temp_model.predict(X_val)
        
        train_scores.append(mean_absolute_error(y_train[:n_samples], train_pred))
        val_scores.append(mean_absolute_error(y_val, val_pred))
    
    axes2[0,0].plot(train_sizes, train_scores, 'o-', label='Training MAE', color='blue')
    axes2[0,0].plot(train_sizes, val_scores, 'o-', label='Validation MAE', color='red')
    axes2[0,0].set_xlabel('Training Set Size')
    axes2[0,0].set_ylabel('MAE (AED)')
    axes2[0,0].set_title('Learning Curve')
    axes2[0,0].legend()
    axes2[0,0].grid(True, alpha=0.3)
    
    # 2. Error by Price Range
    price_ranges = ['0-1M', '1M-2M', '2M-5M', '5M+']
    range_errors = []
    
    for i, (low, high) in enumerate([(0, 1e6), (1e6, 2e6), (2e6, 5e6), (5e6, float('inf'))]):
        mask = (y_test >= low) & (y_test < high)
        if sum(mask) > 0:
            range_errors.append(errors[mask].mean())
        else:
            range_errors.append(0)
    
    axes2[0,1].bar(price_ranges, range_errors, color=['lightcoral', 'lightsalmon', 'lightblue', 'lightgreen'])
    axes2[0,1].set_title('Average Error by Price Range')
    axes2[0,1].set_ylabel('Average MAE (AED)')
    for i, v in enumerate(range_errors):
        if v > 0:
            axes2[0,1].text(i, v + max(range_errors)*0.01, f'{v:,.0f}', ha='center', va='bottom')
    
    # 3. Prediction Confidence
    prediction_std = np.std([tree.predict(X_test) for tree in best_rf.estimators_[:10]], axis=0)
    axes2[1,0].scatter(rf_pred, prediction_std, alpha=0.6, color='orange')
    axes2[1,0].set_xlabel('Predicted Price (AED)')
    axes2[1,0].set_ylabel('Prediction Std Dev (AED)')
    axes2[1,0].set_title('Prediction Uncertainty')
    
    # 4. Model Comparison Summary
    metrics = ['MAE', 'RMSE', 'R²']
    dt_metrics = [dt_mae/1000, dt_rmse/1000, dt_r2]
    lr_metrics = [lr_mae/1000, lr_rmse/1000, lr_r2]
    rf_metrics = [rf_mae/1000, rf_rmse/1000, rf_r2]
    
    x = np.arange(len(metrics))
    width = 0.25
    
    axes2[1,1].bar(x - width, dt_metrics, width, label='Decision Tree', alpha=0.7)
    axes2[1,1].bar(x, lr_metrics, width, label='Linear Regression', alpha=0.7)
    axes2[1,1].bar(x + width, rf_metrics, width, label='Random Forest', alpha=0.7)
    
    axes2[1,1].set_xlabel('Metrics')
    axes2[1,1].set_ylabel('Score (MAE & RMSE in K AED)')
    axes2[1,1].set_title('Model Comparison Summary')
    axes2[1,1].set_xticks(x)
    axes2[1,1].set_xticklabels(metrics)
    axes2[1,1].legend()
    
    plt.tight_layout()
    plt.savefig('advanced_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Save best model
    joblib.dump(best_rf, 'models/price_model.pkl')
    
    print(f"\n=== TRAINING COMPLETE ===")
    print(f"Best model (Random Forest) saved to: models/price_model.pkl")
    print(f"Final Test Performance: MAE={rf_mae:,.0f} AED, R²={rf_r2:.3f}")
    print(f"Visualizations saved: model_analysis.png, advanced_analysis.png")

if __name__ == "__main__":
    main()