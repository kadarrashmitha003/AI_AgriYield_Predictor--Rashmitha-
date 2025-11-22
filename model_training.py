# AgriYield Predictor - Model Training with Yield Prediction
# This script trains both crop recommendation and yield prediction models

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

print("🌱 AgriYield Predictor - Model Training with Yield Prediction")
print("=" * 60)

def create_yield_data(df):
    """Create synthetic yield data based on crop and conditions"""
    print("\n🌾 Creating yield prediction data...")
    
    # Base yield ranges for different crops (kg/hectare)
    base_yields = {
        'rice': [3000, 5000], 'maize': [2500, 4500], 'chickpea': [1000, 2000],
        'wheat': [2000, 4000], 'sugarcane': [50000, 80000], 'cotton': [800, 1500],
        'mango': [8000, 15000], 'banana': [20000, 40000], 'watermelon': [20000, 35000],
        'apple': [10000, 20000], 'orange': [15000, 25000], 'grapes': [10000, 18000]
    }
    
    # Create yield column based on optimal conditions
    yields = []
    for _, row in df.iterrows():
        crop = row['label']
        base_min, base_max = base_yields.get(crop, [2000, 4000])
        
        # Calculate yield based on optimal conditions
        yield_score = 1.0
        
        # Nitrogen impact (optimal range: 70-90)
        if 70 <= row['N'] <= 90:
            yield_score *= 1.2
        elif row['N'] < 50 or row['N'] > 100:
            yield_score *= 0.7
            
        # Phosphorus impact (optimal range: 40-60)
        if 40 <= row['P'] <= 60:
            yield_score *= 1.15
        elif row['P'] < 30 or row['P'] > 70:
            yield_score *= 0.8
            
        # Potassium impact (optimal range: 40-60)
        if 40 <= row['K'] <= 60:
            yield_score *= 1.1
        elif row['K'] < 30 or row['K'] > 70:
            yield_score *= 0.85
            
        # Temperature impact
        temp_optimal = 25  # Most crops prefer around 25°C
        temp_impact = 1.0 - abs(row['temperature'] - temp_optimal) * 0.02
        yield_score *= max(0.6, temp_impact)
        
        # Rainfall impact (optimal around 150-250mm)
        rain_impact = 1.0 - abs(row['rainfall'] - 200) * 0.001
        yield_score *= max(0.7, rain_impact)
        
        # pH impact (optimal around 6-7)
        if 6.0 <= row['ph'] <= 7.0:
            yield_score *= 1.1
        elif row['ph'] < 5.5 or row['ph'] > 7.5:
            yield_score *= 0.8
            
        # Calculate final yield
        base_yield = (base_min + base_max) / 2
        final_yield = base_yield * yield_score + np.random.normal(0, base_yield * 0.1)
        yields.append(max(base_min * 0.5, final_yield))
    
    return yields

def train_and_save_model():
    # Step 1: Load the data
    print("\n📊 STEP 1: Loading data...")
    try:
        df = pd.read_csv(r"C:\Users\harip\Downloads\AI_AgriYield_Predictor--Rashmitha--main\AI_AgriYield_Predictor--Rashmitha--main\Rashmitha\raw data\Crop_recommendation.csv")
        print(f"✅ Data loaded successfully!")
        print(f"   Dataset shape: {df.shape}")
        print(f"   Columns: {list(df.columns)}")
    except FileNotFoundError:
        print("❌ Error: 'Crop_recommendation.csv' file not found!")
        return False
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return False

    # Step 2: Create yield data
    print("\n🌾 STEP 2: Creating yield prediction dataset...")
    df['yield'] = create_yield_data(df)
    
    print(f"   Yield statistics:")
    print(f"   - Average yield: {df['yield'].mean():.0f} kg/hectare")
    print(f"   - Minimum yield: {df['yield'].min():.0f} kg/hectare")
    print(f"   - Maximum yield: {df['yield'].max():.0f} kg/hectare")
    
    # Show yield by crop
    print("\n📈 Yield by crop:")
    yield_by_crop = df.groupby('label')['yield'].mean().sort_values(ascending=False)
    for crop, avg_yield in yield_by_crop.items():
        print(f"   {crop}: {avg_yield:.0f} kg/hectare")

    # Step 3: Prepare features for both models
    print("\n🛠️ STEP 3: Preparing data for machine learning...")
    
    # For crop recommendation (classification)
    X_crop = df.drop(['label', 'yield'], axis=1)
    y_crop = df['label']
    
    # For yield prediction (regression)
    X_yield = df.drop(['label', 'yield'], axis=1)
    y_yield = df['yield']
    
    print(f"   Crop recommendation features: {list(X_crop.columns)}")
    print(f"   Yield prediction features: {list(X_yield.columns)}")

    # Step 4: Encode crop labels
    print("\n🔢 STEP 4: Encoding crop names...")
    label_encoder = LabelEncoder()
    y_crop_encoded = label_encoder.fit_transform(y_crop)
    
    print("   Crop encoding mapping:")
    for i, crop in enumerate(label_encoder.classes_):
        print(f"     {crop} → {i}")

    # Step 5: Split data for both models
    print("\n📊 STEP 5: Splitting data...")
    
    # For crop classification
    X_crop_train, X_crop_test, y_crop_train, y_crop_test = train_test_split(
        X_crop, y_crop_encoded, test_size=0.2, random_state=42, stratify=y_crop_encoded
    )
    
    # For yield regression
    X_yield_train, X_yield_test, y_yield_train, y_yield_test = train_test_split(
        X_yield, y_yield, test_size=0.2, random_state=42
    )
    
    print(f"   Training set: {X_crop_train.shape[0]} samples")
    print(f"   Testing set: {X_crop_test.shape[0]} samples")

    # Step 6: Scale features
    print("\n⚖️ STEP 6: Scaling features...")
    scaler_crop = StandardScaler()
    X_crop_train_scaled = scaler_crop.fit_transform(X_crop_train)
    X_crop_test_scaled = scaler_crop.transform(X_crop_test)
    
    scaler_yield = StandardScaler()
    X_yield_train_scaled = scaler_yield.fit_transform(X_yield_train)
    X_yield_test_scaled = scaler_yield.transform(X_yield_test)
    
    print("   Features scaled using StandardScaler")

    # Step 7: Train crop recommendation model
    print("\n🤖 STEP 7: Training Crop Recommendation Model...")
    crop_model = RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2
    )
    
    crop_model.fit(X_crop_train_scaled, y_crop_train)
    print("✅ Crop recommendation model trained successfully!")

    # Step 8: Train yield prediction model
    print("\n📈 STEP 8: Training Yield Prediction Model...")
    yield_model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2
    )
    
    yield_model.fit(X_yield_train_scaled, y_yield_train)
    print("✅ Yield prediction model trained successfully!")

    # Step 9: Evaluate models
    print("\n🎯 STEP 9: Evaluating model performance...")
    
    # Crop model evaluation
    y_crop_pred = crop_model.predict(X_crop_test_scaled)
    crop_accuracy = accuracy_score(y_crop_test, y_crop_pred)
    print(f"   Crop Recommendation Accuracy: {crop_accuracy * 100:.2f}%")
    
    # Yield model evaluation
    y_yield_pred = yield_model.predict(X_yield_test_scaled)
    yield_mae = mean_absolute_error(y_yield_test, y_yield_pred)
    yield_r2 = r2_score(y_yield_test, y_yield_pred)
    print(f"   Yield Prediction MAE: {yield_mae:.0f} kg/hectare")
    print(f"   Yield Prediction R² Score: {yield_r2:.3f}")

    # Step 10: Save models and encoders
    print("\n💾 STEP 10: Saving models and encoders...")
    try:
        # Save crop recommendation model
        joblib.dump(crop_model, 'crop_model.pkl')
        print("   ✅ crop_model.pkl saved")
        
        # Save yield prediction model
        joblib.dump(yield_model, 'yield_model.pkl')
        print("   ✅ yield_model.pkl saved")
        
        # Save label encoder
        joblib.dump(label_encoder, 'label_encoder.pkl')
        print("   ✅ label_encoder.pkl saved")
        
        # Save scalers
        joblib.dump(scaler_crop, 'scaler_crop.pkl')
        print("   ✅ scaler_crop.pkl saved")
        joblib.dump(scaler_yield, 'scaler_yield.pkl')
        print("   ✅ scaler_yield.pkl saved")
        
    except Exception as e:
        print(f"❌ Error saving files: {e}")
        return False

    # Step 11: Test saved models
    print("\n🧪 STEP 11: Testing saved models...")
    try:
        # Load models
        loaded_crop_model = joblib.load('crop_model.pkl')
        loaded_yield_model = joblib.load('yield_model.pkl')
        loaded_encoder = joblib.load('label_encoder.pkl')
        loaded_scaler_crop = joblib.load('scaler_crop.pkl')
        loaded_scaler_yield = joblib.load('scaler_yield.pkl')
        
        # Test prediction
        test_data = np.array([[90, 40, 40, 25, 80, 6.5, 200]])
        
        # Crop prediction
        test_scaled_crop = loaded_scaler_crop.transform(test_data)
        crop_pred = loaded_crop_model.predict(test_scaled_crop)
        predicted_crop = loaded_encoder.inverse_transform(crop_pred)[0]
        
        # Yield prediction
        test_scaled_yield = loaded_scaler_yield.transform(test_data)
        yield_pred = loaded_yield_model.predict(test_scaled_yield)[0]
        
        print(f"   Test prediction successful!")
        print(f"   Input: [N=90, P=40, K=40, temp=25, humidity=80, pH=6.5, rainfall=200]")
        print(f"   Predicted crop: {predicted_crop}")
        print(f"   Predicted yield: {yield_pred:.0f} kg/hectare")
        
    except Exception as e:
        print(f"❌ Error testing saved models: {e}")
        return False

    # Final summary
    print("\n" + "=" * 60)
    print("🎉 MODEL TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print(f"📁 Files created:")
    print(f"   • crop_model.pkl - Crop recommendation model")
    print(f"   • yield_model.pkl - Yield prediction model")
    print(f"   • label_encoder.pkl - Crop label encoder")
    print(f"   • scaler_crop.pkl - Scaler for crop model")
    print(f"   • scaler_yield.pkl - Scaler for yield model")
    print(f"\n🌾 Models can predict: {len(label_encoder.classes_)} different crops")
    print(f"🎯 Crop Accuracy: {crop_accuracy * 100:.2f}%")
    print(f"📈 Yield R² Score: {yield_r2:.3f}")
    print(f"📊 Yield MAE: {yield_mae:.0f} kg/hectare")
    print(f"\n🚀 Next: Run 'python app.py' to start the web application")
    
    return True

def check_model_files():
    """Check if all required model files exist"""
    print("\n🔍 Checking for existing model files...")
    required_files = ['crop_model.pkl', 'yield_model.pkl', 'label_encoder.pkl', 'scaler_crop.pkl', 'scaler_yield.pkl']
    all_exist = True
    
    for file in required_files:
        try:
            joblib.load(file)
            print(f"   ✅ {file} - Found")
        except:
            print(f"   ❌ {file} - Missing")
            all_exist = False
    
    return all_exist

if __name__ == "__main__":
    print("AgriYield Predictor - Advanced Model Training System")
    print("This script will:")
    print("1. Load the crop recommendation dataset")
    print("2. Create synthetic yield data")
    print("3. Train both crop recommendation AND yield prediction models")
    print("4. Save all models as .pkl files for the web app")
    print("-" * 60)
    
    # Check if files already exist
    if check_model_files():
        response = input("\nModel files already exist. Retrain? (y/n): ")
        if response.lower() != 'y':
            print("Exiting without retraining.")
            exit()
    
    # Train and save the models
    success = train_and_save_model()
    
    if success:
        print("\n✅ All models created successfully! You can now run the web application.")
    else:
        print("\n❌ Model training failed. Please check the error messages above.")