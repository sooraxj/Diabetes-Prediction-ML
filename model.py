import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder, StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import tkinter as tk
from tkinter import scrolledtext

model = None
X_train, X_test, y_train, y_test = None, None, None, None
label_encoders = {}  # Reused for unseen data
scaler = None
current_algorithm = "Logistic Regression"

def preprocess_data(df, target_column):
    global X_train, X_test, y_train, y_test, label_encoders, scaler
    df = df.dropna()

    # Encode all categorical columns
    label_encoders.clear()  # Clear previous encoders
    for col in df.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")

    X = df.drop(target_column, axis=1)
    y = df[target_column]
    
    # Scale features for algorithms that require it
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
    
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    return df

def train_model(algorithm="Logistic Regression"):
    global model, current_algorithm
    current_algorithm = algorithm
    
    if algorithm == "Logistic Regression":
        model = LogisticRegression(random_state=42)
    elif algorithm == "Random Forest":
        model = RandomForestClassifier(n_estimators=100, random_state=42)
    elif algorithm == "SVM":
        model = SVC(kernel='rbf', random_state=42)
    elif algorithm == "KNN":
        model = KNeighborsClassifier(n_neighbors=5)
    elif algorithm == "Decision Tree":
        model = DecisionTreeClassifier(random_state=42)
    elif algorithm == "Naive Bayes":
        model = GaussianNB()
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    
    model.fit(X_train, y_train)
    return model.score(X_test, y_test)

def plot_correlation(df):
    df_encoded = df.copy()

    # Encode strings for plotting
    for col in df_encoded.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col])

    plt.figure(figsize=(10, 6))
    sns.heatmap(df_encoded.corr(), annot=True, cmap='coolwarm', center=0)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.show()

def plot_graphs(df, graph_type, target_column):
    """Plot different types of graphs based on selection"""
    df_encoded = df.copy()
    
    # Encode strings for plotting
    for col in df_encoded.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col])
    
    if graph_type == "Distribution Plot":
        # Plot distribution of all numeric features
        numeric_cols = df_encoded.select_dtypes(include=[np.number]).columns
        n_cols = min(3, len(numeric_cols))
        n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
        if n_rows == 1:
            axes = [axes] if n_cols == 1 else axes
        else:
            axes = axes.flatten()
        
        for i, col in enumerate(numeric_cols[:len(axes)]):
            if target_column in df_encoded.columns:
                for target_val in df_encoded[target_column].unique():
                    subset = df_encoded[df_encoded[target_column] == target_val]
                    axes[i].hist(subset[col], alpha=0.7, label=f'Target={target_val}', bins=20)
                axes[i].legend()
            else:
                axes[i].hist(df_encoded[col], bins=20)
            axes[i].set_title(f'Distribution of {col}')
            axes[i].set_xlabel(col)
            axes[i].set_ylabel('Frequency')
        
        # Hide empty subplots
        for i in range(len(numeric_cols), len(axes)):
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    elif graph_type == "Box Plot":
        # Box plots for numeric features
        numeric_cols = df_encoded.select_dtypes(include=[np.number]).columns
        numeric_cols = [col for col in numeric_cols if col != target_column]
        
        n_cols = min(3, len(numeric_cols))
        n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
        if n_rows == 1:
            axes = [axes] if n_cols == 1 else axes
        else:
            axes = axes.flatten()
        
        for i, col in enumerate(numeric_cols[:len(axes)]):
            if target_column in df_encoded.columns:
                df_encoded.boxplot(column=col, by=target_column, ax=axes[i])
            else:
                df_encoded.boxplot(column=col, ax=axes[i])
            axes[i].set_title(f'Box Plot of {col}')
            axes[i].set_xlabel('Target' if target_column in df_encoded.columns else col)
            axes[i].set_ylabel(col)
        
        # Hide empty subplots
        for i in range(len(numeric_cols), len(axes)):
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    elif graph_type == "Scatter Plot":
        # Scatter plots between features and target
        numeric_cols = df_encoded.select_dtypes(include=[np.number]).columns
        numeric_cols = [col for col in numeric_cols if col != target_column]
        
        if len(numeric_cols) >= 2:
            n_plots = min(6, len(numeric_cols))
            n_cols = min(3, n_plots)
            n_rows = (n_plots + n_cols - 1) // n_cols
            
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
            if n_rows == 1:
                axes = [axes] if n_cols == 1 else axes
            else:
                axes = axes.flatten()
            
            for i in range(n_plots):
                col = numeric_cols[i]
                if target_column in df_encoded.columns:
                    scatter = axes[i].scatter(df_encoded[col], df_encoded[target_column], 
                                            c=df_encoded[target_column], cmap='viridis', alpha=0.6)
                    axes[i].set_ylabel(target_column)
                else:
                    # If no target, plot against index
                    axes[i].scatter(df_encoded[col], range(len(df_encoded)), alpha=0.6)
                    axes[i].set_ylabel('Index')
                
                axes[i].set_xlabel(col)
                axes[i].set_title(f'Scatter Plot: {col} vs {target_column if target_column in df_encoded.columns else "Index"}')
            
            # Hide empty subplots
            for i in range(n_plots, len(axes)):
                axes[i].axis('off')
            
            plt.tight_layout()
            plt.show()
        else:
            plt.figure(figsize=(8, 6))
            plt.text(0.5, 0.5, 'Need at least 2 numeric columns for scatter plot', 
                    ha='center', va='center', transform=plt.gca().transAxes)
            plt.title('Scatter Plot')
            plt.show()
    
    elif graph_type == "Feature Importance":
        # Only show if we have a trained model and it supports feature importance
        if model is not None and hasattr(model, 'feature_importances_'):
            feature_names = X_train.columns
            importances = model.feature_importances_
            
            plt.figure(figsize=(10, 6))
            indices = np.argsort(importances)[::-1]
            
            plt.bar(range(len(importances)), importances[indices])
            plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45)
            plt.title(f'Feature Importance ({current_algorithm})')
            plt.xlabel('Features')
            plt.ylabel('Importance')
            plt.tight_layout()
            plt.show()
        elif model is not None and hasattr(model, 'coef_'):
            # For linear models, show coefficients
            feature_names = X_train.columns
            coef = model.coef_[0] if len(model.coef_.shape) > 1 else model.coef_
            
            plt.figure(figsize=(10, 6))
            indices = np.argsort(np.abs(coef))[::-1]
            
            plt.bar(range(len(coef)), coef[indices])
            plt.xticks(range(len(coef)), [feature_names[i] for i in indices], rotation=45)
            plt.title(f'Feature Coefficients ({current_algorithm})')
            plt.xlabel('Features')
            plt.ylabel('Coefficient Value')
            plt.tight_layout()
            plt.show()
        else:
            plt.figure(figsize=(8, 6))
            plt.text(0.5, 0.5, 'Feature importance not available for this algorithm.\nPlease train a model first.', 
                    ha='center', va='center', transform=plt.gca().transAxes)
            plt.title('Feature Importance')
            plt.show()

def show_classification_report():
    if model is None:
        raise ValueError("No model has been trained. Please train a model first.")
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)
    
    # Get algorithm code/parameters
    algorithm_info = f"Algorithm: {current_algorithm}\n"
    algorithm_info += f"Model Details: {str(model)}\n"
    
    result_text = f"{algorithm_info}\nClassification Report:\n{report}\n\nConfusion Matrix:\n{matrix}"

    # Create a popup window to display the result
    result_window = tk.Toplevel()
    result_window.title("Result Analysis")
    result_window.geometry("600x500")

    text_widget = scrolledtext.ScrolledText(result_window, wrap=tk.WORD, font=("Courier", 10))
    text_widget.pack(expand=True, fill="both", padx=10, pady=10)
    text_widget.insert(tk.END, result_text)
    text_widget.config(state="disabled")

def predict_unseen(unseen_df):
    if model is None:
        raise ValueError("No model has been trained. Please train a model first.")
    if scaler is None:
        raise ValueError("Scaler not initialized. Please preprocess data first.")
    
    # Validate input columns
    expected_columns = set(X_train.columns)
    input_columns = set(unseen_df.columns)
    if expected_columns != input_columns:
        missing = expected_columns - input_columns
        extra = input_columns - expected_columns
        error_msg = ""
        if missing:
            error_msg += f"Missing columns: {', '.join(missing)}\n"
        if extra:
            error_msg += f"Unexpected columns: {', '.join(extra)}"
        raise ValueError(f"Input data does not match expected columns.\n{error_msg}")
    
    # Create a copy to avoid modifying input
    unseen_df = unseen_df.copy()
    
    # Encode categorical columns and validate numerical columns
    for col in unseen_df.columns:
        if col in label_encoders:
            valid_values = list(label_encoders[col].classes_)
            if not all(val in valid_values for val in unseen_df[col]):
                invalid_values = [val for val in unseen_df[col] if val not in valid_values]
                raise ValueError(f"Invalid categorical value(s) for {col}: {', '.join(map(str, invalid_values))}. Expected: {', '.join(map(str, valid_values))}")
            unseen_df[col] = label_encoders[col].transform(unseen_df[col])
        else:
            try:
                unseen_df[col] = unseen_df[col].astype(float)
            except ValueError as e:
                raise ValueError(f"Invalid numerical value for {col}: {str(e)}")
    
    # Scale the features
    unseen_scaled = scaler.transform(unseen_df)
    unseen_df = pd.DataFrame(unseen_scaled, columns=unseen_df.columns)
    
    # Make prediction
    prediction = model.predict(unseen_df)
    return [f"{pred} - Diabetes Detected" if pred == 1 else f"{pred} - No Diabetes" for pred in prediction]