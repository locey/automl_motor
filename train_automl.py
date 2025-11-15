"""
IPMSM Motor Parameter Prediction using H2O AutoML
Enhanced with real-time progress display
"""

import os
import sys
import time
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import h2o
from h2o.automl import H2OAutoML

# Force unbuffered output
sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)
sys.stderr = os.fdopen(sys.stderr.fileno(), 'w', buffering=1)

# Set plotting style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Configuration
DATA_PATH = 'data/A_V4_1500_normalized.csv'
RESULTS_DIR = 'results'
MODELS_DIR = 'models'
RANDOM_SEED = 42

# Input features
INPUT_FEATURES = [
    'ZR2(mm)', 'ZX2(mm)', 'ZX4(mm)', 'ZX5(mm)', 'ZX6(mm)', 'ZX8(mm)',
    'ZY2(mm)', 'ZY3(mm)', 'ZY7(mm)', 'ZY8(mm)', 'ZY9(mm)',
    'd1(mm)', 'd2(mm)', 'd3(mm)', 'd5(mm)', 'd6(mm)', 'd7(mm)',
    'thet1(deg)', 'thet2(deg)', 'thet4(deg)', 'thet6(deg)'
]

# Output targets
OUTPUT_TARGETS = ['Torque', 'pkavg', 'avgCoreLoss(mW)']

# AutoML configuration - limit time for faster testing
MAX_RUNTIME_SECS = 600  # 10 minutes per target
MAX_MODELS = 30


def log(message):
    """Print with timestamp and flush"""
    timestamp = time.strftime("%H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


def load_data():
    """Load and prepare the dataset"""
    log("=" * 80)
    log("Loading dataset...")
    log("=" * 80)
    
    df = pd.read_csv(DATA_PATH)
    log(f"Dataset shape: {df.shape}")
    log(f"Samples: {len(df)}, Features: {len(INPUT_FEATURES)}, Targets: {len(OUTPUT_TARGETS)}")
    
    missing = df.isnull().sum()
    if missing.any():
        log(f"WARNING: Missing values detected")
    else:
        log("No missing values")
    
    log("=" * 80)
    return df


def split_data(df, test_size=0.2, val_size=0.1):
    """Split data"""
    log("Splitting data...")
    
    train_val_df, test_df = train_test_split(df, test_size=test_size, random_state=RANDOM_SEED)
    train_df, val_df = train_test_split(train_val_df, test_size=val_size/(1-test_size), random_state=RANDOM_SEED)
    
    log(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    log("=" * 80)
    
    return train_df, val_df, test_df


def train_automl_model(train_df, val_df, target_name, target_idx, total_targets):
    """Train H2O AutoML model"""
    log("=" * 80)
    log(f"Training AutoML for target {target_idx}/{total_targets}: {target_name}")
    log("=" * 80)
    
    start_time = time.time()
    
    # Convert to H2O frames
    log("Converting to H2O frames...")
    train_h2o = h2o.H2OFrame(train_df[INPUT_FEATURES + [target_name]])
    val_h2o = h2o.H2OFrame(val_df[INPUT_FEATURES + [target_name]])
    log("Conversion complete")
    
    # Clean target name
    clean_target_name = target_name.replace('(', '_').replace(')', '_').replace(' ', '_')
    
    # Initialize AutoML
    log(f"Initializing AutoML (max {MAX_RUNTIME_SECS}s, max {MAX_MODELS} models)...")
    log("This will take several minutes. H2O output below:")
    log("-" * 80)
    
    aml = H2OAutoML(
        max_runtime_secs=MAX_RUNTIME_SECS,
        max_models=MAX_MODELS,
        seed=RANDOM_SEED,
        project_name=f"IPMSM_{clean_target_name}",
        sort_metric="RMSE",
        nfolds=5,
        keep_cross_validation_predictions=True
    )
    
    # Train
    aml.train(
        x=INPUT_FEATURES,
        y=target_name,
        training_frame=train_h2o,
        validation_frame=val_h2o
    )
    
    train_duration = time.time() - start_time
    
    # Get results
    log("-" * 80)
    log(f"Training complete! Duration: {train_duration/60:.2f} minutes")
    
    lb = aml.leaderboard
    log(f"Total models trained: {len(lb)}")
    
    best_model = aml.leader
    best_perf = best_model.model_performance(val_h2o)
    
    log(f"Best model: {best_model.model_id}")
    log(f"  Validation RMSE: {best_perf.rmse():.6f}")
    log(f"  Validation R2: {best_perf.r2():.6f}")
    log("=" * 80)
    
    return aml, best_model


def evaluate_model(model, test_df, target_name):
    """Evaluate model"""
    log(f"Evaluating {target_name}...")
    
    test_h2o = h2o.H2OFrame(test_df[INPUT_FEATURES + [target_name]])
    predictions_h2o = model.predict(test_h2o)
    predictions = predictions_h2o.as_data_frame()['predict'].values
    actual = test_df[target_name].values
    
    rmse = np.sqrt(mean_squared_error(actual, predictions))
    mae = mean_absolute_error(actual, predictions)
    r2 = r2_score(actual, predictions)
    
    mask = actual != 0
    mape = np.mean(np.abs((actual[mask] - predictions[mask]) / actual[mask])) * 100
    
    log(f"Test Performance:")
    log(f"  RMSE: {rmse:.6f}")
    log(f"  MAE: {mae:.6f}")
    log(f"  R2: {r2:.6f}")
    log(f"  MAPE: {mape:.2f}%")
    
    return {
        'predictions': predictions,
        'actual': actual,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'mape': mape
    }


def plot_results(results_dict):
    """Create visualizations"""
    log("=" * 80)
    log("Generating plots...")
    
    # Main error plot
    fig = plt.figure(figsize=(18, 12))
    
    for idx, target in enumerate(OUTPUT_TARGETS):
        results = results_dict[target]
        actual = results['actual']
        predictions = results['predictions']
        errors = predictions - actual
        
        # Predicted vs Actual
        ax1 = plt.subplot(3, 3, idx * 3 + 1)
        ax1.scatter(actual, predictions, alpha=0.5, s=20, edgecolors='k', linewidth=0.5)
        min_val = min(actual.min(), predictions.min())
        max_val = max(actual.max(), predictions.max())
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect')
        ax1.set_xlabel('Actual', fontweight='bold')
        ax1.set_ylabel('Predicted', fontweight='bold')
        ax1.set_title(f'{target}\nPredicted vs Actual', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        r2_text = f'R² = {results["r2"]:.4f}\nRMSE = {results["rmse"]:.4f}'
        ax1.text(0.98, 0.02, r2_text, transform=ax1.transAxes, fontsize=9,
                verticalalignment='bottom', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # Error distribution
        ax2 = plt.subplot(3, 3, idx * 3 + 2)
        ax2.hist(errors, bins=30, alpha=0.7, color='steelblue', edgecolor='black')
        ax2.axvline(x=0, color='r', linestyle='--', lw=2)
        ax2.set_xlabel('Error', fontweight='bold')
        ax2.set_ylabel('Frequency', fontweight='bold')
        ax2.set_title(f'{target}\nError Distribution', fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Residual plot
        ax3 = plt.subplot(3, 3, idx * 3 + 3)
        ax3.scatter(predictions, errors, alpha=0.5, s=20, edgecolors='k', linewidth=0.5)
        ax3.axhline(y=0, color='r', linestyle='--', lw=2)
        ax3.set_xlabel('Predicted', fontweight='bold')
        ax3.set_ylabel('Residuals', fontweight='bold')
        ax3.set_title(f'{target}\nResidual Plot', fontweight='bold')
        ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'prediction_errors.png'), dpi=300, bbox_inches='tight')
    plt.close()
    log("Saved: prediction_errors.png")
    
    # Comparison plot
    fig2, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    targets_list = list(results_dict.keys())
    r2_scores = [results_dict[t]['r2'] for t in targets_list]
    rmse_scores = [results_dict[t]['rmse'] for t in targets_list]
    
    axes[0].bar(range(len(targets_list)), r2_scores, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    axes[0].set_xticks(range(len(targets_list)))
    axes[0].set_xticklabels(targets_list, rotation=15, ha='right')
    axes[0].set_ylabel('R² Score', fontweight='bold')
    axes[0].set_title('R² Comparison', fontweight='bold')
    axes[0].set_ylim([0, 1])
    axes[0].grid(True, alpha=0.3, axis='y')
    for i, v in enumerate(r2_scores):
        axes[0].text(i, v + 0.02, f'{v:.4f}', ha='center', va='bottom', fontweight='bold')
    
    axes[1].bar(range(len(targets_list)), rmse_scores, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    axes[1].set_xticks(range(len(targets_list)))
    axes[1].set_xticklabels(targets_list, rotation=15, ha='right')
    axes[1].set_ylabel('RMSE', fontweight='bold')
    axes[1].set_title('RMSE Comparison', fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')
    for i, v in enumerate(rmse_scores):
        axes[1].text(i, v + max(rmse_scores)*0.02, f'{v:.4f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'model_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    log("Saved: model_comparison.png")
    log("=" * 80)


def save_summary(results_dict):
    """Save results summary"""
    log("Saving summary...")
    
    summary_data = []
    for target, results in results_dict.items():
        summary_data.append({
            'Target': target,
            'RMSE': results['rmse'],
            'MAE': results['mae'],
            'R²': results['r2'],
            'MAPE (%)': results['mape']
        })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(os.path.join(RESULTS_DIR, 'performance_summary.csv'), index=False)
    
    with open(os.path.join(RESULTS_DIR, 'training_report.txt'), 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("IPMSM Motor AutoML Training Report\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Data: {DATA_PATH}\n")
        f.write(f"Features: {len(INPUT_FEATURES)}\n")
        f.write(f"Targets: {len(OUTPUT_TARGETS)}\n\n")
        f.write("=" * 80 + "\n")
        f.write("Performance Summary\n")
        f.write("=" * 80 + "\n\n")
        f.write(summary_df.to_string(index=False))
        f.write("\n")
    
    log("=" * 80)
    log("FINAL RESULTS:")
    log("=" * 80)
    print(summary_df.to_string(index=False), flush=True)
    log("=" * 80)


def main():
    """Main function"""
    overall_start = time.time()
    
    log("=" * 80)
    log("IPMSM Motor AutoML Training Pipeline")
    log("=" * 80)
    log(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 80)
    
    # Create directories
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Initialize H2O
    log("Initializing H2O...")
    h2o.init(max_mem_size="8G", verbose=False)
    h2o.no_progress()  # Disable progress bars that might cause issues
    log("H2O ready")
    log("=" * 80)
    
    try:
        # Load and split data
        df = load_data()
        train_df, val_df, test_df = split_data(df)
        
        # Train models
        models = {}
        results = {}
        total_targets = len(OUTPUT_TARGETS)
        
        for idx, target in enumerate(OUTPUT_TARGETS, 1):
            log(f"\n{'='*80}")
            log(f"PROGRESS: Target {idx}/{total_targets}")
            log(f"{'='*80}\n")
            
            aml, best_model = train_automl_model(train_df, val_df, target, idx, total_targets)
            models[target] = best_model
            
            results[target] = evaluate_model(best_model, test_df, target)
            
            # Save model
            model_path = h2o.save_model(model=best_model, path=MODELS_DIR, force=True)
            log(f"Model saved: {model_path}")
        
        # Generate plots and summary
        plot_results(results)
        save_summary(results)
        
        overall_duration = time.time() - overall_start
        
        log("=" * 80)
        log("TRAINING COMPLETED SUCCESSFULLY!")
        log("=" * 80)
        log(f"Total time: {overall_duration/60:.2f} minutes")
        log(f"Results: {RESULTS_DIR}/")
        log(f"Models: {MODELS_DIR}/")
        log("=" * 80)
        
    except Exception as e:
        log(f"ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        
    finally:
        log("Shutting down H2O...")
        h2o.cluster().shutdown()
        log("Done!")


if __name__ == "__main__":
    main()
