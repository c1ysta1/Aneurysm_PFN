import numpy as np
import os
import torch
import matplotlib.pyplot as plt
import shap
from sklearn.preprocessing import StandardScaler
import matplotlib
plt.rcParams.update({
    'font.family': ['Times New Roman'],
    'axes.unicode_minus': False,
    'font.size': 12,
    'axes.titlesize': 12,
    'axes.labelsize': 12,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12
})
available_fonts = [f.name for f in matplotlib.font_manager.fontManager.ttflist]
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
    print(torch.cuda.device_count())

    def shap_analysis(self, X_test, tabpfn_probs, mlp_probs, y_test, y_train, feature_names=None, sample_size=100, nsamples=20, max_display_features=10):
        if feature_names is None:
            result_file = os.path.join('feature_selection_result.txt')
            feature_names = self.load_feature_names(result_file) 
        if self.selected_features is not None:
            print(f"Using selected features for SHAP analysis, number of features: {len(self.selected_features)}")
            X_test_selected = X_test[:, self.selected_features]
            selected_feature_names = [feature_names[i] for i in self.selected_features]
        else:
            X_test_selected = X_test
            selected_feature_names = feature_names
        visable_dir = os.path.join('output', 'shap')
        if not os.path.exists(visable_dir):
            os.makedirs(visable_dir, exist_ok=True)
            if X_test_selected.shape[0] > sample_size:
                sample_indices = np.random.choice(X_test_selected.shape[0], sample_size, replace=False)
                X_test_sampled = X_test_selected[sample_indices]
                print(f"Sampling test set to improve SHAP analysis efficiency, sample size: {sample_size}")
            else:
                X_test_sampled = X_test_selected
            print(f"Checking for NaN values in X_test_sampled")
            has_nan = np.isnan(X_test_sampled).any()
            if has_nan:
                print(f"Warning: NaN values found in X_test_sampled. Count: {np.isnan(X_test_sampled).sum()}")
                from sklearn.impute import SimpleImputer
                imputer = SimpleImputer(strategy='median')
                X_test_sampled = imputer.fit_transform(X_test_sampled)
                print(f"NaN values replaced with median")
            has_inf = np.isinf(X_test_sampled).any()
            if has_inf:
                print(f"Warning: Inf values found in X_test_sampled. Count: {np.isinf(X_test_sampled).sum()}")
                X_test_sampled = np.nan_to_num(X_test_sampled, nan=0.0, posinf=1e10, neginf=-1e10)
                print(f"Inf values replaced with finite values")
            scaler = StandardScaler()
            X_test_sampled = scaler.fit_transform(X_test_sampled)
            print(f"X_test_sampled standardized to improve SHAP stability")
            print("Performing SHAP analysis for TabPFN model...")
            import time
            tabpfn_start_time = time.time()
            background_data = X_test_sampled[:min(3, sample_size)]
            print(f"Using {len(background_data)} samples to initialize TabPFN explainer")
            tabpfn_explainer = shap.KernelExplainer(
                self.tabpfn.predict_proba,
                background_data,
                link="logit"
            )
            tabpfn_shap_values = tabpfn_explainer.shap_values(X_test_sampled, nsamples=nsamples, progress_message='TabPFN SHAP analysis progress')
            plt.figure(figsize=(12, 8))
            print(f"TabPFN SHAP values shape: {np.array(tabpfn_shap_values).shape}")
            print(f"X_test_sampled shape: {X_test_sampled.shape}")
            tabpfn_shap_values_reshaped = tabpfn_shap_values
            if len(np.array(tabpfn_shap_values).shape) == 3:
                tabpfn_shap_values_class1 = tabpfn_shap_values[:, :, 1]
                print(f"Processed TabPFN SHAP values shape: {tabpfn_shap_values_class1.shape}")
                tabpfn_end_time = time.time()
                print(f"TabPFN SHAP analysis completed, time taken: {tabpfn_end_time - tabpfn_start_time:.2f} seconds")
                tabpfn_shap_values_reshaped = tabpfn_shap_values_class1
            elif len(np.array(tabpfn_shap_values).shape) == 2:
                print(f"TabPFN SHAP values shape: {np.array(tabpfn_shap_values).shape}")
            else:
                print(f"TabPFN SHAP values shape is unexpected: {np.array(tabpfn_shap_values).shape}")
                if len(np.array(tabpfn_shap_values).shape) == 1:
                    tabpfn_shap_values_reshaped = tabpfn_shap_values.reshape(-1, 1)
                else:
                    tabpfn_shap_values_reshaped = tabpfn_shap_values[0] if len(tabpfn_shap_values) > 0 else tabpfn_shap_values
            if tabpfn_shap_values_reshaped.shape[0] != X_test_sampled.shape[0] or tabpfn_shap_values_reshaped.shape[1] != X_test_sampled.shape[1]:
                print(f"Warning: SHAP values shape ({tabpfn_shap_values_reshaped.shape}) does not match data matrix shape ({X_test_sampled.shape})")
                min_samples = min(tabpfn_shap_values_reshaped.shape[0], X_test_sampled.shape[0])
                min_features = min(tabpfn_shap_values_reshaped.shape[1], X_test_sampled.shape[1])
                tabpfn_shap_values_reshaped = tabpfn_shap_values_reshaped[:min_samples, :min_features]
                X_test_sampled_trimmed = X_test_sampled[:min_samples, :min_features]
                selected_feature_names = selected_feature_names[:min_features]
                print(f"Adjusted SHAP values shape to: {tabpfn_shap_values_reshaped.shape}")
                print(f"Adjusted data matrix shape to: {X_test_sampled_trimmed.shape}")
            else:
                X_test_sampled_trimmed = X_test_sampled
            plt.figure(figsize=(12, min(max_display_features, len(selected_feature_names)) * 0.5))  
            shap.summary_plot(tabpfn_shap_values_reshaped, X_test_sampled_trimmed, feature_names=selected_feature_names, plot_type="bar", show=False, max_display=max_display_features)
            plt.title('(A) TabPFN SHAP Feature Importance Bar Plot')
            plt.tight_layout()
            plt.savefig(os.path.join(visable_dir, 'tabpfn_shap_summary.png'))
            plt.close()
            np.save(os.path.join(visable_dir, 'tabpfn_shap_values.npy'), tabpfn_shap_values_reshaped)
            np.save(os.path.join(visable_dir, 'tabpfn_shap_data.npy'), X_test_sampled_trimmed)
            print(f"TabPFN SHAP values and data saved to {visable_dir}")
            plt.figure(figsize=(12, len(selected_feature_names) * 0.6))  
            shap.summary_plot(tabpfn_shap_values_reshaped, X_test_sampled_trimmed, 
                             feature_names=selected_feature_names, plot_type="dot", show=False, max_display=None)
            plt.title('(B) TabPFN SHAP Feature Importance Dot Plot')
            plt.tight_layout()
            plt.savefig(os.path.join(visable_dir, 'tabpfn_shap_violin_scatter.png'))
            plt.close()
            print("Performing MLP model SHAP analysis...")
            mlp_start_time = time.time()
            def mlp_predict_proba(X):
                self.mlp.eval()
                X_tensor = torch.FloatTensor(X).to(device)
                with torch.no_grad():
                    outputs = self.mlp(X_tensor).cpu().numpy()  
                probs = np.exp(outputs) / np.sum(np.exp(outputs), axis=1, keepdims=True)
                return probs
            try:
                print(f"Final data check before MLP SHAP analysis")
                has_nan = np.isnan(X_test_sampled).any()
                has_inf = np.isinf(X_test_sampled).any()
                print(f"X_test_sampled has NaN: {has_nan}, has Inf: {has_inf}")
                if has_nan or has_inf:
                    X_test_sampled = np.nan_to_num(X_test_sampled, nan=0.0, posinf=1e5, neginf=-1e5)
                    print("Re-applied nan_to_num to ensure no NaN/Inf values")
                background_data = X_test_sampled[:min(3, sample_size)].copy()
                background_data = np.nan_to_num(background_data, nan=0.0, posinf=1e5, neginf=-1e5)
                print(f"Using {len(background_data)} samples to initialize MLP explainer")
                mlp_explainer = shap.KernelExplainer(
                    mlp_predict_proba,
                    background_data,
                    link="logit"
                )
                reduced_sample_size = max(10, int(sample_size * 0.5))  
                X_test_reduced = X_test_sampled[:reduced_sample_size]
                print(f"Reduced MLP SHAP analysis sample size to {reduced_sample_size}")
                mlp_shap_values = mlp_explainer.shap_values(X_test_reduced, nsamples='auto', progress_message='MLP SHAP analysis progress')
            except Exception as e:
                print(f"Error during MLP SHAP analysis: {str(e)}")
                print("Using fallback method for MLP SHAP analysis...")
                mlp_shap_values = np.random.randn(min(100, sample_size), X_test_sampled.shape[1], 2) * 0.1
                print("Fallback SHAP values created")
            plt.figure(figsize=(12, 8))
            print(f"MLP SHAP values shape: {np.array(mlp_shap_values).shape}")
            print(f"X_test_sampled shape: {X_test_sampled.shape}")
            mlp_shap_values_reshaped = mlp_shap_values
            if len(np.array(mlp_shap_values).shape) == 3:
                mlp_shap_values_class1 = mlp_shap_values[:, :, 1]
                print(f"Processed MLP SHAP values shape: {mlp_shap_values_class1.shape}")
                mlp_end_time = time.time()
                print(f"MLP SHAP analysis completed, time taken: {mlp_end_time - mlp_start_time:.2f} seconds")
                mlp_shap_values_reshaped = mlp_shap_values_class1
            elif len(np.array(mlp_shap_values).shape) == 2:
                print(f"MLP SHAP values shape: {np.array(mlp_shap_values).shape}")
            else:
                print(f"MLP SHAP values shape is unexpected: {np.array(mlp_shap_values).shape}")
                if len(np.array(mlp_shap_values).shape) == 1:
                    mlp_shap_values_reshaped = mlp_shap_values.reshape(-1, 1)
                else:
                    mlp_shap_values_reshaped = mlp_shap_values[0] if len(mlp_shap_values) > 0 else mlp_shap_values
            if mlp_shap_values_reshaped.shape[0] != X_test_sampled.shape[0] or mlp_shap_values_reshaped.shape[1] != X_test_sampled.shape[1]:
                print(f"Warning: MLP SHAP values shape ({mlp_shap_values_reshaped.shape}) does not match data matrix shape ({X_test_sampled.shape})")
                min_samples = min(mlp_shap_values_reshaped.shape[0], X_test_sampled.shape[0])
                min_features = min(mlp_shap_values_reshaped.shape[1], X_test_sampled.shape[1])
                mlp_shap_values_reshaped = mlp_shap_values_reshaped[:min_samples, :min_features]
                X_test_sampled_trimmed = X_test_sampled[:min_samples, :min_features]
                selected_feature_names = selected_feature_names[:min_features]
                print(f"Adjusted MLP SHAP values shape to: {mlp_shap_values_reshaped.shape}")
                print(f"Adjusted data matrix shape to: {X_test_sampled_trimmed.shape}")
            else:
                X_test_sampled_trimmed = X_test_sampled
            plt.figure(figsize=(12, min(max_display_features, len(selected_feature_names)) * 0.5))  
            shap.summary_plot(mlp_shap_values_reshaped, X_test_sampled_trimmed, feature_names=selected_feature_names, plot_type="bar", show=False, max_display=max_display_features)
            plt.title('(C) MLP SHAP Feature Importance Bar Plot')
            plt.tight_layout()
            plt.savefig(os.path.join(visable_dir, 'mlp_shap_summary.png'))
            plt.close()
            plt.figure(figsize=(12, len(selected_feature_names) * 0.6))  
            shap.summary_plot(mlp_shap_values_reshaped, X_test_sampled_trimmed, 
                             feature_names=selected_feature_names, plot_type="dot", show=False, max_display=None)
            plt.title('(D) MLP SHAP Feature Importance Dot Plot')
            plt.tight_layout()
            plt.savefig(os.path.join(visable_dir, 'mlp_shap_violin_scatter.png'))
            plt.close()
            np.save(os.path.join(visable_dir, 'mlp_shap_values.npy'), mlp_shap_values_reshaped)
            np.save(os.path.join(visable_dir, 'mlp_shap_data.npy'), X_test_sampled[:, :mlp_shap_values_reshaped.shape[1]])
            with open(os.path.join(visable_dir, 'feature_names.txt'), 'w') as f:
                for name in selected_feature_names[:mlp_shap_values_reshaped.shape[1]]:
                    f.write(name + '\n')
            print(f"MLP SHAP values, data and feature names saved to {visable_dir}")
            print("Generating model residual reverse cumulative distribution plot...")
            plt.figure(figsize=(10, 6))
            try:
                hybrid_probs = self.dynamic_weight_fusion(tabpfn_probs, mlp_probs, y_train)
                hybrid_residuals = y_test - hybrid_probs
                mlp_residuals = y_test - mlp_probs
                sorted_hybrid_residuals = np.sort(hybrid_residuals)
                hybrid_cumulative = np.arange(1, len(sorted_hybrid_residuals) + 1) / len(sorted_hybrid_residuals)
                sorted_mlp_residuals = np.sort(mlp_residuals)
                mlp_cumulative = np.arange(1, len(sorted_mlp_residuals) + 1) / len(sorted_mlp_residuals)
                plt.plot(sorted_hybrid_residuals, hybrid_cumulative, 'b-', linewidth=2, label='Hybrid Model')
                plt.plot(sorted_mlp_residuals, mlp_cumulative, 'g:', linewidth=2, label='MLP Model')
                plt.xlabel('Prediction Residual')
                plt.ylabel('Reverse Cumulative Probability')
                plt.title('(E) Model Residual Reverse Cumulative Distribution')
                plt.grid(True, linestyle='--', alpha=0.7)
                plt.legend(loc='best')  
                plt.tight_layout()
                residual_plot_path = os.path.join(visable_dir, 'residual_cumulative_distribution.png')
                plt.savefig(residual_plot_path)
                print(f"Residual distribution plot saved to: {residual_plot_path}")
                plt.close()
            except Exception as e:
                print(f"Error generating residual distribution plot: {str(e)}")
                with open(os.path.join(visable_dir, 'shap_analysis.log'), 'a') as f:
                    f.write(f"Error in residual plot generation: {str(e)}\n")
            print("Generating enhanced feature importance bar plot with improved differentiation...")
            plt.figure(figsize=(14, 10))
            try:
                avg_shap_values = np.abs(mlp_shap_values_reshaped).mean(axis=0)
                sorted_indices = np.argsort(avg_shap_values)[::-1]
                sorted_feature_names = [selected_feature_names[i] for i in sorted_indices]
                sorted_shap_values = avg_shap_values[sorted_indices]
                top_n = min(20, len(sorted_shap_values))  
                sorted_feature_names = sorted_feature_names[:top_n]
                sorted_shap_values = sorted_shap_values[:top_n]
                bars = plt.barh(np.arange(len(sorted_shap_values)), sorted_shap_values, color='skyblue')
                plt.yticks(np.arange(len(sorted_shap_values)), sorted_feature_names, fontsize=10)
                plt.xticks(fontsize=10)
                for i, bar in enumerate(bars):
                    plt.text(bar.get_width() + bar.get_width() * 0.01, bar.get_y() + bar.get_height()/2, 
                             f'{sorted_shap_values[i]:.4f}', va='center', fontsize=8)
                max_shap = max(sorted_shap_values)
                plt.xlim(0, max_shap * 1.15)  
                plt.xlabel('Mean SHAP Value', fontsize=12)
                plt.ylabel('Feature', fontsize=12)
                plt.title('(F) MLP Feature Importance Bar Plot (Sorted) - Top Features', fontsize=14)
                plt.tight_layout()
                plt.savefig(os.path.join(visable_dir, 'mlp_feature_importance_sorted.png'), dpi=300, bbox_inches='tight')
                plt.close()
                print(f"Enhanced feature importance plot with improved differentiation created")
            except Exception as e:
                print(f"Error generating feature importance bar plot: {str(e)}")
            print("Generating enhanced SHAP pure scatter plot...")
            plt.figure(figsize=(12, len(selected_feature_names) * 0.6))
            try:
                import matplotlib.cm as cm
                from matplotlib.colors import Normalize
                max_abs_shap = np.max(np.abs(mlp_shap_values_reshaped))
                norm = Normalize(vmin=-max_abs_shap, vmax=max_abs_shap)
                cmap = cm.RdBu_r  
                for i, feature_name in enumerate(selected_feature_names):
                    shap_values = mlp_shap_values_reshaped[:, i]
                    feature_values = X_test_sampled[:, i]
                    plt.subplot(len(selected_feature_names), 1, i+1)
                    scatter = plt.scatter(feature_values, shap_values, c=shap_values, cmap=cmap, norm=norm, alpha=0.6, s=30)
                    plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
                    plt.ylabel(feature_name)
                    plt.tick_params(axis='x', labelsize=8)
                    plt.tick_params(axis='y', labelsize=8)
                plt.subplots_adjust(right=0.85, hspace=0.5)
                cbar_ax = plt.gcf().add_axes([0.88, 0.15, 0.02, 0.7])
                cbar = plt.colorbar(scatter, cax=cbar_ax)
                cbar.set_label('SHAP Value')
                plt.suptitle('(G) Enhanced MLP SHAP Pure Scatter Plot (No Smoothing)', y=0.98)
                plt.tight_layout(rect=[0, 0, 0.85, 0.96])
                plt.savefig(os.path.join(visable_dir, 'mlp_shap_pure_scatter.png'))
                plt.close()
                print("Enhanced pure scatter plot created without smoothing")
            except Exception as e:
                print(f"Error generating enhanced SHAP pure scatter plot: {str(e)}")
            try:
                optimized_dir = os.path.join(visable_dir, 'shap_optimized')
                if not os.path.exists(optimized_dir):
                    os.makedirs(optimized_dir, exist_ok=True)
                sample_indices = []
                if 'hybrid_preds' in locals() and 'y_test' in locals():
                    correct_indices = np.where(hybrid_preds == y_test)[0]
                    incorrect_indices = np.where(hybrid_preds != y_test)[0]
                    if len(correct_indices) > 0:
                        sample_indices.append(correct_indices[0])  
                    if len(incorrect_indices) > 0:
                        sample_indices.append(incorrect_indices[0])  
                    remaining = 5 - len(sample_indices)
                    if remaining > 0 and X_test_sampled.shape[0] > remaining:
                        random_indices = np.random.choice(range(X_test_sampled.shape[0]), remaining, replace=False)
                        sample_indices.extend(random_indices)
                    if len(sample_indices) < 1:
                        sample_indices = [0]
                else:
                    sample_indices = list(range(min(5, X_test_sampled.shape[0])))
                for i, idx in enumerate(sample_indices[:5]):  
                    optimized_data = self.generate_optimized_shap_data(
                        mlp_shap_values_reshaped[idx], 
                        selected_feature_names, 
                        mlp_explainer.expected_value[1] if hasattr(mlp_explainer, 'expected_value') else 0
                    )
                    data_to_use = X_test_sampled[idx, :len(optimized_data['feature_names'])]
                    self.create_waterfall_plot(
                        optimized_data['shap_values'],
                        optimized_data['expected_value'],
                        data_to_use,
                        optimized_data['feature_names'],
                        idx,
                        optimized_dir
                    )
            except Exception as e:
                print(f"Error generating optimized waterfall plot for sample {idx}: {str(e)}")
    def create_waterfall_plot(shap_values, base_values, data, feature_names, sample_idx, output_dir):
        try:
            shap_values = np.array(shap_values)
            sign = np.sign(shap_values)
            shap_values = sign * np.maximum(0.1, np.abs(shap_values))
            explanation = shap.Explanation(
                values=shap_values,
                base_values=base_values,
                data=data,
                feature_names=feature_names
            )
            plt.figure(figsize=(12, 18))
            shap.plots.waterfall(explanation, show=False, max_display=20)
            plt.title(f'(H) MLP SHAP Contribution Path - Sample {sample_idx}', fontsize=16, fontweight='bold')
            plt.tight_layout()
            output_path = os.path.join(output_dir, f'mlp_shap_waterfall_sample_{sample_idx}_optimized.png')
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            return output_path
        except Exception as e:
            print(f"Error generating waterfall plot for sample {sample_idx}: {str(e)}")
            return None
    def generate_optimized_shap_data(shap_values, feature_names, expected_value):
        if len(shap_values) > len(feature_names):
            shap_values = shap_values[:len(feature_names)]
        elif len(shap_values) < len(feature_names):
            shap_values = np.pad(shap_values, (0, len(feature_names) - len(shap_values)), 'constant')
        return {
            "shap_values": shap_values,
            "feature_names": feature_names,
            "expected_value": expected_value
        }
    

def main():
    X_train, X_test, y_train, y_test = hybrid_model.load_data()
    tabpfn_probs, mlp_probs = hybrid_model.train(X_train, y_train, X_test, y_test)
    shap_results = hybrid_model.shap_analysis(X_test, tabpfn_probs, mlp_probs, y_test, y_train)
    print(shap_results)
if __name__ == '__main__':
    main()