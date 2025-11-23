import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, roc_curve, auc
import seaborn as sns
import os

class Visualization:
    def __init__(self, output_dir='/visualization'):
        self.output_dir = output_dir
        self._create_output_directories()
        
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def _create_output_directories(self):
        os.makedirs(self.output_dir, exist_ok=True)
    
    def plot_calibration_curve(self, y_true, y_prob, method_name='Model', n_bins=10, 
                             save_fig=True, figsize=(10, 8)):
        """
        Plot calibration curve
        
        Args:
            y_true: True labels
            y_prob: Predicted probabilities
            method_name: Method name
            n_bins: Number of bins
            save_fig: Whether to save the figure
            figsize: Figure size
            
        Returns:
            fig: Figure object
            ax: Axis object
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy='quantile')
        
        ax.plot([0, 1], [0, 1], "k:", label="Perfect calibration")
        ax.plot(prob_pred, prob_true, "s-", label=f"{method_name}")
        
        brier_score = brier_score_loss(y_true, y_prob)
        
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Fraction of positives")
        ax.set_title(f"{method_name} Calibration Curve\nBrier Score: {brier_score:.4f}")
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_fig:
            filename = f"calibration_curve_{method_name.lower().replace(' ', '_')}.png"
            filepath = os.path.join(self.output_dir, filename)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Calibration curve saved to: {filepath}")
        
        return fig, ax
    
    def plot_multiple_calibration_curves(self, y_true_dict, y_prob_dict, n_bins=10, save_fig=True, figsize=(12, 8)):
        """
        Plot multiple calibration curves for comparison
        
        Args:
            y_true_dict: {model_name: true_labels} dictionary
            y_prob_dict: {model_name: predicted_probabilities} dictionary
            n_bins: Number of bins
            save_fig: Whether to save the figure
            figsize: Figure size
            
        Returns:
            fig: Figure object
            ax: Axis object
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        ax.plot([0, 1], [0, 1], "k:", label="Perfect calibration", linewidth=2)
        
        colors = plt.cm.Set1(np.linspace(0, 1, len(y_prob_dict)))
        
        for i, (method_name, y_prob) in enumerate(y_prob_dict.items()):
            y_true = y_true_dict.get(method_name, list(y_true_dict.values())[0])
            
            prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy='quantile')
            brier_score = brier_score_loss(y_true, y_prob)
            
            ax.plot(prob_pred, prob_true, "o-", color=colors[i], 
                   label=f"{method_name} (Brier: {brier_score:.4f})", 
                   markersize=6, linewidth=2)
        
        ax.set_xlabel("Mean predicted probability", fontsize=12)
        ax.set_ylabel("Fraction of positives", fontsize=12)
        ax.set_title("Multiple Models Calibration Curves Comparison", fontsize=14, fontweight='bold')
        ax.legend(loc="lower right", fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_fig:
            filename = "multiple_calibration_curves.png"
            filepath = os.path.join(self.output_dir, filename)
            plt.savefig(filepath, dpi=600, bbox_inches='tight')
            print(f"Multiple calibration curves saved to: {filepath}")
        
        return fig, ax
    
    def plot_recalibration_comparison(self, y_true, y_prob_before, y_prob_after, 
                                   method_name='Model', n_bins=10, save_fig=True, 
                                   figsize=(12, 8)):
        """
        Plot recalibration comparison (before vs after)
        
        Args:
            y_true: True labels
            y_prob_before: Probabilities before calibration
            y_prob_after: Probabilities after calibration
            method_name: Method name
            n_bins: Number of bins
            save_fig: Whether to save the figure
            figsize: Figure size
            
        Returns:
            fig: Figure object
            ax: Axis object
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        ax.plot([0, 1], [0, 1], "k:", label="Perfect calibration", linewidth=2)
        
        prob_true_before, prob_pred_before = calibration_curve(y_true, y_prob_before, 
                                                             n_bins=n_bins, strategy='quantile')
        prob_true_after, prob_pred_after = calibration_curve(y_true, y_prob_after, 
                                                           n_bins=n_bins, strategy='quantile')
        
        brier_before = brier_score_loss(y_true, y_prob_before)
        brier_after = brier_score_loss(y_true, y_prob_after)
        improvement = brier_before - brier_after
        
        ax.plot(prob_pred_before, prob_true_before, "s--", color='red', 
               label=f"Before calibration (Brier: {brier_before:.4f})", markersize=6, linewidth=2)
        ax.plot(prob_pred_after, prob_true_after, "o-", color='blue', 
               label=f"After calibration (Brier: {brier_after:.4f})", markersize=6, linewidth=2)
        
        ax.set_xlabel("Mean predicted probability", fontsize=12)
        ax.set_ylabel("Fraction of positives", fontsize=12)
        ax.set_title(f"{method_name} Recalibration Comparison\nBrier Improvement: {improvement:.4f}", 
                   fontsize=14, fontweight='bold')
        ax.legend(loc="lower right", fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_fig:
            filename = f"recalibration_comparison_{method_name.lower().replace(' ', '_')}.png"
            filepath = os.path.join(self.output_dir, filename)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Recalibration comparison plot saved to: {filepath}")
        
        return fig, ax
    
    def plot_decision_curve(self, y_true, y_prob, method_name='Model', 
                          cost_benefit_ratio=0.1, save_fig=True, figsize=(10, 8)):
        """
        Plot decision curve analysis
        
        Args:
            y_true: True labels
            y_prob: Predicted probabilities
            method_name: Method name
            cost_benefit_ratio: Cost-benefit ratio
            save_fig: Whether to save the figure
            figsize: Figure size
            
        Returns:
            fig: Figure object
            ax: Axis object
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        thresholds = np.linspace(0, 1, 101)
        net_benefits = []
        
        n_pos = np.sum(y_true == 1)
        n_total = len(y_true)
        
        for threshold in thresholds:
            y_pred = (y_prob >= threshold).astype(int)
            
            true_positives = np.sum((y_true == 1) & (y_pred == 1))
            false_positives = np.sum((y_true == 0) & (y_pred == 1))
            
            net_benefit = (true_positives / n_total) - (false_positives / n_total) * (cost_benefit_ratio / (1 - cost_benefit_ratio))
            net_benefits.append(net_benefit)
        
        treat_all_net_benefit = (n_pos / n_total) - ((n_total - n_pos) / n_total) * (cost_benefit_ratio / (1 - cost_benefit_ratio))
        treat_none_net_benefit = 0
        
        ax.plot(thresholds, net_benefits, 'b-', label=method_name, linewidth=2)
        ax.plot(thresholds, [treat_all_net_benefit] * len(thresholds), 'k--', 
               label='Treat all', linewidth=1.5)
        ax.plot(thresholds, [treat_none_net_benefit] * len(thresholds), 'k:', 
               label='Treat none', linewidth=1.5)
        
        ax.set_xlabel("Decision threshold", fontsize=12)
        ax.set_ylabel("Net benefit", fontsize=12)
        ax.set_title(f"{method_name} Decision Curve Analysis (Cost-benefit ratio: {cost_benefit_ratio})", 
                   fontsize=14, fontweight='bold')
        ax.legend(loc="upper right", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 1])
        
        plt.tight_layout()
        
        if save_fig:
            filename = f"decision_curve_{method_name.lower().replace(' ', '_')}.png"
            filepath = os.path.join(self.output_dir, filename)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Decision curve saved to: {filepath}")
        
        return fig, ax
    
    def plot_roc_curve(self, y_true, y_prob, method_name='Model', save_fig=True, 
                      figsize=(10, 8)):
        """
        Plot ROC curve
        
        Args:
            y_true: True labels
            y_prob: Predicted probabilities
            method_name: Method name
            save_fig: Whether to save the figure
            figsize: Figure size
            
        Returns:
            fig: Figure object
            ax: Axis object
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        
        ax.plot(fpr, tpr, 'b-', label=f'{method_name} (AUC = {roc_auc:.2f})', linewidth=2)
        ax.plot([0, 1], [0, 1], 'k--', label='Random classifier', linewidth=1.5)
        
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title(f'{method_name} ROC Curve', fontsize=14, fontweight='bold')
        ax.legend(loc="lower right", fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_fig:
            filename = f"roc_curve_{method_name.lower().replace(' ', '_')}.png"
            filepath = os.path.join(self.output_dir, filename)
            plt.savefig(filepath, dpi=600, bbox_inches='tight')
            print(f"ROC curve saved to: {filepath}")
        
        return fig, ax
    
    def plot_probability_distribution(self, y_true, y_prob, method_name='Model', 
                                    save_fig=True, figsize=(10, 6)):
        """
        Plot probability distribution histogram
        
        Args:
            y_true: True labels
            y_prob: Predicted probabilities
            method_name: Method name
            save_fig: Whether to save the figure
            figsize: Figure size
            
        Returns:
            fig: Figure object
            ax: Axis object
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        prob_class0 = y_prob[y_true == 0]
        prob_class1 = y_prob[y_true == 1]
        
        ax.hist(prob_class0, bins=20, alpha=0.7, label='Class 0', color='red', 
               edgecolor='black', density=True)
        ax.hist(prob_class1, bins=20, alpha=0.7, label='Class 1', color='blue', 
               edgecolor='black', density=True)
        
        ax.set_xlabel('Predicted probability', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.set_title(f'{method_name} Probability Distribution', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_fig:
            filename = f"probability_distribution_{method_name.lower().replace(' ', '_')}.png"
            filepath = os.path.join(self.output_dir, filename)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Probability distribution plot saved to: {filepath}")
        
        return fig, ax
    
    def create_comprehensive_report(self, y_true, y_prob_dict, method_names=None, 
                                  save_fig=True, figsize_multiplier=1.0):
        """
        Create comprehensive performance report (includes multiple charts)
        
        Args:
            y_true: True labels
            y_prob_dict: {method_name: predicted_probabilities} dictionary
            method_names: List of method names
            save_fig: Whether to save the figure
            figsize_multiplier: Figure size multiplier
            
        Returns:
            fig: Figure object
        """
        if method_names is None:
            method_names = list(y_prob_dict.keys())
        
        n_methods = len(method_names)
        
        fig = plt.figure(figsize=(16 * figsize_multiplier, 12 * figsize_multiplier))
        
        gs = fig.add_gridspec(2, 3)
        
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        ax3 = fig.add_subplot(gs[0, 2])
        ax4 = fig.add_subplot(gs[1, 0])
        
        colors = plt.cm.Set1(np.linspace(0, 1, n_methods))
        
        for i, method_name in enumerate(method_names):
            y_prob = y_prob_dict[method_name]
            
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            roc_auc = auc(fpr, tpr)
            ax1.plot(fpr, tpr, color=colors[i], label=f'{method_name} (AUC={roc_auc:.3f})', linewidth=2)
            
            prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy='quantile')
            ax2.plot(prob_pred, prob_true, 'o-', color=colors[i], label=method_name, markersize=4)
            
            prob_class0 = y_prob[y_true == 0]
            prob_class1 = y_prob[y_true == 1]
            ax3.hist(prob_class0, bins=20, alpha=0.5, color=colors[i], 
                    label=f'{method_name} - Class 0', density=True)
            ax3.hist(prob_class1, bins=20, alpha=0.5, color=colors[i], 
                    label=f'{method_name} - Class 1', density=True)
        
        ax1.plot([0, 1], [0, 1], 'k--', alpha=0.5)
        ax1.set_xlabel('False Positive Rate')
        ax1.set_ylabel('True Positive Rate')
        ax1.set_title('ROC Curve')
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)
        
        ax2.plot([0, 1], [0, 1], 'k--', alpha=0.5)
        ax2.set_xlabel('Mean predicted probability')
        ax2.set_ylabel('Fraction of positives')
        ax2.set_title('Calibration Curve')
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)
        
        ax3.set_xlabel('Predicted probability')
        ax3.set_ylabel('Density')
        ax3.set_title('Probability Distribution')
        ax3.legend(fontsize=8)
        ax3.grid(True, alpha=0.3)
        
        brier_scores = []
        for method_name in method_names:
            y_prob = y_prob_dict[method_name]
            brier_score = brier_score_loss(y_true, y_prob)
            brier_scores.append(brier_score)
        
        ax4.bar(method_names, brier_scores, color=colors[:n_methods])
        ax4.set_ylabel('Brier Score')
        ax4.set_title('Brier Score Comparison')
        ax4.tick_params(axis='x', rotation=45)
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_fig:
            filename = "comprehensive_performance_report.png"
            filepath = os.path.join(self.output_dir, filename)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Comprehensive performance report saved to: {filepath}")
        
        return fig