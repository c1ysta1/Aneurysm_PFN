import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.calibration import calibration_curve

class WeightFusion:
    def __init__(self, tabpfn_weight_base=0.6, mlp_weight_base=0.4):
        self.tabpfn_weight_base = tabpfn_weight_base
        self.mlp_weight_base = mlp_weight_base

    def optimize_fusion_weights(self, X_val, y_val, tabpfn_probs_val, mlp_probs_val):   
        weight_candidates = np.linspace(0.1, 0.9, 17)
        best_score = -np.inf
        best_weights = (self.tabpfn_weight_base, self.mlp_weight_base)
        for tabpfn_w in weight_candidates:
            mlp_w = 1.0 - tabpfn_w
            hybrid_probs = tabpfn_w * tabpfn_probs_val + mlp_w * mlp_probs_val
            try:
                auc_score = roc_auc_score(y_val, hybrid_probs)
                brier_score = brier_score_loss(y_val, hybrid_probs)
                combined_score = 0.7 * auc_score + 0.3 * (1 - brier_score)
                if combined_score > best_score:
                    best_score = combined_score
                    best_weights = (tabpfn_w, mlp_w)
            except Exception as e:
                continue
        print(f"Optimal weight combination: TabPFN={best_weights[0]:.3f}, MLP={best_weights[1]:.3f}")
        print(f"Optimal comprehensive score: {best_score:.4f}")
        
        return best_weights
    
    def dynamic_weight_fusion(self, tabpfn_probs, mlp_probs, y_train, optimized_weights=None):
        class_1_prior = np.sum(y_train == 1) / len(y_train)
        
        if optimized_weights is not None:
            tabpfn_base, mlp_base = optimized_weights
        else:
            tabpfn_base = self.tabpfn_weight_base
            mlp_base = self.mlp_weight_base
        
        tabpfn_weights = np.full_like(tabpfn_probs, tabpfn_base)
        mlp_weights = np.full_like(mlp_probs, mlp_base)
        
        tabpfn_confident = (tabpfn_probs > 0.8) | (tabpfn_probs < 0.2)
        mlp_confident = (mlp_probs > 0.8) | (mlp_probs < 0.2)
        
        tabpfn_weights[tabpfn_confident] *= 1.5
        mlp_weights[tabpfn_confident] /= 1.5
        
        mlp_weights[mlp_confident] *= 1.5
        tabpfn_weights[mlp_confident] /= 1.5
        
        likely_class_1 = (tabpfn_probs > 0.5) | (mlp_probs > 0.5)
        weight_adjustment_factor = min(3.0, max(1.0, 1.5 / class_1_prior))
        mlp_weights[likely_class_1] *= weight_adjustment_factor
        tabpfn_weights[likely_class_1] /= weight_adjustment_factor
        
        total_weights = tabpfn_weights + mlp_weights
        tabpfn_weights /= total_weights
        mlp_weights /= total_weights
        
        hybrid_probs = tabpfn_weights * tabpfn_probs + mlp_weights * mlp_probs
        return hybrid_probs
    
    def adaptive_calibration_weight_fusion(self, tabpfn_probs, mlp_probs, y_true, y_train, 
                                         calibration_threshold=0.1, n_bootstrap=500):
        
        tabpfn_brier = brier_score_loss(y_true, tabpfn_probs)
        mlp_brier = brier_score_loss(y_true, mlp_probs)
        
        print(f"TabPFN Brier score: {tabpfn_brier:.4f}")
        print(f"MLP Brier score: {mlp_brier:.4f}")
        
        def calculate_calibration_quality(y_true, y_prob):
            brier = brier_score_loss(y_true, y_prob)
            calibration_scores = []
            n_samples = len(y_true)
            
            for _ in range(n_bootstrap):
                indices = np.random.choice(n_samples, n_samples, replace=True)
                y_true_boot = y_true[indices]
                y_prob_boot = y_prob[indices]
                
                prob_true, prob_pred = calibration_curve(y_true_boot, y_prob_boot, n_bins=5, strategy='quantile')
                
                if len(prob_true) > 1:
                    deviation = np.abs(prob_true - prob_pred).mean()
                    calibration_scores.append(1 - deviation)
            
            if calibration_scores:
                calibration_stability = np.mean(calibration_scores)
            else:
                calibration_stability = 0.5
            
            quality_score = 0.6 * (1 - brier) + 0.4 * calibration_stability
            return max(0, min(1, quality_score))
        
        tabpfn_quality = calculate_calibration_quality(y_true, tabpfn_probs)
        mlp_quality = calculate_calibration_quality(y_true, mlp_probs)
        
        print(f"TabPFN calibration quality score: {tabpfn_quality:.4f}")
        print(f"MLP calibration quality score: {mlp_quality:.4f}")
        
        quality_difference = tabpfn_quality - mlp_quality
        
        if abs(quality_difference) < calibration_threshold:
            tabpfn_weight = 0.5
            mlp_weight = 0.5
            print("Calibration quality is close, using equal weights (0.5:0.5)")
        elif quality_difference > 0:
            weight_ratio = min(0.8, max(0.2, 0.5 + quality_difference * 0.5))
            tabpfn_weight = weight_ratio
            mlp_weight = 1 - weight_ratio
            print(f"TabPFN calibration quality is better, weight ratio: {tabpfn_weight:.2f}:{mlp_weight:.2f}")
        else:
            weight_ratio = min(0.8, max(0.2, 0.5 - quality_difference * 0.5))
            mlp_weight = weight_ratio
            tabpfn_weight = 1 - weight_ratio
            print(f"MLP calibration quality is better, weight ratio: {tabpfn_weight:.2f}:{mlp_weight:.2f}")
        
        n_samples = len(tabpfn_probs)
        tabpfn_weights = np.full(n_samples, tabpfn_weight)
        mlp_weights = np.full(n_samples, mlp_weight)
        
        prediction_agreement = np.abs(tabpfn_probs - mlp_probs) < 0.3
        disagreement = ~prediction_agreement
        
        if np.sum(disagreement) > 0:
            if quality_difference > 0:
                tabpfn_weights[disagreement] *= 1.3
                mlp_weights[disagreement] /= 1.3
            elif quality_difference < 0:
                mlp_weights[disagreement] *= 1.3
                tabpfn_weights[disagreement] /= 1.3
        
        total_weights = tabpfn_weights + mlp_weights
        tabpfn_weights /= total_weights
        mlp_weights /= total_weights
        
        hybrid_probs = tabpfn_weights * tabpfn_probs + mlp_weights * mlp_probs
        
        hybrid_brier = brier_score_loss(y_true, hybrid_probs)
        hybrid_quality = calculate_calibration_quality(y_true, hybrid_probs)
        
        print(f"Fused Brier score: {hybrid_brier:.4f}")
        print(f"Fused calibration quality score: {hybrid_quality:.4f}")
        
        weight_info = {
            'tabpfn_quality': tabpfn_quality,
            'mlp_quality': mlp_quality,
            'tabpfn_weight': tabpfn_weight,
            'mlp_weight': mlp_weight,
            'hybrid_brier': hybrid_brier,
            'hybrid_quality': hybrid_quality,
            'quality_difference': quality_difference,
            'n_samples': n_samples
        }
        
        print("✅ Adaptive weight fusion completed!")
        
        return hybrid_probs, weight_info