import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from scipy.stats import beta
import warnings

class ProbabilityCalibration:
    def __init__(self, n_bootstrap=500):
        self.n_bootstrap = n_bootstrap
        
    def recalibrate_probabilities(self, y_true, y_prob, method='isotonic', cv_folds=5):
        """
        Recalibrate probability predictions
        
        Args:
            y_true: True labels
            y_prob: Original probability predictions
            method: Calibration method ('isotonic', 'platt', 'beta')
            cv_folds: Number of cross-validation folds
            
        Returns:
            calibrated_probs: Calibrated probabilities
            calibration_info: Calibration information dictionary
        """
        y_true = np.array(y_true).ravel()
        y_prob = np.array(y_prob).ravel()
        
        if len(np.unique(y_true)) < 2:
            warnings.warn("Only one class present, cannot perform probability calibration")
            return y_prob, {'method': method, 'status': 'skipped', 'reason': 'single_class'}
        
        original_brier = brier_score_loss(y_true, y_prob)
        
        if method == 'isotonic':
            calibrated_probs = self._isotonic_calibration(y_true, y_prob, cv_folds)
        elif method == 'platt':
            calibrated_probs = self._platt_scaling(y_true, y_prob, cv_folds)
        elif method == 'beta':
            calibrated_probs = self._beta_calibration(y_true, y_prob)
        else:
            raise ValueError(f"Unsupported calibration method: {method}")
        
        calibrated_brier = brier_score_loss(y_true, calibrated_probs)
        
        calibration_info = {
            'method': method,
            'original_brier': original_brier,
            'calibrated_brier': calibrated_brier,
            'brier_improvement': original_brier - calibrated_brier,
            'status': 'completed'
        }
        
        return calibrated_probs, calibration_info
    
    def _isotonic_calibration(self, y_true, y_prob, cv_folds):
        """Isotonic regression calibration"""
        if cv_folds > 1:
            calibrated_clf = CalibratedClassifierCV(
                base_estimator=IsotonicRegression(out_of_bounds='clip'),
                method='isotonic',
                cv=cv_folds
            )
            
            y_prob_reshaped = y_prob.reshape(-1, 1)
            calibrated_clf.fit(y_prob_reshaped, y_true)
            calibrated_probs = calibrated_clf.predict_proba(y_prob_reshaped)[:, 1]
        else:
            isotonic = IsotonicRegression(out_of_bounds='clip')
            calibrated_probs = isotonic.fit_transform(y_prob, y_true)
        
        return calibrated_probs
    
    def _platt_scaling(self, y_true, y_prob, cv_folds):
        """Platt scaling calibration"""
        if cv_folds > 1:
            calibrated_clf = CalibratedClassifierCV(
                base_estimator=LogisticRegression(),
                method='sigmoid',
                cv=cv_folds
            )
            
            y_prob_reshaped = y_prob.reshape(-1, 1)
            calibrated_clf.fit(y_prob_reshaped, y_true)
            calibrated_probs = calibrated_clf.predict_proba(y_prob_reshaped)[:, 1]
        else:
            lr = LogisticRegression()
            y_prob_reshaped = y_prob.reshape(-1, 1)
            lr.fit(y_prob_reshaped, y_true)
            calibrated_probs = lr.predict_proba(y_prob_reshaped)[:, 1]
        
        return calibrated_probs
    
    def _beta_calibration(self, y_true, y_prob):
        """Beta distribution calibration"""
        pos_probs = y_prob[y_true == 1]
        neg_probs = y_prob[y_true == 0]
        
        if len(pos_probs) > 1 and len(neg_probs) > 1:
            try:
                alpha_pos, beta_pos, _, _ = beta.fit(pos_probs, floc=0, fscale=1)
                alpha_neg, beta_neg, _, _ = beta.fit(neg_probs, floc=0, fscale=1)
                
                calibrated_probs = []
                for prob in y_prob:
                    if prob == 0:
                        calibrated_probs.append(0.0)
                    elif prob == 1:
                        calibrated_probs.append(1.0)
                    else:
                        likelihood_pos = beta.pdf(prob, alpha_pos, beta_pos)
                        likelihood_neg = beta.pdf(prob, alpha_neg, beta_neg)
                        
                        if likelihood_pos + likelihood_neg > 0:
                            calibrated_prob = likelihood_pos / (likelihood_pos + likelihood_neg)
                        else:
                            calibrated_prob = prob
                        calibrated_probs.append(calibrated_prob)
                
                calibrated_probs = np.array(calibrated_probs)
                
            except Exception as e:
                warnings.warn(f"Beta calibration failed: {e}")
                calibrated_probs = y_prob
        else:
            warnings.warn("Insufficient samples for Beta calibration")
            calibrated_probs = y_prob
        
        return calibrated_probs
    
    def advanced_probability_calibration(self, y_true, y_prob, methods=['isotonic', 'platt', 'beta'], 
                                       ensemble_method='weighted'):
        """
        Advanced probability calibration: Optimal strategy combining multiple calibration methods
        
        Args:
            y_true: True labels
            y_prob: Original probability predictions
            methods: List of calibration methods to use
            ensemble_method: Ensemble method ('weighted', 'average', 'best')
            
        Returns:
            final_probs: Final calibrated probabilities
            calibration_results: Detailed calibration results
        """
        print("\n===== Executing Advanced Probability Calibration =====")
        
        calibration_results = {}
        all_calibrated_probs = {}
        
        for method in methods:
            try:
                calibrated_probs, info = self.recalibrate_probabilities(y_true, y_prob, method)
                all_calibrated_probs[method] = calibrated_probs
                calibration_results[method] = info
                
                print(f"{method} calibration - Brier score: {info['calibrated_brier']:.4f} "
                      f"(Improvement: {info['brier_improvement']:.4f})")
                
            except Exception as e:
                print(f"{method} calibration failed: {e}")
                calibration_results[method] = {'status': 'failed', 'error': str(e)}
        
        successful_methods = [m for m in methods if calibration_results[m]['status'] == 'completed']
        
        if not successful_methods:
            print("All calibration methods failed, returning original probabilities")
            return y_prob, calibration_results
        
        if ensemble_method == 'best':
            best_method = min(successful_methods, 
                            key=lambda m: calibration_results[m]['calibrated_brier'])
            final_probs = all_calibrated_probs[best_method]
            print(f"Selected best method: {best_method}")
            
        elif ensemble_method == 'average':
            calibrated_probs_list = [all_calibrated_probs[m] for m in successful_methods]
            final_probs = np.mean(calibrated_probs_list, axis=0)
            print(f"Using average ensemble: {len(successful_methods)} methods")
            
        elif ensemble_method == 'weighted':
            weights = []
            calibrated_probs_list = []
            
            for method in successful_methods:
                brier_score = calibration_results[method]['calibrated_brier']
                weight = 1.0 / (brier_score + 1e-8)
                weights.append(weight)
                calibrated_probs_list.append(all_calibrated_probs[method])
            
            weights = np.array(weights)
            weights /= weights.sum()
            
            final_probs = np.zeros_like(y_prob)
            for i, method in enumerate(successful_methods):
                final_probs += weights[i] * all_calibrated_probs[method]
            
            print(f"Using weighted ensemble: {len(successful_methods)} methods")
            for i, method in enumerate(successful_methods):
                print(f"  {method}: weight={weights[i]:.3f}")
        
        final_brier = brier_score_loss(y_true, final_probs)
        original_brier = brier_score_loss(y_true, y_prob)
        
        calibration_results['ensemble'] = {
            'method': ensemble_method,
            'final_brier': final_brier,
            'original_brier': original_brier,
            'improvement': original_brier - final_brier,
            'successful_methods': successful_methods
        }
        
        print(f"\nFinal Calibration Results:")
        print(f"Original Brier score: {original_brier:.4f}")
        print(f"Final Brier score: {final_brier:.4f}")
        print(f"Overall improvement: {original_brier - final_brier:.4f}")
        
        return final_probs, calibration_results
    
    def optimize_calibration_performance(self, y_true, y_prob, n_bootstrap=None):
        """
        Optimize calibration performance: Evaluate calibration uncertainty through Bootstrap resampling
        
        Args:
            y_true: True labels
            y_prob: Original probability predictions
            n_bootstrap: Number of Bootstrap resamples
            
        Returns:
            optimized_probs: Optimized probabilities
            performance_metrics: Performance metrics
        """
        if n_bootstrap is None:
            n_bootstrap = self.n_bootstrap
        
        print("\n===== Optimizing Calibration Performance =====")
        
        n_samples = len(y_true)
        bootstrap_results = []
        
        for i in range(n_bootstrap):
            indices = np.random.choice(n_samples, n_samples, replace=True)
            y_true_boot = y_true[indices]
            y_prob_boot = y_prob[indices]
            
            try:
                calibrated_probs, _ = self.advanced_probability_calibration(
                    y_true_boot, y_prob_boot, ensemble_method='weighted'
                )
                
                brier_improvement = (brier_score_loss(y_true_boot, y_prob_boot) - 
                                   brier_score_loss(y_true_boot, calibrated_probs))
                
                bootstrap_results.append({
                    'calibrated_probs': calibrated_probs,
                    'brier_improvement': brier_improvement,
                    'indices': indices
                })
                
            except Exception as e:
                continue
        
        if not bootstrap_results:
            print("Bootstrap evaluation failed, returning original probabilities")
            return y_prob, {'status': 'failed'}
        
        improvement_scores = [result['brier_improvement'] for result in bootstrap_results]
        mean_improvement = np.mean(improvement_scores)
        std_improvement = np.std(improvement_scores)
        
        print(f"Bootstrap Evaluation Results:")
        print(f"Average Brier improvement: {mean_improvement:.4f} ± {std_improvement:.4f}")
        print(f"Successful resamples: {len(bootstrap_results)}/{n_bootstrap}")
        
        if mean_improvement > 0.01:
            print("Calibration effect is significant, applying optimized probabilities")
            
            aggregated_probs = np.zeros(n_samples)
            weight_sum = np.zeros(n_samples)
            
            for result in bootstrap_results:
                indices = result['indices']
                improvement = max(0, result['brier_improvement'])
                
                for j, idx in enumerate(indices):
                    aggregated_probs[idx] += result['calibrated_probs'][j] * improvement
                    weight_sum[idx] += improvement
            
            optimized_probs = np.where(weight_sum > 0, aggregated_probs / weight_sum, y_prob)
            
        else:
            print("Calibration effect is not significant, returning original probabilities")
            optimized_probs = y_prob
        
        final_brier = brier_score_loss(y_true, optimized_probs)
        original_brier = brier_score_loss(y_true, y_prob)
        
        performance_metrics = {
            'original_brier': original_brier,
            'final_brier': final_brier,
            'improvement': original_brier - final_brier,
            'mean_bootstrap_improvement': mean_improvement,
            'std_bootstrap_improvement': std_improvement,
            'successful_bootstraps': len(bootstrap_results),
            'status': 'completed'
        }
        
        return optimized_probs, performance_metrics