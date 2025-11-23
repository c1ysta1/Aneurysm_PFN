import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score, f1_score
import os
import warnings
from .mlp_model import MLPTrainer
from .weight_fusion import WeightFusion
from .probability_calibration import ProbabilityCalibration
from ..visualization.visualization import Visualization

class AneurysmPFNModel:
    def __init__(self, tabpfn_weight_base=0.6, mlp_weight_base=0.4, 
                 n_features=20, test_size=0.2, random_state=42):
        self.tabpfn_weight_base = tabpfn_weight_base
        self.mlp_weight_base = mlp_weight_base
        self.n_features = n_features
        self.test_size = test_size
        self.random_state = random_state
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.mlp_trainer = MLPTrainer(device=self.device)
        self.weight_fusion = WeightFusion(tabpfn_weight_base, mlp_weight_base)
        self.probability_calibration = ProbabilityCalibration()
        self.visualization = Visualization()

        self._create_calibration_directories()
    
    def _create_calibration_directories(self):
        os.makedirs('calibration', exist_ok=True)
        os.makedirs('visualization', exist_ok=True)
    
    def train(self, X, y, tabpfn_model=None, validation_split=True):
        X = np.array(X)
        y = np.array(y).ravel()
    
        
        self.tabpfn_model = tabpfn_model
        
        if validation_split:
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
            )
            print(f"Training set size: {X_train.shape}, Validation set size: {X_val.shape}")
        else:
            X_train, y_train = X, y
            X_val, y_val = X_train, y_train
        self.feature_selector = SelectKBest(score_func=f_classif, k=min(self.n_features, X_train.shape[1]))
        X_train_selected = self.feature_selector.fit_transform(X_train, y_train)
        X_val_selected = self.feature_selector.transform(X_val)
        
        self.selected_features = self.feature_selector.get_support()
        input_dim = X_train_selected.shape[1]
        mlp = self.mlp_trainer.MLP(input_dim=input_dim)
        self.mlp_model = self.mlp_trainer.train_mlp(mlp, X_train_selected, y_train)
        tabpfn_probs_train = self._get_tabpfn_predictions(X_train, y_train)
        tabpfn_probs_val = self._get_tabpfn_predictions(X_val, y_val)
        mlp_probs_train = self.mlp_trainer.predict_proba(self.mlp_model, X_train_selected)[:, 1]
        mlp_probs_val = self.mlp_trainer.predict_proba(self.mlp_model, X_val_selected)[:, 1]

        self.optimized_weights = self.weight_fusion.optimize_fusion_weights(
            X_val, y_val, tabpfn_probs_val, mlp_probs_val
        )
        
        print("\n6. Dynamic weight fusion...")
        Aneurysm-PFN_probs_train = self.weight_fusion.dynamic_weight_fusion(
            tabpfn_probs_train, mlp_probs_train, y_train, self.optimized_weights
        )
        Aneurysm-PFN_probs_val = self.weight_fusion.dynamic_weight_fusion(
            tabpfn_probs_val, mlp_probs_val, y_train, self.optimized_weights
        )
        
        print("\n7. Probability calibration...")
        calibrated_probs_val, calibration_info = self.probability_calibration.advanced_probability_calibration(
            y_val, Aneurysm-PFN_probs_val
        )
        
        training_results = {
            'X_train': X_train,
            'y_train': y_train,
            'X_val': X_val,
            'y_val': y_val,
            'X_train_selected': X_train_selected,
            'X_val_selected': X_val_selected,
            'tabpfn_probs_train': tabpfn_probs_train,
            'tabpfn_probs_val': tabpfn_probs_val,
            'mlp_probs_train': mlp_probs_train,
            'mlp_probs_val': mlp_probs_val,
            'Aneurysm-PFN_probs_train': Aneurysm-PFN_probs_train,
            'Aneurysm-PFN_probs_val': Aneurysm-PFN_probs_val,
            'calibrated_probs_val': calibrated_probs_val,
            'optimized_weights': self.optimized_weights,
            'calibration_info': calibration_info,
            'selected_features': self.selected_features,
            'feature_scores': self.feature_selector.scores_
        }
        
        self._evaluate_training_results(training_results)
        
        print("\n✅ Hybrid model training completed!")
        
        return training_results
    
    def _get_tabpfn_predictions(self, X, y):
        """Get TabPFN model predictions"""
        try:
            if hasattr(self.tabpfn_model, 'predict_proba'):
                return self.tabpfn_model.predict_proba(X)[:, 1]
            else:
                return self.tabpfn_model.predict(X)
        except Exception as e:
            warnings.warn(f"TabPFN prediction failed: {e}")
            return np.full(len(X), 0.5)
    
    def _evaluate_training_results(self, results):
        """Evaluate training results"""
        print("\n===== Training Results Evaluation =====")
        
        y_val = results['y_val']
        
        metrics = {}
        
        for prob_type in ['tabpfn_probs_val', 'mlp_probs_val', 'Aneurysm-PFN_probs_val', 'calibrated_probs_val']:
            probs = results[prob_type]
            
            auc = roc_auc_score(y_val, probs)
            brier = brier_score_loss(y_val, probs)
            accuracy = accuracy_score(y_val, (probs > 0.5).astype(int))
            f1 = f1_score(y_val, (probs > 0.5).astype(int))
            
            metrics[prob_type] = {
                'AUC': auc,
                'Brier': brier,
                'Accuracy': accuracy,
                'F1': f1
            }
            
            print(f"\n{prob_type.replace('_', ' ').title()}:")
            print(f"  AUC: {auc:.4f}")
            print(f"  Brier: {brier:.4f}")
            print(f"  Accuracy: {accuracy:.4f}")
            print(f"  F1: {f1:.4f}")
        
        results['metrics'] = metrics
    
    def predict(self, X, use_calibration=True):
        if self.feature_selector is None or self.mlp_model is None:
            raise ValueError("Model not trained yet, please call train method first")
        
        X = np.array(X)
        X_selected = self.feature_selector.transform(X)
        
        tabpfn_probs = self._get_tabpfn_predictions(X, None)
        mlp_probs = self.mlp_trainer.predict_proba(self.mlp_model, X_selected)[:, 1]
        
        Aneurysm-PFN_probs = self.weight_fusion.dynamic_weight_fusion(
            tabpfn_probs, mlp_probs, None, self.optimized_weights
        )
        
        if use_calibration:
            calibrated_probs, _ = self.probability_calibration.advanced_probability_calibration(
                np.zeros(len(X)), Aneurysm-PFN_probs
            )
            return calibrated_probs
        else:
            return Aneurysm-PFN_probs
    
    def get_calibration_data(self, results):
        y_val = results['y_val']
        calibration_data = {
            'y_true': y_val,
            'tabpfn_probs': results['tabpfn_probs_val'],
            'mlp_probs': results['mlp_probs_val'],
            'Aneurysm-PFN_probs': results['Aneurysm-PFN_probs_val'],
            'calibrated_probs': results['calibrated_probs_val']
        }
        
        return calibration_data
    
    def calculate_brier_score(self, y_true, y_prob):
        """Calculate Brier score"""
        return brier_score_loss(y_true, y_prob)
    
    def plot_calibration_curve(self, y_true, y_prob, method_name='Aneurysm-PFN', save_fig=True):
        """Plot calibration curve"""
        return self.visualization.plot_calibration_curve(
            y_true, y_prob, method_name, save_fig=save_fig
        )
    
    def plot_multiple_calibration_curves(self, calibration_data, save_fig=True):
        y_true_dict = {}
        y_prob_dict = {}
        
        for method in ['TabPFN', 'MLP', 'Aneurysm-PFN', 'Calibrated']:
            y_true_dict[method] = calibration_data['y_true']
            if method == 'TabPFN':
                y_prob_dict[method] = calibration_data['tabpfn_probs']
            elif method == 'MLP':
                y_prob_dict[method] = calibration_data['mlp_probs']
            elif method == 'Aneurysm-PFN':
                y_prob_dict[method] = calibration_data['Aneurysm-PFN_probs']
            else:
                y_prob_dict[method] = calibration_data['calibrated_probs']
        
        return self.visualization.plot_multiple_calibration_curves(
            y_true_dict, y_prob_dict, save_fig=save_fig
        )
    
    def plot_recalibration_comparison(self, y_true, y_prob_before, y_prob_after, save_fig=True):
        return self.visualization.plot_recalibration_comparison(
            y_true, y_prob_before, y_prob_after, 'Aneurysm-PFN', save_fig=save_fig
        )
    
    def plot_decision_curve(self, y_true, y_prob, save_fig=True):
        return self.visualization.plot_decision_curve(
            y_true, y_prob, 'Aneurysm-PFN', save_fig=save_fig
        )
    
    def create_comprehensive_report(self, calibration_data, save_fig=True):
        y_prob_dict = {
            'TabPFN': calibration_data['tabpfn_probs'],
            'MLP': calibration_data['mlp_probs'],
            'Aneurysm-PFN': calibration_data['Aneurysm-PFN_probs'],
            'Calibrated': calibration_data['calibrated_probs']
        }
        
        return self.visualization.create_comprehensive_report(
            calibration_data['y_true'], y_prob_dict, save_fig=save_fig
        )