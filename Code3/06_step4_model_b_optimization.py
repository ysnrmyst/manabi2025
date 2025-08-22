#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 4: モデルB（高確信度ハンター）最適化とGoogle Drive保存
段階的実行フレームワーク - Step 4
"""

import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import japanize_matplotlib
import lightgbm as lgb
import optuna
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# 日本語表示設定
plt.rcParams['font.family'] = ['DejaVu Sans', 'Hiragino Sans', 'Yu Gothic', 'Meiryo', 'Takao', 'IPAexGothic', 'IPAPGothic', 'VL PGothic', 'Noto Sans CJK JP']
plt.rcParams['axes.unicode_minus'] = False

class Step4ModelBOptimizer:
    """Step 4: モデルB（高確信度ハンター）最適化クラス"""
    
    def __init__(self):
        self.base_path = "/content/drive/MyDrive/MDXQ"
        self.temp_path = "/content/drive/MyDrive/MDXQ/temp"
        self.enhanced_features = None
        self.selected_features = None
        self.best_models = {}
        self.optimization_results = {}
        self.high_confidence_threshold = 0.8  # 高確信度閾値
        
        print("=================================================================================")
        print("🎯 Step 4: モデルB（高確信度ハンター）最適化とGoogle Drive保存")
        print("=================================================================================")
        print(f"🏠 ベースパス: {self.base_path}")
        print(f"📁 一時保存パス: {self.temp_path}")
        print("🎯 目標: 高確信度顧客発見（Precision @ High Probability）")
        print(f"🎯 高確信度閾値: {self.high_confidence_threshold}")
    
    def check_step2_data(self):
        """Step 2データの確認"""
        
        step2_file = os.path.join(self.temp_path, "02_features_created.pkl")
        
        if not os.path.exists(step2_file):
            print(f"    ❌ Step 2データが見つかりません: {step2_file}")
            print("    🔄 Step 2を先に実行してください")
            return False
        
        print(f"    ✅ Step 2データを発見: {step2_file}")
        return True
    
    def load_step2_data(self):
        """Step 2データの読み込み"""
        
        print("\n📂 Step 2データ読み込み中...")
        
        try:
            step2_file = os.path.join(self.temp_path, "02_features_created.pkl")
            
            with open(step2_file, 'rb') as f:
                step2_data = pickle.load(f)
            
            self.enhanced_features = step2_data['enhanced_features']
            self.selected_features = step2_data['selected_features']
            
            print(f"    ✅ Step 2データ読み込み完了")
            print(f"    📊 読み込み内容:")
            print(f"      - 強化特徴量: {self.enhanced_features.shape}")
            print(f"      - 選択特徴量数: {len(self.selected_features)}")
            
            return True
            
        except Exception as e:
            print(f"    ❌ Step 2データ読み込みエラー: {e}")
            return False
    
    def check_existing_model_b(self):
        """既存モデルBの確認"""
        
        step4_file = os.path.join(self.temp_path, "04_model_b_results.pkl")
        
        if os.path.exists(step4_file):
            print(f"    📂 既存のStep 4データを発見: {step4_file}")
            return True
        else:
            print(f"    ⚠️ 既存のStep 4データが見つかりません")
            return False
    
    def prepare_period_data(self, period):
        """期間別データ準備"""
        
        train_data = self.enhanced_features[
            self.enhanced_features.get(f'train_term_{period}', 0) == 1
        ].copy()
        
        if train_data.empty:
            print(f"    ❌ 期間{period}の訓練データが見つかりません")
            return None, None
        
        X = train_data[self.selected_features].fillna(0)
        y = train_data['y']
        
        print(f"    📊 期間{period}: {X.shape}, ターゲット比率={y.mean():.3f}")
        
        return X, y
    
    def create_high_confidence_objective(self, period):
        """高確信度発見目的関数"""
        
        def objective(trial):
            # ハイパーパラメータの提案（高確信度特化）
            params = {
                'objective': 'binary',
                'metric': 'auc',
                'boosting_type': 'gbdt',
                'verbosity': -1,
                'random_state': 42,
                
                # 高確信度予測に特化したパラメータ
                'n_estimators': trial.suggest_int('n_estimators', 100, 300),
                'max_depth': trial.suggest_int('max_depth', 6, 12),
                'learning_rate': trial.suggest_float('learning_rate', 0.05, 0.3),
                'num_leaves': trial.suggest_int('num_leaves', 50, 200),
                'min_child_samples': trial.suggest_int('min_child_samples', 10, 50),
                
                # サンプリングパラメータ（高確信度特化）
                'subsample': trial.suggest_float('subsample', 0.7, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.7, 1.0),
                
                # 正則化パラメータ（高確信度特化）
                'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 0.2),
                'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 0.3),
                
                # 高確信度予測に特化した設定
                'is_unbalance': True,
            }
            
            # データ準備
            X, y = self.prepare_period_data(period)
            if X is None:
                return 0.0
            
            # データ分割
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # 前処理（高確信度特化）
            X_train_processed, y_train_processed = self._apply_preprocessing_high_confidence(X_train, y_train)
            X_val_processed = self._apply_validation_scaling(X_val)
            
            # モデル構築・訓練
            model = lgb.LGBMClassifier(**params)
            model.fit(X_train_processed, y_train_processed)
            
            # 高確信度予測の評価
            y_pred_proba = model.predict_proba(X_val_processed)[:, 1]
            
            # 高確信度予測の抽出
            high_prob_mask = y_pred_proba > self.high_confidence_threshold
            high_prob_count = high_prob_mask.sum()
            high_prob_predictions = y_val[high_prob_mask]
            
            # 高確信度発見スコアの計算
            if high_prob_count > 0:
                precision = high_prob_predictions.mean()
                score = high_prob_count * precision
            else:
                score = 0.0
            
            return score
        
        return objective
    
    def optimize_period_model(self, period, n_trials=50):
        """期間別モデル最適化"""
        
        print(f"\n🎯 期間{period} モデルB最適化中...")
        
        # 最適化目的関数作成
        objective = self.create_high_confidence_objective(period)
        
        # Optunaスタディ作成・実行
        study = optuna.create_study(
            direction='maximize',
            sampler=optuna.samplers.TPESampler(seed=42)
        )
        
        study.optimize(objective, n_trials=n_trials)
        
        # 最適化結果
        best_params = study.best_params
        best_score = study.best_value
        
        print(f"    ✅ 期間{period}: 最適高確信度スコア={best_score:.2f}")
        print(f"    📊 最適化試行回数: {len(study.trials)}")
        
        # 最適モデルの構築・保存
        self._build_optimized_model(period, best_params, best_score)
        
        return best_params, best_score
    
    def _build_optimized_model(self, period, best_params, best_score):
        """最適化モデルの構築"""
        
        # データ準備
        X, y = self.prepare_period_data(period)
        
        # データ分割
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # 前処理
        X_train_processed, y_train_processed = self._apply_preprocessing_high_confidence(X_train, y_train)
        X_val_processed = self._apply_validation_scaling(X_val)
        
        # 最適モデル構築
        best_model = lgb.LGBMClassifier(**best_params)
        best_model.fit(X_train_processed, y_train_processed)
        
        # 評価
        metrics = self._evaluate_high_confidence_model(best_model, X_val_processed, y_val, period)
        
        # 結果保存
        self.best_models[f'period_{period}'] = {
            'model': best_model,
            'params': best_params,
            'score': best_score,
            'metrics': metrics,
            'feature_cols': self.selected_features
        }
        
        self.optimization_results[f'period_{period}'] = {
            'best_score': best_score,
            'best_params': best_params,
            'metrics': metrics
        }
    
    def _apply_preprocessing_high_confidence(self, X, y):
        """高確信度特化前処理"""
        
        # スケーリング
        scaler = RobustScaler(quantile_range=(15, 85))
        X_scaled = pd.DataFrame(
            scaler.fit_transform(X),
            columns=X.columns,
            index=X.index
        )
        
        # SMOTE（高確信度特化）
        original_ratio = y.mean()
        target_ratio = 0.35  # より高い比率
        
        if original_ratio < target_ratio:
            smote = SMOTE(
                sampling_strategy=target_ratio / (1 - target_ratio),
                random_state=42,
                k_neighbors=min(3, int(y.sum()) - 1)
            )
            X_resampled, y_resampled = smote.fit_resample(X_scaled, y)
        else:
            X_resampled, y_resampled = X_scaled, y
        
        return X_resampled, y_resampled
    
    def _apply_validation_scaling(self, X):
        """検証データ用スケーリング"""
        
        scaler = RobustScaler(quantile_range=(15, 85))
        X_scaled = pd.DataFrame(
            scaler.fit_transform(X),
            columns=X.columns,
            index=X.index
        )
        
        return X_scaled
    
    def _evaluate_high_confidence_model(self, model, X, y, period):
        """高確信度モデル評価"""
        
        y_pred_proba = model.predict_proba(X)[:, 1]
        y_pred = model.predict(X)
        
        auc = roc_auc_score(y, y_pred_proba)
        precision = precision_score(y, y_pred)
        recall = recall_score(y, y_pred)
        f1 = f1_score(y, y_pred)
        
        # 高確信度分析
        high_confidence_rate = (y_pred_proba > self.high_confidence_threshold).mean()
        medium_confidence_rate = (y_pred_proba > 0.5).mean()
        
        # 高確信度精度
        high_prob_mask = y_pred_proba > self.high_confidence_threshold
        if high_prob_mask.sum() > 0:
            high_confidence_precision = y[high_prob_mask].mean()
            high_confidence_count = high_prob_mask.sum()
        else:
            high_confidence_precision = 0.0
            high_confidence_count = 0
        
        # 確率分布統計
        prob_stats = {
            'mean': y_pred_proba.mean(),
            'max': y_pred_proba.max(),
            'std': y_pred_proba.std(),
            'high_prob_percentile': np.percentile(y_pred_proba, 95)
        }
        
        metrics = {
            'period': period,
            'auc': auc,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'high_confidence_rate': high_confidence_rate,
            'medium_confidence_rate': medium_confidence_rate,
            'high_confidence_precision': high_confidence_precision,
            'high_confidence_count': high_confidence_count,
            'probability_stats': prob_stats
        }
        
        print(f"    📊 期間{period}: AUC={auc:.3f}, 高確信度={high_confidence_rate:.1%}, "
              f"高確信度精度={high_confidence_precision:.3f}, 高確信度件数={high_confidence_count}")
        
        return metrics
    
    def optimize_all_periods(self, n_trials=50):
        """全期間最適化"""
        
        print("\n🎯 全期間モデルB最適化開始...")
        
        all_results = []
        
        for period in range(1, 7):
            best_params, best_score = self.optimize_period_model(period, n_trials)
            all_results.append({
                'period': period,
                'best_score': best_score,
                'best_params': best_params
            })
        
        # 結果サマリー
        self._summarize_results(all_results)
        
        return all_results
    
    def _summarize_results(self, all_results):
        """結果サマリー"""
        
        print("\n🎯 モデルB最適化結果サマリー:")
        print("=" * 60)
        
        aucs = []
        high_conf_rates = []
        high_conf_precisions = []
        high_conf_counts = []
        
        for result in all_results:
            period = result['period']
            metrics = self.optimization_results[f'period_{period}']['metrics']
            
            aucs.append(metrics['auc'])
            high_conf_rates.append(metrics['high_confidence_rate'])
            high_conf_precisions.append(metrics['high_confidence_precision'])
            high_conf_counts.append(metrics['high_confidence_count'])
            
            print(f"期間{period}: AUC={metrics['auc']:.3f}, "
                  f"高確信度={metrics['high_confidence_rate']:.1%}, "
                  f"高確信度精度={metrics['high_confidence_precision']:.3f}, "
                  f"高確信度件数={metrics['high_confidence_count']}")
        
        print(f"\n📊 モデルB統計:")
        print(f"  AUC平均: {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
        print(f"  高確信度率(>{self.high_confidence_threshold}): {np.mean(high_conf_rates):.1%} ± {np.std(high_conf_rates):.1%}")
        print(f"  高確信度精度: {np.mean(high_conf_precisions):.3f} ± {np.std(high_conf_precisions):.3f}")
        print(f"  高確信度件数平均: {np.mean(high_conf_counts):.1f} ± {np.std(high_conf_counts):.1f}")
        
        # 目標達成判定
        print(f"\n🎯 目標達成判定:")
        print(f"  高確信度1%目標: {np.mean(high_conf_rates):.1%} ", end="")
        if np.mean(high_conf_rates) >= 0.01:
            print("✅ 達成！")
        elif np.mean(high_conf_rates) >= 0.005:
            print("🔸 ほぼ達成")
        else:
            print("⚠️ 要改善")
        
        print(f"  高確信度精度0.5目標: {np.mean(high_conf_precisions):.3f} ", end="")
        if np.mean(high_conf_precisions) >= 0.5:
            print("✅ 達成！")
        elif np.mean(high_conf_precisions) >= 0.3:
            print("🔸 ほぼ達成")
        else:
            print("⚠️ 要改善")
    
    def save_step4_data(self):
        """Step 4データの保存"""
        
        print("\n💾 Step 4データ保存中...")
        
        try:
            step4_data = {
                'best_models': self.best_models,
                'optimization_results': self.optimization_results,
                'enhanced_features': self.enhanced_features,
                'selected_features': self.selected_features,
                'high_confidence_threshold': self.high_confidence_threshold,
                'step': 4,
                'description': 'モデルB最適化完了'
            }
            
            step4_file = os.path.join(self.temp_path, "04_model_b_results.pkl")
            
            with open(step4_file, 'wb') as f:
                pickle.dump(step4_data, f)
            
            print(f"    ✅ Step 4データ保存完了: {step4_file}")
            print(f"    📊 保存内容:")
            print(f"      - 最適化モデル数: {len(self.best_models)}")
            print(f"      - 選択特徴量数: {len(self.selected_features)}")
            print(f"      - 高確信度閾値: {self.high_confidence_threshold}")
            
            return True
            
        except Exception as e:
            print(f"    ❌ データ保存エラー: {e}")
            return False
    
    def load_step4_data(self):
        """Step 4データの読み込み"""
        
        print("\n📂 Step 4データ読み込み中...")
        
        try:
            step4_file = os.path.join(self.temp_path, "04_model_b_results.pkl")
            
            if not os.path.exists(step4_file):
                print(f"    ❌ Step 4データファイルが見つかりません: {step4_file}")
                return False
            
            with open(step4_file, 'rb') as f:
                step4_data = pickle.load(f)
            
            self.best_models = step4_data['best_models']
            self.optimization_results = step4_data['optimization_results']
            self.enhanced_features = step4_data['enhanced_features']
            self.selected_features = step4_data['selected_features']
            self.high_confidence_threshold = step4_data['high_confidence_threshold']
            
            print(f"    ✅ Step 4データ読み込み完了")
            print(f"    📊 読み込み内容:")
            print(f"      - 最適化モデル数: {len(self.best_models)}")
            print(f"      - 選択特徴量数: {len(self.selected_features)}")
            print(f"      - 高確信度閾値: {self.high_confidence_threshold}")
            
            return True
            
        except Exception as e:
            print(f"    ❌ データ読み込みエラー: {e}")
            return False
    
    def execute_step4(self):
        """Step 4実行"""
        
        print("\n🚀 Step 4実行開始...")
        
        # Step 2データ確認
        if not self.check_step2_data():
            return False
        
        # 既存モデルB確認
        if self.check_existing_model_b():
            print("    🔄 既存モデルBを使用してStep 4をスキップ")
            return self.load_step4_data()
        
        # Step 2データ読み込み
        if not self.load_step2_data():
            return False
        
        # 全期間最適化
        if not self.optimize_all_periods(n_trials=50):
            return False
        
        # データ保存
        if not self.save_step4_data():
            return False
        
        print("\n✅ Step 4完了！")
        return True

def main():
    """メイン実行関数"""
    
    # Step 4実行クラス初期化
    step4_optimizer = Step4ModelBOptimizer()
    
    # Step 4実行
    if step4_optimizer.execute_step4():
        print("\n=================================================================================")
        print("🎯 Step 4完了 - 次のステップに進む準備完了")
        print("=================================================================================")
        print("✅ 完了項目:")
        print("  🎯 モデルB（高確信度ハンター）最適化")
        print("  📊 高確信度発見（Precision @ High Probability）")
        print("  💾 Step 4データのGoogle Drive保存")
        print("\n🎯 次のステップ:")
        print("  🔄 Step 5: ハイブリッド戦略統合")
    else:
        print("\n❌ Step 4実行失敗")

if __name__ == "__main__":
    main()
