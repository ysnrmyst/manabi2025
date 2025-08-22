#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 3: モデルA（カバレッジモデル）最適化とGoogle Drive保存
段階的実行フレームワーク - Step 3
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

class Step3ModelAOptimizer:
    """Step 3: モデルA（カバレッジモデル）最適化クラス"""
    
    def __init__(self):
        self.base_path = "/content/drive/MyDrive/MDXQ"
        self.temp_path = "/content/drive/MyDrive/MDXQ/temp"
        self.enhanced_features = None
        self.selected_features = None
        self.best_models = {}
        self.optimization_results = {}
        
        print("=================================================================================")
        print("🎯 Step 3: モデルA（カバレッジモデル）最適化とGoogle Drive保存")
        print("=================================================================================")
        print(f"🏠 ベースパス: {self.base_path}")
        print(f"📁 一時保存パス: {self.temp_path}")
        print("🎯 目標: AUC最大化（カバレッジモデル）")
    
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
    
    def check_existing_model_a(self):
        """既存モデルAの確認"""
        
        step3_file = os.path.join(self.temp_path, "03_model_a_results.pkl")
        
        if os.path.exists(step3_file):
            print(f"    📂 既存のStep 3データを発見: {step3_file}")
            return True
        else:
            print(f"    ⚠️ 既存のStep 3データが見つかりません")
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
    
    def create_auc_objective(self, period):
        """AUC最大化目的関数"""
        
        def objective(trial):
            # ハイパーパラメータの提案
            params = {
                'objective': 'binary',
                'metric': 'auc',
                'boosting_type': 'gbdt',
                'verbosity': -1,
                'random_state': 42,
                
                # 基本パラメータ
                'n_estimators': trial.suggest_int('n_estimators', 50, 150),
                'max_depth': trial.suggest_int('max_depth', 4, 8),
                'learning_rate': trial.suggest_float('learning_rate', 0.1, 0.3),
                'num_leaves': trial.suggest_int('num_leaves', 20, 100),
                'min_child_samples': trial.suggest_int('min_child_samples', 20, 50),
                
                # サンプリングパラメータ
                'subsample': trial.suggest_float('subsample', 0.8, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.8, 1.0),
                
                # 正則化パラメータ
                'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 0.3),
                'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 0.5),
                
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
            
            # 前処理
            X_train_processed, y_train_processed = self._apply_preprocessing(X_train, y_train)
            X_val_processed = self._apply_validation_scaling(X_val)
            
            # モデル構築・訓練
            model = lgb.LGBMClassifier(**params)
            model.fit(X_train_processed, y_train_processed)
            
            # AUC評価
            y_pred_proba = model.predict_proba(X_val_processed)[:, 1]
            auc = roc_auc_score(y_val, y_pred_proba)
            
            return auc
        
        return objective
    
    def optimize_period_model(self, period, n_trials=30):
        """期間別モデル最適化"""
        
        print(f"\n🎯 期間{period} モデルA最適化中...")
        
        # 最適化目的関数作成
        objective = self.create_auc_objective(period)
        
        # Optunaスタディ作成・実行
        study = optuna.create_study(
            direction='maximize',
            sampler=optuna.samplers.TPESampler(seed=42)
        )
        
        study.optimize(objective, n_trials=n_trials)
        
        # 最適化結果
        best_params = study.best_params
        best_score = study.best_value
        
        print(f"    ✅ 期間{period}: 最適AUC={best_score:.3f}")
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
        X_train_processed, y_train_processed = self._apply_preprocessing(X_train, y_train)
        X_val_processed = self._apply_validation_scaling(X_val)
        
        # 最適モデル構築
        best_model = lgb.LGBMClassifier(**best_params)
        best_model.fit(X_train_processed, y_train_processed)
        
        # 評価
        metrics = self._evaluate_model(best_model, X_val_processed, y_val, period)
        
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
    
    def _apply_preprocessing(self, X, y):
        """前処理適用"""
        
        # スケーリング
        scaler = RobustScaler(quantile_range=(15, 85))
        X_scaled = pd.DataFrame(
            scaler.fit_transform(X),
            columns=X.columns,
            index=X.index
        )
        
        # SMOTE（軽量化）
        original_ratio = y.mean()
        target_ratio = 0.30
        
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
    
    def _evaluate_model(self, model, X, y, period):
        """モデル評価"""
        
        y_pred_proba = model.predict_proba(X)[:, 1]
        y_pred = model.predict(X)
        
        auc = roc_auc_score(y, y_pred_proba)
        precision = precision_score(y, y_pred)
        recall = recall_score(y, y_pred)
        f1 = f1_score(y, y_pred)
        
        # 高確信度分析
        high_confidence_rate = (y_pred_proba > 0.8).mean()
        medium_confidence_rate = (y_pred_proba > 0.5).mean()
        
        metrics = {
            'period': period,
            'auc': auc,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'high_confidence_rate': high_confidence_rate,
            'medium_confidence_rate': medium_confidence_rate
        }
        
        print(f"    📊 期間{period}: AUC={auc:.3f}, 高確信度={high_confidence_rate:.1%}")
        
        return metrics
    
    def optimize_all_periods(self, n_trials=30):
        """全期間最適化"""
        
        print("\n🎯 全期間モデルA最適化開始...")
        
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
        
        print("\n🎯 モデルA最適化結果サマリー:")
        print("=" * 60)
        
        aucs = []
        high_conf_rates = []
        
        for result in all_results:
            period = result['period']
            metrics = self.optimization_results[f'period_{period}']['metrics']
            
            aucs.append(metrics['auc'])
            high_conf_rates.append(metrics['high_confidence_rate'])
            
            print(f"期間{period}: AUC={metrics['auc']:.3f}, "
                  f"高確信度={metrics['high_confidence_rate']:.1%}")
        
        print(f"\n📊 モデルA統計:")
        print(f"  AUC平均: {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
        print(f"  高確信度率(>0.8): {np.mean(high_conf_rates):.1%} ± {np.std(high_conf_rates):.1%}")
        
        # 目標達成判定
        print(f"\n🎯 目標達成判定:")
        print(f"  AUC 0.7目標: {np.mean(aucs):.3f} ", end="")
        if np.mean(aucs) >= 0.7:
            print("✅ 達成！")
        elif np.mean(aucs) >= 0.65:
            print("🔸 ほぼ達成")
        else:
            print("⚠️ 要改善")
    
    def save_step3_data(self):
        """Step 3データの保存"""
        
        print("\n💾 Step 3データ保存中...")
        
        try:
            step3_data = {
                'best_models': self.best_models,
                'optimization_results': self.optimization_results,
                'enhanced_features': self.enhanced_features,
                'selected_features': self.selected_features,
                'step': 3,
                'description': 'モデルA最適化完了'
            }
            
            step3_file = os.path.join(self.temp_path, "03_model_a_results.pkl")
            
            with open(step3_file, 'wb') as f:
                pickle.dump(step3_data, f)
            
            print(f"    ✅ Step 3データ保存完了: {step3_file}")
            print(f"    📊 保存内容:")
            print(f"      - 最適化モデル数: {len(self.best_models)}")
            print(f"      - 選択特徴量数: {len(self.selected_features)}")
            
            return True
            
        except Exception as e:
            print(f"    ❌ データ保存エラー: {e}")
            return False
    
    def load_step3_data(self):
        """Step 3データの読み込み"""
        
        print("\n📂 Step 3データ読み込み中...")
        
        try:
            step3_file = os.path.join(self.temp_path, "03_model_a_results.pkl")
            
            if not os.path.exists(step3_file):
                print(f"    ❌ Step 3データファイルが見つかりません: {step3_file}")
                return False
            
            with open(step3_file, 'rb') as f:
                step3_data = pickle.load(f)
            
            self.best_models = step3_data['best_models']
            self.optimization_results = step3_data['optimization_results']
            self.enhanced_features = step3_data['enhanced_features']
            self.selected_features = step3_data['selected_features']
            
            print(f"    ✅ Step 3データ読み込み完了")
            print(f"    📊 読み込み内容:")
            print(f"      - 最適化モデル数: {len(self.best_models)}")
            print(f"      - 選択特徴量数: {len(self.selected_features)}")
            
            return True
            
        except Exception as e:
            print(f"    ❌ データ読み込みエラー: {e}")
            return False
    
    def execute_step3(self):
        """Step 3実行"""
        
        print("\n🚀 Step 3実行開始...")
        
        # Step 2データ確認
        if not self.check_step2_data():
            return False
        
        # 既存モデルA確認
        if self.check_existing_model_a():
            print("    🔄 既存モデルAを使用してStep 3をスキップ")
            return self.load_step3_data()
        
        # Step 2データ読み込み
        if not self.load_step2_data():
            return False
        
        # 全期間最適化
        if not self.optimize_all_periods(n_trials=30):
            return False
        
        # データ保存
        if not self.save_step3_data():
            return False
        
        print("\n✅ Step 3完了！")
        return True

def main():
    """メイン実行関数"""
    
    # Step 3実行クラス初期化
    step3_optimizer = Step3ModelAOptimizer()
    
    # Step 3実行
    if step3_optimizer.execute_step3():
        print("\n=================================================================================")
        print("🎯 Step 3完了 - 次のステップに進む準備完了")
        print("=================================================================================")
        print("✅ 完了項目:")
        print("  🎯 モデルA（カバレッジモデル）最適化")
        print("  📊 AUC最大化（全期間）")
        print("  💾 Step 3データのGoogle Drive保存")
        print("\n🎯 次のステップ:")
        print("  🎯 Step 4: モデルB（高確信度ハンター）最適化")
    else:
        print("\n❌ Step 3実行失敗")

if __name__ == "__main__":
    main()
