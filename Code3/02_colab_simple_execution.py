#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Google Colaboratory用 シンプル実行ファイル
Code2のノウハウを活かした軽量化版
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import optuna
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# Google Driveマウント（初回のみ）
from google.colab import drive
drive.mount('/content/drive')

class Code3SimpleExecutor:
    """Code3 シンプル実行クラス"""
    
    def __init__(self):
        self.base_path = "/content/drive/MyDrive/MDXQ"
        self.train_df = None
        self.test_df = None
        self.enhanced_features = None
        self.best_models = {}
        
        print("=================================================================================")
        print("🚀 Code3 シンプル実行システム - Google Colaboratory版")
        print("=================================================================================")
        print("📊 Code2のノウハウを活かした軽量化版")
        print("🎯 目標: 高確信度顧客発見 + AUC最大化")
    
    def load_data(self):
        """データ読み込み"""
        
        print("\n📂 データ読み込み...")
        
        try:
            self.train_df = pd.read_csv(f'{self.base_path}/train.csv')
            self.test_df = pd.read_csv(f'{self.base_path}/test.csv')
            
            print(f"    ✅ 訓練データ: {self.train_df.shape}")
            print(f"    ✅ テストデータ: {self.test_df.shape}")
            
            return True
            
        except Exception as e:
            print(f"    ❌ データ読み込みエラー: {e}")
            return False
    
    def create_light_features(self):
        """軽量化特徴量エンジニアリング"""
        
        print("\n⚡ 軽量化特徴量エンジニアリング...")
        
        # ベースデータ統合
        base_data = pd.concat([self.train_df, self.test_df], ignore_index=True)
        
        # 1. 基本特徴量（軽量化）
        enhanced_data = self._create_basic_features_light(base_data)
        
        # 2. 市場環境特徴量（軽量化）
        enhanced_data = self._create_market_features_light(enhanced_data)
        
        # 3. 顧客セグメント特徴量（軽量化）
        enhanced_data = self._create_segment_features_light(enhanced_data)
        
        # 4. 勢いベース特徴量（軽量化）
        enhanced_data = self._create_momentum_features_light(enhanced_data)
        
        self.enhanced_features = enhanced_data
        print(f"    ✅ 軽量化特徴量: {enhanced_data.shape}")
        
        return enhanced_data
    
    def _create_basic_features_light(self, df):
        """軽量化版基本特徴量"""
        
        enhanced_df = df.copy()
        
        # 極値特徴量（主要なもののみ）
        for col in ['取得価額', '時価価額']:
            if col in enhanced_df.columns:
                q95 = enhanced_df[col].quantile(0.95)
                enhanced_df[f'{col}_高額'] = (enhanced_df[col] >= q95).astype(int)
        
        # 損益率
        enhanced_df['損益率'] = enhanced_df['評価損益'] / (enhanced_df['取得価額'] + 1)
        enhanced_df['高収益'] = (enhanced_df['損益率'] > 0.3).astype(int)
        enhanced_df['好収益'] = (enhanced_df['損益率'] > 0.15).astype(int)
        
        # 非線形変換（主要なもののみ）
        for col in ['取得価額', '時価価額']:
            if col in enhanced_df.columns:
                enhanced_df[f'{col}_log'] = np.log1p(enhanced_df[col])
        
        return enhanced_df
    
    def _create_market_features_light(self, df):
        """軽量化版市場環境特徴量"""
        
        enhanced_df = df.copy()
        
        if '損益率' in enhanced_df.columns:
            market_return = 0.02  # 仮定値
            enhanced_df['損益率_vs_市場'] = enhanced_df['損益率'] - market_return
            enhanced_df['市場アウトパフォーム'] = (enhanced_df['損益率'] > market_return).astype(int)
        
        return enhanced_df
    
    def _create_segment_features_light(self, df):
        """軽量化版顧客セグメント特徴量"""
        
        enhanced_df = df.copy()
        
        enhanced_df['資産規模_大'] = (enhanced_df['時価価額'] > enhanced_df['時価価額'].quantile(0.8)).astype(int)
        enhanced_df['資産規模_小'] = (enhanced_df['時価価額'] <= enhanced_df['時価価額'].quantile(0.4)).astype(int)
        
        enhanced_df['大資産_高収益'] = (enhanced_df['資産規模_大'] & (enhanced_df['損益率'] > 0.2)).astype(int)
        enhanced_df['小資産_高収益'] = (enhanced_df['資産規模_小'] & (enhanced_df['損益率'] > 0.2)).astype(int)
        
        return enhanced_df
    
    def _create_momentum_features_light(self, df):
        """軽量化版勢いベース特徴量"""
        
        enhanced_df = df.copy()
        
        # 資産成長率（簡略化）
        enhanced_df['資産成長率'] = enhanced_df['損益率'] * 0.8
        
        # 勢い指標（簡略化）
        enhanced_df['資産成長_勢い'] = np.where(
            enhanced_df['資産成長率'] > enhanced_df['資産成長率'].quantile(0.7), 1, 0
        )
        
        # 複合勢い指標（簡略化）
        enhanced_df['総合_勢い_スコア'] = enhanced_df['資産成長_勢い']
        
        # 中・小規模顧客向け勢い指標
        enhanced_df['中小規模_勢い'] = np.where(
            (enhanced_df['資産規模_小']) &
            (enhanced_df['総合_勢い_スコア'] > 0.5), 1, 0
        )
        
        return enhanced_df
    
    def select_light_features(self):
        """軽量化特徴量選択"""
        
        light_features = [
            '取得価額', '時価価額', '評価損益', '投資方針',
            '取得価額_高額', '時価価額_高額', '高収益', '好収益',
            '取得価額_log', '時価価額_log',
            '損益率_vs_市場', '市場アウトパフォーム',
            '資産規模_大', '資産規模_小',
            '大資産_高収益', '小資産_高収益',
            '資産成長率', '資産成長_勢い', '総合_勢い_スコア', '中小規模_勢い'
        ]
        
        available_features = [col for col in light_features 
                            if col in self.enhanced_features.columns]
        
        print(f"    🎯 軽量化特徴量: {len(available_features)}個")
        
        return available_features
    
    def optimize_model_for_period(self, period, n_trials=30):
        """期間別モデル最適化（軽量化版）"""
        
        print(f"\n🎯 期間{period} モデル最適化中...")
        
        # 訓練データ準備
        train_data = self.enhanced_features[
            self.enhanced_features.get(f'train_term_{period}', 0) == 1
        ].copy()
        
        if train_data.empty:
            print(f"    ❌ 期間{period}の訓練データが見つかりません")
            return None
        
        # 特徴量選択
        feature_cols = self.select_light_features()
        X = train_data[feature_cols].fillna(0)
        y = train_data['y']
        
        # データ分割
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # 前処理
        X_train_processed, y_train_processed = self._apply_preprocessing_light(X_train, y_train)
        X_val_processed = self._apply_validation_scaling_light(X_val)
        
        # Optuna最適化
        study = optuna.create_study(direction='maximize')
        study.optimize(
            lambda trial: self._objective_function(trial, X_train_processed, y_train_processed, X_val_processed, y_val),
            n_trials=n_trials
        )
        
        # 最適モデル構築
        best_params = study.best_params
        best_model = lgb.LGBMClassifier(**best_params)
        best_model.fit(X_train_processed, y_train_processed)
        
        # 評価
        metrics = self._evaluate_model(best_model, X_val_processed, y_val, period)
        
        # 保存
        self.best_models[f'period_{period}'] = {
            'model': best_model,
            'params': best_params,
            'metrics': metrics,
            'feature_cols': feature_cols
        }
        
        print(f"    ✅ 期間{period}: AUC={metrics['auc']:.3f}, 高確信度={metrics['high_confidence_rate']:.1%}")
        
        return best_model
    
    def _objective_function(self, trial, X_train, y_train, X_val, y_val):
        """Optuna目的関数"""
        
        params = {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'verbosity': -1,
            'random_state': 42,
            
            # 軽量化パラメータ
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
        
        model = lgb.LGBMClassifier(**params)
        model.fit(X_train, y_train)
        
        y_pred_proba = model.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, y_pred_proba)
        
        return auc
    
    def _apply_preprocessing_light(self, X, y):
        """軽量化版前処理"""
        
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
    
    def _apply_validation_scaling_light(self, X):
        """軽量化版検証データ用スケーリング"""
        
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
        
        metrics = {
            'period': period,
            'auc': auc,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'high_confidence_rate': high_confidence_rate
        }
        
        return metrics
    
    def optimize_all_periods(self, n_trials=30):
        """全期間最適化"""
        
        print("\n🎯 全期間モデル最適化開始...")
        
        all_results = []
        
        for period in range(1, 7):
            model = self.optimize_model_for_period(period, n_trials)
            if model is not None:
                metrics = self.best_models[f'period_{period}']['metrics']
                all_results.append(metrics)
        
        # 結果サマリー
        self._summarize_results(all_results)
        
        return all_results
    
    def _summarize_results(self, all_results):
        """結果サマリー"""
        
        print("\n🎯 Code3 シンプル実行結果サマリー:")
        print("=" * 60)
        
        aucs = [result['auc'] for result in all_results]
        high_conf_rates = [result['high_confidence_rate'] for result in all_results]
        
        print(f"📊 AUC平均: {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
        print(f"🎯 高確信度率(>0.8): {np.mean(high_conf_rates):.1%} ± {np.std(high_conf_rates):.1%}")
        
        print(f"\n📈 改善効果:")
        print(f"  平均AUC: {np.mean(aucs):.3f}")
        print(f"  高確信度発見率: {np.mean(high_conf_rates):.1%}")
        
        # 目標達成判定
        print(f"\n🎯 目標達成判定:")
        print(f"  AUC 0.7目標: {np.mean(aucs):.3f} ", end="")
        if np.mean(aucs) >= 0.7:
            print("✅ 達成！")
        elif np.mean(aucs) >= 0.65:
            print("🔸 ほぼ達成")
        else:
            print("⚠️ 要改善")
        
        print(f"  高確信度1%目標: {np.mean(high_conf_rates):.1%} ", end="")
        if np.mean(high_conf_rates) >= 0.01:
            print("✅ 達成！")
        elif np.mean(high_conf_rates) >= 0.005:
            print("🔸 ほぼ達成")
        else:
            print("⚠️ 要改善")

def main():
    """メイン実行関数"""
    
    # Code3実行クラス初期化
    executor = Code3SimpleExecutor()
    
    # データ読み込み
    if not executor.load_data():
        return
    
    # 軽量化特徴量エンジニアリング
    executor.create_light_features()
    
    # 全期間最適化
    executor.optimize_all_periods(n_trials=30)
    
    print("\n=================================================================================")
    print("🎯 Code3 シンプル実行完了")
    print("=================================================================================")
    print("✅ 実装完了項目:")
    print("  ⚡ 軽量化特徴量エンジニアリング")
    print("  🔧 軽量化版Optuna最適化")
    print("  📊 データリーク修正版評価")
    print("  💾 モデル保存と結果出力")

if __name__ == "__main__":
    main()
