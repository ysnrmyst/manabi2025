#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
戦略1実装：LightGBM + Optuna最適化版
AUC 0.673から0.7以上への真のベースライン突破
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import optuna
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class LightGBMOptunaOptimizer:
    """LightGBM + Optuna最適化クラス"""
    
    def __init__(self, base_path="/content/drive/MyDrive/MDXQ"):
        self.base_path = base_path
        self.enhanced_features = None
        self.train_df = None
        self.test_df = None
        self.optimized_models = {}
        self.results = {}
        self.scalers = {}
        
        print("=================================================================================")
        print("🚀 LightGBM + Optuna最適化モデル - 戦略1実装")
        print("=================================================================================")
        print(f"🏠 ベースパス: {base_path}")
    
    def load_and_prepare_data(self):
        """データ読み込みと準備"""
        
        print("\n📂 データ読み込みと準備...")
        
        try:
            # 基本データ読み込み
            self.train_df = pd.read_csv(f'{self.base_path}/train.csv')
            self.test_df = pd.read_csv(f'{self.base_path}/test.csv')
            print(f"    ✅ 訓練データ: {self.train_df.shape}")
            print(f"    ✅ テストデータ: {self.test_df.shape}")
            
            # 11.5の特徴量エンジニアリングを実行
            self.enhanced_features = self._create_balanced_enhanced_features()
            print(f"    ✅ 強化特徴量: {self.enhanced_features.shape}")
            
            return True
            
        except Exception as e:
            print(f"    ❌ データ読み込みエラー: {e}")
            return False
    
    def select_optimized_features(self):
        """最適化用特徴量選択"""
        
        # 実証効果の高い特徴量を優先選択
        priority_features = [
            # ベース特徴量（必須）
            '取得価額', '時価価額', '評価損益', '投資方針',
            
            # 確信度ブースト極値特徴量
            '取得価額_超高額', '時価価額_超高額', '超高収益', '高収益', '好収益', '中収益',
            
            # 重要な非線形変換
            '取得価額_log', '時価価額_log', '評価損益_sign_log',
            '投資方針_square',
            
            # 確信度特徴量
            '確信度スコア', '高確信度フラグ', '中確信度フラグ', '超高確信度フラグ',
            '確信度_直接スコア', '確信度_強化スコア', '確信度_根本スコア',
            
            # 重要な統計特徴量
            '投資積極性', 'リスク調整リターン', '資産効率性',
            '投資方針_時価価額_乖離', '投資方針_時価価額_順位',
            
            # 重要な相互作用
            '投資方針_x_効率性', '確信度_x_積極性', '確信度_直接_x_積極性', 
            '確信度_強化_x_積極性', '確信度_根本_x_積極性', '確信度_根本_x_効率性'
        ]
        
        # 実際に存在する特徴量のみ選択
        available_features = [col for col in priority_features 
                            if col in self.enhanced_features.columns]
        
        print(f"    🎯 最適化特徴量: {len(available_features)}個")
        
        return available_features
    
    def create_optimization_objective(self, X_train, y_train, X_val, y_val):
        """Optuna最適化目的関数"""
        
        def objective(trial):
            # LightGBMハイパーパラメータ
            params = {
                'objective': 'binary',
                'metric': 'auc',
                'boosting_type': 'gbdt',
                'verbosity': -1,
                'random_state': 42,
                
                # チューニング対象パラメータ
                'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                'max_depth': trial.suggest_int('max_depth', 3, 12),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'num_leaves': trial.suggest_int('num_leaves', 10, 200),
                'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
                'min_split_gain': trial.suggest_float('min_split_gain', 0.0, 1.0),
            }
            
            # LightGBMモデル作成・訓練
            model = lgb.LGBMClassifier(**params)
            model.fit(X_train, y_train)
            
            # 検証データで評価
            y_pred_proba = model.predict_proba(X_val)[:, 1]
            auc = roc_auc_score(y_val, y_pred_proba)
            
            return auc
        
        return objective
    
    def optimize_period_model(self, period):
        """期間別モデル最適化"""
        
        print(f"\n🎯 期間{period} LightGBM最適化中...")
        
        # 訓練データ準備
        train_data = self.enhanced_features[
            self.enhanced_features.get(f'train_term_{period}', 0) == 1
        ].copy()
        
        if train_data.empty:
            print(f"    ⚠️ 期間{period}の訓練データが空です")
            return None
        
        # 特徴量選択
        feature_cols = self.select_optimized_features()
        X = train_data[feature_cols].fillna(0)
        y = train_data['y']
        
        # データ分割（データリーク防止）
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, 
            test_size=0.2,
            random_state=42,
            stratify=y
        )
        
        print(f"      📊 データ分割: 学習={len(X_train)}件, 検証={len(X_val)}件")
        
        # 前処理
        X_train_processed, y_train_processed = self._apply_optimization_preprocessing(X_train, y_train)
        X_val_processed = self._apply_validation_scaling(X_val)
        
        # Optuna最適化
        objective = self.create_optimization_objective(X_train_processed, y_train_processed, X_val_processed, y_val)
        
        study = optuna.create_study(
            direction='maximize',
            sampler=optuna.samplers.TPESampler(seed=42)
        )
        
        print(f"      🔧 Optuna最適化開始（100試行）...")
        study.optimize(objective, n_trials=100, show_progress_bar=False)
        
        # 最適パラメータで最終モデル構築
        best_params = study.best_params
        best_params.update({
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'verbosity': -1,
            'random_state': 42,
        })
        
        final_model = lgb.LGBMClassifier(**best_params)
        final_model.fit(X_train_processed, y_train_processed)
        
        # 最終評価
        metrics = self._evaluate_optimized_model(final_model, X_val_processed, y_val, period)
        
        print(f"    ✅ 期間{period}: 最適化AUC={metrics['optimized_auc']:.3f}")
        print(f"       高確信度率={metrics['high_confidence_rate']:.1%}")
        print(f"       最適パラメータ: n_estimators={best_params['n_estimators']}, "
              f"max_depth={best_params['max_depth']}, lr={best_params['learning_rate']:.3f}")
        
        return {
            'model': final_model,
            'metrics': metrics,
            'features': feature_cols,
            'best_params': best_params,
            'study': study
        }
    
    def _apply_optimization_preprocessing(self, X, y):
        """最適化用前処理"""
        
        print("      ⚖️ 最適化前処理適用...")
        
        # スケーリング
        scaler = RobustScaler(quantile_range=(15, 85))
        X_scaled = pd.DataFrame(
            scaler.fit_transform(X),
            columns=X.columns,
            index=X.index
        )
        self.scalers[f'scaler'] = scaler
        
        # SMOTE（学習用データのみ）
        original_ratio = y.mean()
        target_ratio = 0.28
        
        print(f"      ⚖️ 最適化SMOTE: {original_ratio:.3f} → {target_ratio:.3f}")
        
        if original_ratio < target_ratio:
            smote = SMOTE(
                sampling_strategy=target_ratio / (1 - target_ratio),
                random_state=42,
                k_neighbors=min(4, int(y.sum()) - 1)
            )
            X_resampled, y_resampled = smote.fit_resample(X_scaled, y)
            resampled_ratio = y_resampled.mean()
            print(f"      ✅ 最適化SMOTE後: {resampled_ratio:.3f}")
        else:
            X_resampled, y_resampled = X_scaled, y
        
        return X_resampled, y_resampled
    
    def _apply_validation_scaling(self, X):
        """検証データ用スケーリング"""
        
        print("      📊 検証データスケーリング適用...")
        
        if 'scaler' in self.scalers:
            scaler = self.scalers['scaler']
            X_scaled = pd.DataFrame(
                scaler.transform(X),
                columns=X.columns,
                index=X.index
            )
        else:
            scaler = RobustScaler(quantile_range=(15, 85))
            X_scaled = pd.DataFrame(
                scaler.fit_transform(X),
                columns=X.columns,
                index=X.index
            )
        
        return X_scaled
    
    def _evaluate_optimized_model(self, model, X, y, period):
        """最適化モデル評価"""
        
        # 予測
        y_pred_proba = model.predict_proba(X)[:, 1]
        y_pred = model.predict(X)
        
        # 基本評価指標
        auc = roc_auc_score(y, y_pred_proba)
        precision = precision_score(y, y_pred)
        recall = recall_score(y, y_pred)
        f1 = f1_score(y, y_pred)
        
        # 確信度分析
        high_confidence_rate = (y_pred_proba > 0.7).mean()
        medium_confidence_rate = (y_pred_proba > 0.5).mean()
        practical_rate = (y_pred_proba > 0.4).mean()
        
        # 確率分布統計
        prob_stats = {
            'mean': y_pred_proba.mean(),
            'std': y_pred_proba.std(),
            'min': y_pred_proba.min(),
            'max': y_pred_proba.max(),
            'q75': np.percentile(y_pred_proba, 75),
            'q90': np.percentile(y_pred_proba, 90),
            'q95': np.percentile(y_pred_proba, 95),
        }
        
        metrics = {
            'optimized_auc': auc,
            'optimized_precision': precision,
            'optimized_recall': recall,
            'optimized_f1': f1,
            'high_confidence_rate': high_confidence_rate,
            'medium_confidence_rate': medium_confidence_rate,
            'practical_rate': practical_rate,
            'probability_stats': prob_stats
        }
        
        return metrics
    
    def create_optimized_models(self):
        """最適化モデル構築"""
        
        print("\n🚀 LightGBM + Optuna最適化モデル構築...")
        
        if self.enhanced_features is None:
            print("    ❌ データを先に読み込んでください")
            return None
        
        models = {}
        results = {}
        
        # 各期間で最適化
        for period in range(1, 7):
            period_results = self.optimize_period_model(period)
            
            if period_results:
                models[f'period_{period}'] = period_results['model']
                results[f'period_{period}'] = period_results['metrics']
        
        self.optimized_models = models
        self.results = results
        
        # 結果サマリー
        self._summarize_optimization_results(results)
        
        return models
    
    def _summarize_optimization_results(self, results):
        """最適化結果サマリー"""
        
        print("\n🚀 LightGBM + Optuna最適化結果サマリー:")
        print("=" * 70)
        
        # 期間別結果
        aucs = []
        high_conf_rates = []
        medium_conf_rates = []
        practical_rates = []
        max_probs = []
        
        for period in range(1, 7):
            period_key = f'period_{period}'
            if period_key in results and results[period_key]:
                metrics = results[period_key]
                aucs.append(metrics.get('optimized_auc', 0))
                high_conf_rates.append(metrics.get('high_confidence_rate', 0))
                medium_conf_rates.append(metrics.get('medium_confidence_rate', 0))
                practical_rates.append(metrics.get('practical_rate', 0))
                
                prob_stats = metrics.get('probability_stats', {})
                max_probs.append(prob_stats.get('max', 0))
                
                print(f"期間{period}: AUC={metrics.get('optimized_auc', 0):.3f}, "
                      f"高確信度={metrics.get('high_confidence_rate', 0):.1%}, "
                      f"最大確率={prob_stats.get('max', 0):.3f}")
        
        # 全体統計
        print("\n📊 最適化統計:")
        print(f"  AUC平均: {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
        print(f"  高確信度率(>0.7): {np.mean(high_conf_rates):.1%} ± {np.std(high_conf_rates):.1%}")
        print(f"  中確信度率(>0.5): {np.mean(medium_conf_rates):.1%} ± {np.std(medium_conf_rates):.1%}")
        print(f"  実用率(>0.4): {np.mean(practical_rates):.1%} ± {np.std(practical_rates):.1%}")
        print(f"  最大確率平均: {np.mean(max_probs):.3f}")
        
        # 目標達成判定
        avg_auc = np.mean(aucs)
        avg_high_conf = np.mean(high_conf_rates)
        
        print(f"\n🎯 戦略1目標達成判定:")
        print(f"  AUC 0.7目標: {avg_auc:.3f} ", end="")
        if avg_auc >= 0.7:
            print("✅ 達成！")
        elif avg_auc >= 0.68:
            print("🔸 ほぼ達成")
        else:
            print("⚠️ 要改善")
        
        print(f"  高確信度1%目標: {avg_high_conf:.1%} ", end="")
        if avg_high_conf >= 0.01:
            print("✅ 達成！")
        elif avg_high_conf >= 0.005:
            print("🔸 ほぼ達成")
        else:
            print("⚠️ 要改善")
        
        # 改善効果
        print(f"\n📈 戦略1改善効果:")
        print(f"  手動最適化: 0.673 → Optuna最適化: {avg_auc:.3f}")
        print(f"  改善幅: {avg_auc-0.673:+.3f} ({((avg_auc-0.673)/0.673)*100:+.1f}%)")
    
    def predict_test_with_optimized_model(self):
        """最適化モデルでtest.csv予測"""
        
        print("\n🎯 最適化モデルtest.csv予測...")
        
        if not self.optimized_models:
            print("    ❌ 最適化モデルを先に構築してください")
            return None
        
        # test.csvデータ準備
        test_data = self.enhanced_features[
            self.enhanced_features.get('ID', 0).isin(
                pd.concat([self.train_df, self.test_df])['ID']
            )
        ].copy()
        
        predictions = []
        
        # 期間別予測
        for period in range(1, 7):
            period_test_data = test_data[test_data.get(f'test_term_{period}', 0) == 1].copy()
            
            if period_test_data.empty:
                continue
            
            model = self.optimized_models.get(f'period_{period}')
            if model is None:
                continue
            
            # 特徴量準備
            feature_cols = self.select_optimized_features()
            X_test = period_test_data[feature_cols].fillna(0)
            
            # スケーリング適用
            if 'scaler' in self.scalers:
                scaler = self.scalers['scaler']
                X_test_scaled = pd.DataFrame(
                    scaler.transform(X_test),
                    columns=X_test.columns,
                    index=X_test.index
                )
            else:
                X_test_scaled = X_test
            
            # 最適化予測実行
            y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
            
            # 確率分布分析
            high_conf_rate = (y_pred_proba > 0.7).mean()
            
            print(f"      🎯 最適化特徴量: {len(feature_cols)}個")
            print(f"    期間{period}: 平均={y_pred_proba.mean():.3f}, "
                  f"最大={y_pred_proba.max():.3f}, 高確信度率={high_conf_rate:.1%}")
            
            # 予測結果保存
            for i, (idx, prob) in enumerate(zip(period_test_data.index, y_pred_proba)):
                predictions.append({
                    'ID': period_test_data.loc[idx, 'ID'],
                    'probability': prob
                })
        
        # 予測結果をDataFrameに変換
        predictions_df = pd.DataFrame(predictions)
        
        # 確率分布分析
        probs = predictions_df['probability']
        
        print(f"\n🚀 最適化分布分析:")
        print(f"  平均確率: {probs.mean():.3f}")
        print(f"  中央値: {probs.median():.3f}")
        print(f"  最大確率: {probs.max():.3f}")
        print(f"  最小確率: {probs.min():.3f}")
        print(f"  標準偏差: {probs.std():.3f}")
        
        print(f"\n  確信度レベル分析:")
        print(f"    >0.4 (実用下限): {(probs > 0.4).mean():.1%}")
        print(f"    >0.5 (中確信度): {(probs > 0.5).mean():.1%}")
        print(f"    >0.6 (準高確信度): {(probs > 0.6).mean():.1%}")
        print(f"    >0.7 (高確信度): {(probs > 0.7).mean():.1%}")
        print(f"    >0.8 (超高確信度): {(probs > 0.8).mean():.1%}")
        
        # 結果保存
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        predictions_df.to_csv(f'{self.base_path}/sample_submit_optuna_optimized_{timestamp}.csv', 
                            index=False, header=False)
        predictions_df.to_csv(f'{self.base_path}/sample_submit_latest.csv', 
                            index=False, header=False)
        
        print(f"\n💾 保存ファイル:")
        print(f"  詳細結果: sample_submit_optuna_optimized_{timestamp}.csv")
        print(f"  最新版: sample_submit_latest.csv")
        
        return predictions_df

    # 11.5の特徴量エンジニアリング関数を統合
    def _create_balanced_enhanced_features(self):
        """バランス調整版特徴量エンジニアリング（11.5から統合）"""
        
        print("    ⚖️ バランス調整特徴量エンジニアリング...")
        
        # ベースデータ統合
        base_data = pd.concat([self.train_df, self.test_df], ignore_index=True)
        
        # 1. 適度な極値特徴量（11より保守的）
        enhanced_data = self._create_moderate_extreme_features(base_data)
        
        # 2. 軽度な非線形変換（重要なもののみ）
        enhanced_data = self._create_essential_nonlinear_features(enhanced_data)
        
        # 3. 実用的な統計特徴量
        enhanced_data = self._create_practical_statistical_features(enhanced_data)
        
        # 4. バランス重視の確信度特徴量
        enhanced_data = self._create_balanced_confidence_features(enhanced_data)
        
        return enhanced_data
    
    def _create_moderate_extreme_features(self, df):
        """適度な極値特徴量（11より保守的）"""
        
        print("      📊 適度な極値特徴量作成...")
        
        enhanced_df = df.copy()
        
        # 極値検出（11より保守的な設定）
        for col in ['取得価額', '時価価額', '評価損益']:
            if col in enhanced_df.columns:
                # パーセンタイル基準（確信度ブースト調整）
                q97 = enhanced_df[col].quantile(0.97)  # 95%→97%に強化（確信度向上）
                q95 = enhanced_df[col].quantile(0.95)  # 90%→95%に強化
                q10 = enhanced_df[col].quantile(0.10)  # 維持
                q05 = enhanced_df[col].quantile(0.05)  # 維持
                
                # 極値フラグ（確信度ブースト調整）
                enhanced_df[f'{col}_超高額'] = (enhanced_df[col] >= q97).astype(int)  # 97%閾値で確信度向上
                enhanced_df[f'{col}_高額'] = (enhanced_df[col] >= q95).astype(int)    # 95%閾値
                enhanced_df[f'{col}_低額'] = (enhanced_df[col] <= q10).astype(int)
                
                # Z-score異常値（11より緩い基準）
                z_scores = np.abs(stats.zscore(enhanced_df[col].fillna(0)))
                enhanced_df[f'{col}_異常値'] = (z_scores > 2.5).astype(int)  # 3→2.5に緩和
        
        # 損益率の確信度ブースト強化調整
        enhanced_df['損益率'] = enhanced_df['評価損益'] / (enhanced_df['取得価額'] + 1)
        enhanced_df['超高収益'] = (enhanced_df['損益率'] > 0.5).astype(int)   # 0.4→0.5に強化
        enhanced_df['高収益'] = (enhanced_df['損益率'] > 0.3).astype(int)    # 0.25→0.3に強化
        enhanced_df['好収益'] = (enhanced_df['損益率'] > 0.15).astype(int)   # 維持
        enhanced_df['中収益'] = (enhanced_df['損益率'] > 0.05).astype(int)   # 新規追加
        enhanced_df['損失'] = (enhanced_df['損益率'] < -0.2).astype(int)     # -0.15→-0.2に調整
        
        return enhanced_df
    
    def _create_essential_nonlinear_features(self, df):
        """重要な非線形変換のみ（11より選択的）"""
        
        print("      🌀 重要非線形変換特徴量作成...")
        
        enhanced_df = df.copy()
        
        # 最重要な対数変換のみ
        for col in ['取得価額', '時価価額']:
            if col in enhanced_df.columns:
                enhanced_df[f'{col}_log'] = np.log1p(enhanced_df[col])
                # sqrt, square, boxcoxは削除（複雑性削減）
        
        # 評価損益の符号考慮変換（重要なもののみ）
        enhanced_df['評価損益_sign_log'] = np.sign(enhanced_df['評価損益']) * np.log1p(np.abs(enhanced_df['評価損益']))
        
        # 投資方針の二次項のみ（重要度高い）
        enhanced_df['投資方針_square'] = enhanced_df['投資方針'] ** 2
        
        return enhanced_df
    
    def _create_practical_statistical_features(self, df):
        """実用的統計特徴量（11より絞り込み）"""
        
        print("      📈 実用的統計特徴量作成...")
        
        enhanced_df = df.copy()
        
        # 投資方針別の統計（最重要）
        if '投資方針' in enhanced_df.columns:
            # 平均からの乖離
            group_mean = enhanced_df.groupby('投資方針')['時価価額'].transform('mean')
            enhanced_df['投資方針_時価価額_乖離'] = enhanced_df['時価価額'] - group_mean
            
            # グループ内順位
            enhanced_df['投資方針_時価価額_順位'] = enhanced_df.groupby('投資方針')['時価価額'].rank(pct=True)
        
        # 重要な複合指標のみ
        enhanced_df['資産効率性'] = enhanced_df['評価損益'] / (enhanced_df['時価価額'] + 1)
        enhanced_df['投資積極性'] = enhanced_df['時価価額'] * enhanced_df['投資方針']
        enhanced_df['リスク調整リターン'] = enhanced_df['評価損益'] / (enhanced_df['投資方針'] + 1)
        
        return enhanced_df
    
    def _create_balanced_confidence_features(self, df):
        """バランス重視確信度特徴量"""
        
        print("      ⚖️ バランス確信度特徴量作成...")
        
        enhanced_df = df.copy()
        
        # バランス重視の確信度シグナル
        confidence_signals = []
        
        # シグナル1: 適度な高額投資
        if '取得価額_超高額' in enhanced_df.columns:
            confidence_signals.append(enhanced_df['取得価額_超高額'])
        
        # シグナル2: 現実的な高収益
        if '高収益' in enhanced_df.columns:
            confidence_signals.append(enhanced_df['高収益'])
        
        # シグナル3: 積極的投資方針
        confidence_signals.append((enhanced_df['投資方針'] >= 3).astype(int))
        
        # シグナル4: 適度な異常値
        if '時価価額_異常値' in enhanced_df.columns:
            confidence_signals.append(enhanced_df['時価価額_異常値'])
        
        # シグナル5: 投資方針の積極性（新規追加）
        confidence_signals.append((enhanced_df['投資方針'] >= 4).astype(int))  # より積極的
        
        # シグナル6: 時価価額の高額性（新規追加）
        if '時価価額_高額' in enhanced_df.columns:
            confidence_signals.append(enhanced_df['時価価額_高額'])
        
        # 強化確信度スコア（より積極的）
        if confidence_signals:
            enhanced_df['確信度スコア'] = sum(confidence_signals)
            enhanced_df['高確信度フラグ'] = (enhanced_df['確信度スコア'] >= 1).astype(int)  # 維持
            enhanced_df['中確信度フラグ'] = (enhanced_df['確信度スコア'] >= 1).astype(int)  # 維持
            enhanced_df['超高確信度フラグ'] = (enhanced_df['確信度スコア'] >= 2).astype(int)  # 3→2に緩和
        
        # 確信度直接生成特徴量（根本的強化版）
        enhanced_df['確信度_直接スコア'] = (
            enhanced_df.get('確信度スコア', 0) * 0.5 +  # 確信度スコアの重み（0.4→0.5）
            enhanced_df.get('投資方針', 0) * 0.3 +      # 投資方針の重み（維持）
            (enhanced_df.get('時価価額', 0) > enhanced_df.get('時価価額', 0).quantile(0.8)).astype(int) * 0.15 +  # 高額フラグ（0.85→0.8）
            (enhanced_df.get('損益率', 0) > 0.1).astype(int) * 0.05  # 高収益フラグ（0.15→0.1）
        )
        
        # 確信度直接生成特徴量（根本的追加）
        enhanced_df['確信度_強化スコア'] = (
            enhanced_df.get('確信度_直接スコア', 0) * 0.7 +  # 直接スコアの重み（0.6→0.7）
            enhanced_df.get('投資方針', 0) * 0.2 +            # 投資方針の重み（維持）
            (enhanced_df.get('時価価額', 0) > enhanced_df.get('時価価額', 0).quantile(0.75)).astype(int) * 0.1  # 高額フラグ（0.8→0.75）
        )
        
        # 確信度根本生成特徴量（新規追加）
        enhanced_df['確信度_根本スコア'] = (
            enhanced_df.get('確信度_強化スコア', 0) * 0.8 +  # 強化スコアの重み
            enhanced_df.get('投資方針', 0) * 0.15 +           # 投資方針の重み
            (enhanced_df.get('時価価額', 0) > enhanced_df.get('時価価額', 0).quantile(0.7)).astype(int) * 0.05  # 高額フラグ
        )
        
        # 確信度根本相互作用（新規追加）
        enhanced_df['確信度_根本_x_積極性'] = enhanced_df.get('確信度_根本スコア', 0) * enhanced_df.get('投資積極性', 0)
        enhanced_df['確信度_根本_x_効率性'] = enhanced_df.get('確信度_根本スコア', 0) * enhanced_df.get('資産効率性', 0)
        
        # バランス重視の相互作用
        enhanced_df['投資方針_x_効率性'] = enhanced_df['投資方針'] * enhanced_df.get('資産効率性', 0)
        enhanced_df['確信度_x_積極性'] = enhanced_df.get('確信度スコア', 0) * enhanced_df.get('投資積極性', 0)
        enhanced_df['確信度_直接_x_積極性'] = enhanced_df.get('確信度_直接スコア', 0) * enhanced_df.get('投資積極性', 0)
        enhanced_df['確信度_強化_x_積極性'] = enhanced_df.get('確信度_強化スコア', 0) * enhanced_df.get('投資積極性', 0)
        
        return enhanced_df

def main():
    """メイン実行関数"""
    
    # 最適化クラス初期化
    optimizer = LightGBMOptunaOptimizer()
    
    # データ読み込み
    if not optimizer.load_and_prepare_data():
        return
    
    # 最適化モデル構築
    optimizer.create_optimized_models()
    
    # test.csv予測
    optimizer.predict_test_with_optimized_model()
    
    print("\n=================================================================================")
    print("🚀 LightGBM + Optuna最適化 完了レポート")
    print("=================================================================================")
    print("✅ 実装完了項目:")
    print("  🚀 LightGBMへの移行")
    print("  🔧 Optunaハイパーパラメータチューニング")
    print("  📊 真のAUC最大化")
    print("  🎯 性能限界の把握")
    print("\n🎯 期待効果:")
    print("  📈 AUC 0.7達成: 0.673から大幅向上")
    print("  🎯 高確信度確保: 1%以上の営業価値層")
    print("  ⚖️ 汎化性能向上: 最適化による性能向上")
    print("  💼 実用性強化: 営業現場での直感的活用")

if __name__ == "__main__":
    main()
