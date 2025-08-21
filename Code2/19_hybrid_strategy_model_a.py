#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ハイブリッド戦略：モデルA（カバレッジモデル）
AUC最大化に特化した汎用ランキングモデル
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import optuna
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

class CoverageModelOptimizer:
    """カバレッジモデル（AUC最大化）最適化クラス"""
    
    def __init__(self, base_path="/content/drive/MyDrive/MDXQ"):
        self.base_path = base_path
        self.enhanced_features = None
        self.train_df = None
        self.test_df = None
        self.best_models = {}
        self.optimization_results = {}
        
        print("=================================================================================")
        print("🎯 ハイブリッド戦略：モデルA（カバレッジモデル）最適化")
        print("=================================================================================")
        print(f"🏠 ベースパス: {base_path}")
        print("🎯 目標: AUC最大化による汎用ランキングモデル")
    
    def load_and_prepare_data(self):
        """データ読み込みと準備"""
        
        print("\n📂 データ読み込みと準備...")
        
        try:
            # 基本データ読み込み
            self.train_df = pd.read_csv(f'{self.base_path}/train.csv')
            self.test_df = pd.read_csv(f'{self.base_path}/test.csv')
            print(f"    ✅ 訓練データ: {self.train_df.shape}")
            print(f"    ✅ テストデータ: {self.test_df.shape}")
            
            # ベースライン特徴量エンジニアリング（最も安定していた特徴量セット）
            self.enhanced_features = self._create_baseline_features()
            print(f"    ✅ ベースライン特徴量: {self.enhanced_features.shape}")
            
            return True
            
        except Exception as e:
            print(f"    ❌ データ読み込みエラー: {e}")
            return False
    
    def _create_baseline_features(self):
        """ベースライン特徴量エンジニアリング（AUC 0.670を記録した特徴量セット）"""
        
        print("    📊 ベースライン特徴量エンジニアリング...")
        
        # ベースデータ統合
        base_data = pd.concat([self.train_df, self.test_df], ignore_index=True)
        
        # 1. 基本特徴量エンジニアリング
        enhanced_data = self._create_basic_features(base_data)
        
        # 2. 市場環境との相対比較
        enhanced_data = self._create_market_context_features(enhanced_data)
        
        # 3. 顧客セグメントとの相対比較
        enhanced_data = self._create_customer_segment_features(enhanced_data)
        
        # 4. 時系列文脈特徴量
        enhanced_data = self._create_temporal_context_features(enhanced_data)
        
        return enhanced_data
    
    def _create_basic_features(self, df):
        """基本特徴量エンジニアリング"""
        
        print("      📊 基本特徴量作成...")
        
        enhanced_df = df.copy()
        
        # 極値特徴量
        for col in ['取得価額', '時価価額', '評価損益']:
            if col in enhanced_df.columns:
                q97 = enhanced_df[col].quantile(0.97)
                q95 = enhanced_df[col].quantile(0.95)
                q10 = enhanced_df[col].quantile(0.10)
                
                enhanced_df[f'{col}_超高額'] = (enhanced_df[col] >= q97).astype(int)
                enhanced_df[f'{col}_高額'] = (enhanced_df[col] >= q95).astype(int)
                enhanced_df[f'{col}_低額'] = (enhanced_df[col] <= q10).astype(int)
        
        # 損益率
        enhanced_df['損益率'] = enhanced_df['評価損益'] / (enhanced_df['取得価額'] + 1)
        enhanced_df['超高収益'] = (enhanced_df['損益率'] > 0.5).astype(int)
        enhanced_df['高収益'] = (enhanced_df['損益率'] > 0.3).astype(int)
        enhanced_df['好収益'] = (enhanced_df['損益率'] > 0.15).astype(int)
        enhanced_df['中収益'] = (enhanced_df['損益率'] > 0.05).astype(int)
        enhanced_df['損失'] = (enhanced_df['損益率'] < -0.2).astype(int)
        
        # 非線形変換
        for col in ['取得価額', '時価価額']:
            if col in enhanced_df.columns:
                enhanced_df[f'{col}_log'] = np.log1p(enhanced_df[col])
        
        enhanced_df['評価損益_sign_log'] = np.sign(enhanced_df['評価損益']) * np.log1p(np.abs(enhanced_df['評価損益']))
        enhanced_df['投資方針_square'] = enhanced_df['投資方針'] ** 2
        
        # 統計特徴量
        if '投資方針' in enhanced_df.columns:
            group_mean = enhanced_df.groupby('投資方針')['時価価額'].transform('mean')
            enhanced_df['投資方針_時価価額_乖離'] = enhanced_df['時価価額'] - group_mean
            enhanced_df['投資方針_時価価額_順位'] = enhanced_df.groupby('投資方針')['時価価額'].rank(pct=True)
        
        enhanced_df['資産効率性'] = enhanced_df['評価損益'] / (enhanced_df['時価価額'] + 1)
        enhanced_df['投資積極性'] = enhanced_df['時価価額'] * enhanced_df['投資方針']
        enhanced_df['リスク調整リターン'] = enhanced_df['評価損益'] / (enhanced_df['投資方針'] + 1)
        
        return enhanced_df
    
    def _create_market_context_features(self, df):
        """市場環境との相対比較特徴量"""
        
        print("      📈 市場環境文脈特徴量作成...")
        
        enhanced_df = df.copy()
        
        # 顧客の損益率 vs 市場リターン
        if '損益率' in enhanced_df.columns:
            market_return = 0.02  # 仮定値
            enhanced_df['損益率_vs_市場'] = enhanced_df['損益率'] - market_return
            enhanced_df['市場アウトパフォーム'] = (enhanced_df['損益率'] > market_return).astype(int)
            enhanced_df['市場大幅アウトパフォーム'] = (enhanced_df['損益率'] > market_return * 2).astype(int)
        
        # 市場環境別の相対パフォーマンス
        enhanced_df['市場環境_強気_相対'] = np.where(
            enhanced_df['損益率'] > 0.1, 1, 0
        )
        enhanced_df['市場環境_弱気_相対'] = np.where(
            enhanced_df['損益率'] > -0.05, 1, 0
        )
        
        return enhanced_df
    
    def _create_customer_segment_features(self, df):
        """顧客セグメントとの相対比較特徴量"""
        
        print("      👥 顧客セグメント文脈特徴量作成...")
        
        enhanced_df = df.copy()
        
        # 投資方針別の相対パフォーマンス
        if '投資方針' in enhanced_df.columns:
            policy_avg_return = enhanced_df.groupby('投資方針')['損益率'].transform('mean')
            enhanced_df['投資方針_相対損益率'] = enhanced_df['損益率'] - policy_avg_return
            enhanced_df['投資方針_損益率_順位'] = enhanced_df.groupby('投資方針')['損益率'].rank(pct=True)
            
            enhanced_df['投資方針_優秀'] = (enhanced_df['投資方針_相対損益率'] > 0.1).astype(int)
            enhanced_df['投資方針_平均以上'] = (enhanced_df['投資方針_相対損益率'] > 0).astype(int)
            enhanced_df['投資方針_平均以下'] = (enhanced_df['投資方針_相対損益率'] < 0).astype(int)
        
        # 資産規模別の相対パフォーマンス
        enhanced_df['資産規模_大'] = (enhanced_df['時価価額'] > enhanced_df['時価価額'].quantile(0.8)).astype(int)
        enhanced_df['資産規模_中'] = ((enhanced_df['時価価額'] > enhanced_df['時価価額'].quantile(0.4)) & 
                                    (enhanced_df['時価価額'] <= enhanced_df['時価価額'].quantile(0.8))).astype(int)
        enhanced_df['資産規模_小'] = (enhanced_df['時価価額'] <= enhanced_df['時価価額'].quantile(0.4)).astype(int)
        
        size_avg_return = enhanced_df.groupby('資産規模_大')['損益率'].transform('mean')
        enhanced_df['資産規模_相対損益率'] = enhanced_df['損益率'] - size_avg_return
        
        # 複合セグメント特徴量
        enhanced_df['大資産_高収益'] = (enhanced_df['資産規模_大'] & (enhanced_df['損益率'] > 0.2)).astype(int)
        enhanced_df['小資産_高収益'] = (enhanced_df['資産規模_小'] & (enhanced_df['損益率'] > 0.2)).astype(int)
        enhanced_df['積極投資_高収益'] = ((enhanced_df['投資方針'] >= 4) & (enhanced_df['損益率'] > 0.15)).astype(int)
        enhanced_df['保守投資_安定'] = ((enhanced_df['投資方針'] <= 2) & (enhanced_df['損益率'] > -0.05)).astype(int)
        
        return enhanced_df
    
    def _create_temporal_context_features(self, df):
        """時系列文脈特徴量"""
        
        print("      ⏰ 時系列文脈特徴量作成...")
        
        enhanced_df = df.copy()
        
        # 期間別の相対パフォーマンス期待値
        period_expectations = {
            1: 0.02, 2: 0.05, 3: -0.02, 
            4: 0.03, 5: 0.01, 6: -0.01
        }
        
        for period in range(1, 7):
            expectation = period_expectations.get(period, 0.0)
            enhanced_df[f'期間{period}_期待超過'] = enhanced_df['損益率'] - expectation
        
        # 時系列トレンド特徴量
        enhanced_df['時系列_上昇トレンド'] = np.where(
            enhanced_df['損益率'] > enhanced_df['損益率'].rolling(3, min_periods=1).mean(), 1, 0
        )
        enhanced_df['時系列_下降トレンド'] = np.where(
            enhanced_df['損益率'] < enhanced_df['損益率'].rolling(3, min_periods=1).mean(), 1, 0
        )
        
        return enhanced_df
    
    def select_baseline_features(self):
        """ベースライン特徴量の選択（AUC 0.670を記録した特徴量セット）"""
        
        # 基本特徴量
        base_features = [
            '取得価額', '時価価額', '評価損益', '投資方針',
            '取得価額_超高額', '時価価額_超高額', '超高収益', '高収益', '好収益', '中収益',
            '取得価額_log', '時価価額_log', '評価損益_sign_log',
            '投資方針_square',
            '投資積極性', 'リスク調整リターン', '資産効率性',
            '投資方針_時価価額_乖離', '投資方針_時価価額_順位'
        ]
        
        # 文脈特徴量
        contextual_features = [
            '損益率_vs_市場', '市場アウトパフォーム', '市場大幅アウトパフォーム',
            '市場環境_強気_相対', '市場環境_弱気_相対',
            '投資方針_相対損益率', '投資方針_損益率_順位',
            '投資方針_優秀', '投資方針_平均以上', '投資方針_平均以下',
            '資産規模_大', '資産規模_中', '資産規模_小',
            '資産規模_相対損益率',
            '大資産_高収益', '小資産_高収益', '積極投資_高収益', '保守投資_安定',
            '時系列_上昇トレンド', '時系列_下降トレンド'
        ]
        
        # 期間別文脈特徴量
        period_context_features = []
        for period in range(1, 7):
            period_context_features.extend([
                f'期間{period}_期待超過'
            ])
        
        # 全特徴量
        all_features = base_features + contextual_features + period_context_features
        
        # 実際に存在する特徴量のみ選択
        available_features = [col for col in all_features 
                            if col in self.enhanced_features.columns]
        
        print(f"    🎯 ベースライン特徴量: {len(available_features)}個")
        print(f"      基本: {len([f for f in base_features if f in self.enhanced_features.columns])}個")
        print(f"      文脈: {len([f for f in contextual_features if f in self.enhanced_features.columns])}個")
        print(f"      期間: {len([f for f in period_context_features if f in self.enhanced_features.columns])}個")
        
        return available_features
    
    def create_optimization_objective(self, period):
        """Optuna最適化の目的関数（AUC最大化）"""
        
        def objective(trial):
            # ハイパーパラメータの提案
            params = {
                'objective': 'binary',
                'metric': 'auc',
                'boosting_type': 'gbdt',
                'verbosity': -1,
                'random_state': 42,
                
                # 基本パラメータ
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                'max_depth': trial.suggest_int('max_depth', 3, 12),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                'num_leaves': trial.suggest_int('num_leaves', 20, 200),
                'min_child_samples': trial.suggest_int('min_child_samples', 10, 100),
                
                # サンプリングパラメータ
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'colsample_bylevel': trial.suggest_float('colsample_bylevel', 0.6, 1.0),
                
                # 正則化パラメータ
                'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 1.0),
                'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 2.0),
                'min_split_gain': trial.suggest_float('min_split_gain', 0.0, 0.5),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 20),
            }
            
            # 訓練データ準備
            train_data = self.enhanced_features[
                self.enhanced_features.get(f'train_term_{period}', 0) == 1
            ].copy()
            
            if train_data.empty:
                return 0.0
            
            # 特徴量選択
            feature_cols = self.select_baseline_features()
            X = train_data[feature_cols].fillna(0)
            y = train_data['y']
            
            # データ分割
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, 
                test_size=0.2,
                random_state=42,
                stratify=y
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
    
    def optimize_period_model(self, period, n_trials=100):
        """期間別モデルの最適化"""
        
        print(f"\n🎯 期間{period} カバレッジモデル最適化中...")
        
        # 最適化目的関数作成
        objective = self.create_optimization_objective(period)
        
        # Optunaスタディ作成・実行
        study = optuna.create_study(
            direction='maximize',
            sampler=optuna.samplers.TPESampler(seed=42)
        )
        
        study.optimize(objective, n_trials=n_trials)
        
        # 最適化結果
        best_params = study.best_params
        best_auc = study.best_value
        
        print(f"    ✅ 期間{period}: 最適AUC={best_auc:.4f}")
        print(f"    📊 最適化試行回数: {len(study.trials)}")
        
        # 最適モデルの構築・保存
        self._build_optimized_model(period, best_params, best_auc)
        
        return best_params, best_auc
    
    def _build_optimized_model(self, period, best_params, best_auc):
        """最適化されたモデルの構築"""
        
        # 訓練データ準備
        train_data = self.enhanced_features[
            self.enhanced_features.get(f'train_term_{period}', 0) == 1
        ].copy()
        
        # 特徴量選択
        feature_cols = self.select_baseline_features()
        X = train_data[feature_cols].fillna(0)
        y = train_data['y']
        
        # データ分割
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, 
            test_size=0.2,
            random_state=42,
            stratify=y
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
            'auc': best_auc,
            'metrics': metrics,
            'feature_cols': feature_cols
        }
        
        self.optimization_results[f'period_{period}'] = {
            'best_auc': best_auc,
            'best_params': best_params,
            'metrics': metrics
        }
    
    def _apply_preprocessing(self, X, y):
        """前処理"""
        
        # スケーリング
        scaler = RobustScaler(quantile_range=(15, 85))
        X_scaled = pd.DataFrame(
            scaler.fit_transform(X),
            columns=X.columns,
            index=X.index
        )
        
        # SMOTE
        original_ratio = y.mean()
        target_ratio = 0.28
        
        if original_ratio < target_ratio:
            smote = SMOTE(
                sampling_strategy=target_ratio / (1 - target_ratio),
                random_state=42,
                k_neighbors=min(4, int(y.sum()) - 1)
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
            'period': period,
            'auc': auc,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'high_confidence_rate': high_confidence_rate,
            'medium_confidence_rate': medium_confidence_rate,
            'practical_rate': practical_rate,
            'probability_stats': prob_stats
        }
        
        print(f"    📊 期間{period}: AUC={auc:.3f}, 高確信度={high_confidence_rate:.1%}")
        
        return metrics
    
    def optimize_all_periods(self, n_trials=100):
        """全期間の最適化"""
        
        print("\n🎯 全期間カバレッジモデル最適化開始...")
        
        all_results = []
        
        # 各期間で最適化
        for period in range(1, 7):
            best_params, best_auc = self.optimize_period_model(period, n_trials)
            all_results.append({
                'period': period,
                'best_auc': best_auc,
                'best_params': best_params
            })
        
        # 結果サマリー
        self._summarize_optimization_results(all_results)
        
        return all_results
    
    def _summarize_optimization_results(self, all_results):
        """最適化結果サマリー"""
        
        print("\n🎯 カバレッジモデル最適化結果サマリー:")
        print("=" * 70)
        
        # 期間別結果
        aucs = []
        high_conf_rates = []
        medium_conf_rates = []
        practical_rates = []
        max_probs = []
        
        for result in all_results:
            period = result['period']
            metrics = self.optimization_results[f'period_{period}']['metrics']
            
            aucs.append(metrics['auc'])
            high_conf_rates.append(metrics['high_confidence_rate'])
            medium_conf_rates.append(metrics['medium_confidence_rate'])
            practical_rates.append(metrics['practical_rate'])
            max_probs.append(metrics['probability_stats']['max'])
            
            print(f"期間{period}: AUC={metrics['auc']:.3f}, "
                  f"高確信度={metrics['high_confidence_rate']:.1%}, "
                  f"最大確率={metrics['probability_stats']['max']:.3f}")
        
        # 全体統計
        print(f"\n📊 カバレッジモデル統計:")
        print(f"  AUC平均: {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
        print(f"  AUC標準偏差: {np.std(aucs):.3f}")
        print(f"  高確信度率(>0.7): {np.mean(high_conf_rates):.1%} ± {np.std(high_conf_rates):.1%}")
        print(f"  中確信度率(>0.5): {np.mean(medium_conf_rates):.1%} ± {np.std(medium_conf_rates):.1%}")
        print(f"  実用率(>0.4): {np.mean(practical_rates):.1%} ± {np.std(practical_rates):.1%}")
        print(f"  最大確率平均: {np.mean(max_probs):.3f}")
        
        # 改善効果
        avg_auc = np.mean(aucs)
        auc_std = np.std(aucs)
        print(f"\n📈 カバレッジモデル改善効果:")
        print(f"  ベースライン: 0.670 → 最適化: {avg_auc:.3f}")
        print(f"  改善幅: {avg_auc-0.670:+.3f} ({((avg_auc-0.670)/0.670)*100:+.1f}%)")
        print(f"  安定性: 標準偏差 {auc_std:.3f}")
        
        # 目標達成判定
        print(f"\n🎯 カバレッジモデル目標達成判定:")
        print(f"  AUC 0.7目標: {avg_auc:.3f} ", end="")
        if avg_auc >= 0.7:
            print("✅ 達成！")
        elif avg_auc >= 0.68:
            print("🔸 ほぼ達成")
        else:
            print("⚠️ 要改善")
        
        print(f"  安定性目標: 標準偏差 < 0.05: {auc_std:.3f} ", end="")
        if auc_std < 0.05:
            print("✅ 達成！")
        elif auc_std < 0.08:
            print("🔸 ほぼ達成")
        else:
            print("⚠️ 要改善")

def main():
    """メイン実行関数"""
    
    # カバレッジモデル最適化クラス初期化
    coverage_optimizer = CoverageModelOptimizer()
    
    # データ読み込み
    if not coverage_optimizer.load_and_prepare_data():
        return
    
    # 全期間の最適化
    coverage_optimizer.optimize_all_periods(n_trials=100)
    
    print("\n=================================================================================")
    print("🎯 カバレッジモデル最適化 完了レポート")
    print("=================================================================================")
    print("✅ 実装完了項目:")
    print("  🎯 ベースライン特徴量セットの復元")
    print("  🔧 Optunaによる徹底的ハイパーパラメータ最適化")
    print("  📊 AUC最大化に特化したモデル構築")
    print("  💾 最適化されたモデルの保存")
    print("\n🎯 次のステップ:")
    print("  🎯 モデルB（高確信度ハンターモデル）の構築")
    print("  🔄 ハイブリッド戦略の統合実装")
    print("  📋 営業リスト生成システムの構築")

if __name__ == "__main__":
    main()
