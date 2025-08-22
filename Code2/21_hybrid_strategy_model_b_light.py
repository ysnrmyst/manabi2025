#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ハイブリッド戦略：モデルB（高確信度ハンターモデル）- 軽量化版
高確信度顧客発見に特化した専門モデル（メモリ効率化）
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

class HighConfidenceHunterModelLight:
    """高確信度ハンターモデル（モデルB）- 軽量化版クラス"""
    
    def __init__(self, base_path="/content/drive/MyDrive/MDXQ"):
        self.base_path = base_path
        self.enhanced_features = None
        self.train_df = None
        self.test_df = None
        self.best_models = {}
        self.optimization_results = {}
        self.high_confidence_threshold = 0.8  # 高確信度閾値
        
        print("=================================================================================")
        print("🎯 ハイブリッド戦略：モデルB（高確信度ハンターモデル）- 軽量化版")
        print("=================================================================================")
        print(f"🏠 ベースパス: {base_path}")
        print("🎯 目標: 予測確率0.8以上の高確信度顧客発見に特化")
        print("📊 最適化指標: Precision @ High Probability")
        print("⚡ 軽量化: メモリ効率化と計算時間短縮")
    
    def load_and_prepare_data(self):
        """データ読み込みと準備"""
        
        print("\n📂 データ読み込みと準備...")
        
        try:
            # 基本データ読み込み
            self.train_df = pd.read_csv(f'{self.base_path}/train.csv')
            self.test_df = pd.read_csv(f'{self.base_path}/test.csv')
            print(f"    ✅ 訓練データ: {self.train_df.shape}")
            print(f"    ✅ テストデータ: {self.test_df.shape}")
            
            # 軽量化版特徴量エンジニアリング
            self.enhanced_features = self._create_light_features()
            print(f"    ✅ 軽量化特徴量: {self.enhanced_features.shape}")
            
            return True
            
        except Exception as e:
            print(f"    ❌ データ読み込みエラー: {e}")
            return False
    
    def _create_light_features(self):
        """軽量化版特徴量エンジニアリング"""
        
        print("    ⚡ 軽量化特徴量エンジニアリング...")
        
        # ベースデータ統合
        base_data = pd.concat([self.train_df, self.test_df], ignore_index=True)
        
        # 1. 基本特徴量エンジニアリング（軽量化）
        enhanced_data = self._create_basic_features_light(base_data)
        
        # 2. 市場環境との相対比較（軽量化）
        enhanced_data = self._create_market_context_features_light(enhanced_data)
        
        # 3. 顧客セグメントとの相対比較（軽量化）
        enhanced_data = self._create_customer_segment_features_light(enhanced_data)
        
        # 4. 勢いベース特徴量（軽量化）
        enhanced_data = self._create_momentum_features_light(enhanced_data)
        
        return enhanced_data
    
    def _create_basic_features_light(self, df):
        """軽量化版基本特徴量エンジニアリング"""
        
        print("      📊 軽量化基本特徴量作成...")
        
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
        
        # 統計特徴量（軽量化）
        if '投資方針' in enhanced_df.columns:
            enhanced_df['投資積極性'] = enhanced_df['時価価額'] * enhanced_df['投資方針']
        
        return enhanced_df
    
    def _create_market_context_features_light(self, df):
        """軽量化版市場環境特徴量"""
        
        print("      📈 軽量化市場環境特徴量作成...")
        
        enhanced_df = df.copy()
        
        # 顧客の損益率 vs 市場リターン
        if '損益率' in enhanced_df.columns:
            market_return = 0.02  # 仮定値
            enhanced_df['損益率_vs_市場'] = enhanced_df['損益率'] - market_return
            enhanced_df['市場アウトパフォーム'] = (enhanced_df['損益率'] > market_return).astype(int)
        
        return enhanced_df
    
    def _create_customer_segment_features_light(self, df):
        """軽量化版顧客セグメント特徴量"""
        
        print("      👥 軽量化顧客セグメント特徴量作成...")
        
        enhanced_df = df.copy()
        
        # 資産規模別の相対パフォーマンス（簡略化）
        enhanced_df['資産規模_大'] = (enhanced_df['時価価額'] > enhanced_df['時価価額'].quantile(0.8)).astype(int)
        enhanced_df['資産規模_小'] = (enhanced_df['時価価額'] <= enhanced_df['時価価額'].quantile(0.4)).astype(int)
        
        # 複合セグメント特徴量（主要なもののみ）
        enhanced_df['大資産_高収益'] = (enhanced_df['資産規模_大'] & (enhanced_df['損益率'] > 0.2)).astype(int)
        enhanced_df['小資産_高収益'] = (enhanced_df['資産規模_小'] & (enhanced_df['損益率'] > 0.2)).astype(int)
        
        return enhanced_df
    
    def _create_momentum_features_light(self, df):
        """軽量化版勢いベース特徴量"""
        
        print("      🚀 軽量化勢いベース特徴量作成...")
        
        enhanced_df = df.copy()
        
        # 1. 資産成長率（簡略化）
        enhanced_df['資産成長率'] = enhanced_df['損益率'] * 0.8  # 仮想的な成長率
        
        # 2. 勢い指標（簡略化）
        enhanced_df['資産成長_勢い'] = np.where(
            enhanced_df['資産成長率'] > enhanced_df['資産成長率'].quantile(0.7), 1, 0
        )
        
        # 3. 複合勢い指標（簡略化）
        enhanced_df['総合_勢い_スコア'] = enhanced_df['資産成長_勢い']
        
        # 4. 中・小規模顧客向け勢い指標
        enhanced_df['中小規模_勢い'] = np.where(
            (enhanced_df['資産規模_小'] | enhanced_df['資産規模_中']) &
            (enhanced_df['総合_勢い_スコア'] > 0.5), 1, 0
        )
        
        return enhanced_df
    
    def select_light_features(self):
        """軽量化特徴量の選択"""
        
        # 軽量化特徴量セット
        light_features = [
            '取得価額', '時価価額', '評価損益', '投資方針',
            '取得価額_高額', '時価価額_高額', '高収益', '好収益',
            '取得価額_log', '時価価額_log',
            '投資積極性',
            '損益率_vs_市場', '市場アウトパフォーム',
            '資産規模_大', '資産規模_小',
            '大資産_高収益', '小資産_高収益',
            '資産成長率', '資産成長_勢い', '総合_勢い_スコア', '中小規模_勢い'
        ]
        
        # 実際に存在する特徴量のみ選択
        available_features = [col for col in light_features 
                            if col in self.enhanced_features.columns]
        
        print(f"    🎯 軽量化特徴量: {len(available_features)}個")
        
        return available_features
    
    def create_high_confidence_objective_light(self, period):
        """軽量化版高確信度発見目的関数"""
        
        def objective(trial):
            # ハイパーパラメータの提案（軽量化版）
            params = {
                'objective': 'binary',
                'metric': 'auc',
                'boosting_type': 'gbdt',
                'verbosity': -1,
                'random_state': 42,
                
                # 基本パラメータ（軽量化）
                'n_estimators': trial.suggest_int('n_estimators', 50, 150),
                'max_depth': trial.suggest_int('max_depth', 4, 8),
                'learning_rate': trial.suggest_float('learning_rate', 0.1, 0.3),
                'num_leaves': trial.suggest_int('num_leaves', 20, 100),
                'min_child_samples': trial.suggest_int('min_child_samples', 20, 50),
                
                # サンプリングパラメータ（軽量化）
                'subsample': trial.suggest_float('subsample', 0.8, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.8, 1.0),
                
                # 正則化パラメータ（軽量化）
                'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 0.3),
                'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 0.5),
                
                # 高確信度予測に特化した設定
                'is_unbalance': True,
            }
            
            # 訓練データ準備
            train_data = self.enhanced_features[
                self.enhanced_features.get(f'train_term_{period}', 0) == 1
            ].copy()
            
            if train_data.empty:
                return 0.0
            
            # 特徴量選択
            feature_cols = self.select_light_features()
            X = train_data[feature_cols].fillna(0)
            y = train_data['y']
            
            # データ分割
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, 
                test_size=0.2,
                random_state=42,
                stratify=y
            )
            
            # 前処理（軽量化）
            X_train_processed, y_train_processed = self._apply_preprocessing_light(X_train, y_train)
            X_val_processed = self._apply_validation_scaling_light(X_val)
            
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
    
    def optimize_period_model_light(self, period, n_trials=50):
        """軽量化版期間別モデルの最適化"""
        
        print(f"\n🎯 期間{period} 軽量化高確信度ハンターモデル最適化中...")
        
        # 最適化目的関数作成
        objective = self.create_high_confidence_objective_light(period)
        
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
        self._build_optimized_model_light(period, best_params, best_score)
        
        return best_params, best_score
    
    def _build_optimized_model_light(self, period, best_params, best_score):
        """軽量化版最適化モデルの構築"""
        
        # 訓練データ準備
        train_data = self.enhanced_features[
            self.enhanced_features.get(f'train_term_{period}', 0) == 1
        ].copy()
        
        # 特徴量選択
        feature_cols = self.select_light_features()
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
        X_train_processed, y_train_processed = self._apply_preprocessing_light(X_train, y_train)
        X_val_processed = self._apply_validation_scaling_light(X_val)
        
        # 最適モデル構築
        best_model = lgb.LGBMClassifier(**best_params)
        best_model.fit(X_train_processed, y_train_processed)
        
        # 評価
        metrics = self._evaluate_high_confidence_model_light(best_model, X_val_processed, y_val, period)
        
        # 結果保存
        self.best_models[f'period_{period}'] = {
            'model': best_model,
            'params': best_params,
            'score': best_score,
            'metrics': metrics,
            'feature_cols': feature_cols
        }
        
        self.optimization_results[f'period_{period}'] = {
            'best_score': best_score,
            'best_params': best_params,
            'metrics': metrics
        }
    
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
        target_ratio = 0.30  # 適度な比率
        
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
    
    def _evaluate_high_confidence_model_light(self, model, X, y, period):
        """軽量化版高確信度モデルの評価"""
        
        # 予測
        y_pred_proba = model.predict_proba(X)[:, 1]
        y_pred = model.predict(X)
        
        # 基本評価指標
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
        
        # 確率分布統計（簡略化）
        prob_stats = {
            'mean': y_pred_proba.mean(),
            'max': y_pred_proba.max(),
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
    
    def optimize_all_periods_light(self, n_trials=50):
        """軽量化版全期間の最適化"""
        
        print("\n🎯 軽量化版全期間高確信度ハンターモデル最適化開始...")
        
        all_results = []
        
        # 各期間で最適化
        for period in range(1, 7):
            best_params, best_score = self.optimize_period_model_light(period, n_trials)
            all_results.append({
                'period': period,
                'best_score': best_score,
                'best_params': best_params
            })
        
        # 結果サマリー
        self._summarize_optimization_results_light(all_results)
        
        return all_results
    
    def _summarize_optimization_results_light(self, all_results):
        """軽量化版最適化結果サマリー"""
        
        print("\n🎯 軽量化版高確信度ハンターモデル最適化結果サマリー:")
        print("=" * 70)
        
        # 期間別結果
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
        
        # 全体統計
        print(f"\n📊 軽量化版高確信度ハンターモデル統計:")
        print(f"  AUC平均: {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
        print(f"  高確信度率(>0.8): {np.mean(high_conf_rates):.1%} ± {np.std(high_conf_rates):.1%}")
        print(f"  高確信度精度: {np.mean(high_conf_precisions):.3f} ± {np.std(high_conf_precisions):.3f}")
        print(f"  高確信度件数平均: {np.mean(high_conf_counts):.1f} ± {np.std(high_conf_counts):.1f}")
        
        # 改善効果
        avg_high_conf_rate = np.mean(high_conf_rates)
        avg_high_conf_precision = np.mean(high_conf_precisions)
        print(f"\n📈 軽量化版高確信度ハンターモデル改善効果:")
        print(f"  高確信度発見率: {avg_high_conf_rate:.1%}")
        print(f"  高確信度精度: {avg_high_conf_precision:.3f}")
        print(f"  総高確信度件数: {np.sum(high_conf_counts):.0f}")
        
        # 目標達成判定
        print(f"\n🎯 軽量化版高確信度ハンターモデル目標達成判定:")
        print(f"  高確信度1%目標: {avg_high_conf_rate:.1%} ", end="")
        if avg_high_conf_rate >= 0.01:
            print("✅ 達成！")
        elif avg_high_conf_rate >= 0.005:
            print("🔸 ほぼ達成")
        else:
            print("⚠️ 要改善")
        
        print(f"  高確信度精度0.5目標: {avg_high_conf_precision:.3f} ", end="")
        if avg_high_conf_precision >= 0.5:
            print("✅ 達成！")
        elif avg_high_conf_precision >= 0.3:
            print("🔸 ほぼ達成")
        else:
            print("⚠️ 要改善")

def main():
    """メイン実行関数"""
    
    # 軽量化版高確信度ハンターモデルクラス初期化
    high_confidence_hunter_light = HighConfidenceHunterModelLight()
    
    # データ読み込み
    if not high_confidence_hunter_light.load_and_prepare_data():
        return
    
    # 全期間の最適化（軽量化版）
    high_confidence_hunter_light.optimize_all_periods_light(n_trials=50)
    
    print("\n=================================================================================")
    print("🎯 軽量化版高確信度ハンターモデル最適化 完了レポート")
    print("=================================================================================")
    print("✅ 実装完了項目:")
    print("  ⚡ 軽量化特徴量エンジニアリング")
    print("  🔧 軽量化版高確信度発見目的関数")
    print("  📊 軽量化版Precision @ High Probability最適化")
    print("  💾 軽量化版高確信度ハンターモデルの保存")
    print("\n🎯 次のステップ:")
    print("  🔄 ハイブリッド戦略の統合実装")
    print("  📋 営業リスト生成システムの構築")
    print("  🎯 モデルA+Bの組み合わせ効果検証")

if __name__ == "__main__":
    main()
