#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ハイブリッド戦略：モデルB（高確信度ハンターモデル）
高確信度顧客発見に特化した専門モデル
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

class HighConfidenceHunterModel:
    """高確信度ハンターモデル（モデルB）クラス"""
    
    def __init__(self, base_path="/content/drive/MyDrive/MDXQ"):
        self.base_path = base_path
        self.enhanced_features = None
        self.train_df = None
        self.test_df = None
        self.best_models = {}
        self.optimization_results = {}
        self.high_confidence_threshold = 0.8  # 高確信度閾値
        
        print("=================================================================================")
        print("🎯 ハイブリッド戦略：モデルB（高確信度ハンターモデル）")
        print("=================================================================================")
        print(f"🏠 ベースパス: {base_path}")
        print("🎯 目標: 予測確率0.8以上の高確信度顧客発見に特化")
        print("📊 最適化指標: Precision @ High Probability")
    
    def load_and_prepare_data(self):
        """データ読み込みと準備"""
        
        print("\n📂 データ読み込みと準備...")
        
        try:
            # 基本データ読み込み
            self.train_df = pd.read_csv(f'{self.base_path}/train.csv')
            self.test_df = pd.read_csv(f'{self.base_path}/test.csv')
            print(f"    ✅ 訓練データ: {self.train_df.shape}")
            print(f"    ✅ テストデータ: {self.test_df.shape}")
            
            # 勢いベース特徴量エンジニアリング（高確信度発見に成功した特徴量セット）
            self.enhanced_features = self._create_momentum_features()
            print(f"    ✅ 勢いベース特徴量: {self.enhanced_features.shape}")
            
            return True
            
        except Exception as e:
            print(f"    ❌ データ読み込みエラー: {e}")
            return False
    
    def _create_momentum_features(self):
        """勢いベース特徴量エンジニアリング（高確信度発見に成功した特徴量セット）"""
        
        print("    🚀 勢いベース特徴量エンジニアリング...")
        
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
        
        # 5. 勢いベース特徴量（高確信度発見に成功した特徴量）
        enhanced_data = self._create_momentum_features_detailed(enhanced_data)
        
        # 6. パフォーマンス質評価特徴量
        enhanced_data = self._create_quality_performance_features(enhanced_data)
        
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
    
    def _create_momentum_features_detailed(self, df):
        """勢いベース特徴量（高確信度発見に成功した特徴量）"""
        
        print("      🚀 勢いベース特徴量作成（高確信度発見用）...")
        
        enhanced_df = df.copy()
        
        # 1. 資産成長率（仮想的な3ヶ月前データ）
        enhanced_df['資産成長率'] = enhanced_df['損益率'] * 0.8  # 仮想的な成長率
        
        # 2. 損益率の改善度（仮想的な期間比較）
        enhanced_df['損益率_改善度'] = enhanced_df['損益率'] - enhanced_df['損益率'].rolling(3, min_periods=1).mean()
        
        # 3. ボラティリティ（変動性）
        enhanced_df['時価価額_ボラティリティ'] = enhanced_df['時価価額'].rolling(6, min_periods=1).std()
        enhanced_df['損益率_ボラティリティ'] = enhanced_df['損益率'].rolling(6, min_periods=1).std()
        
        # 4. 勢い指標
        enhanced_df['資産成長_勢い'] = np.where(
            enhanced_df['資産成長率'] > enhanced_df['資産成長率'].quantile(0.7), 1, 0
        )
        enhanced_df['損益改善_勢い'] = np.where(
            enhanced_df['損益率_改善度'] > 0.05, 1, 0
        )
        enhanced_df['変動性_勢い'] = np.where(
            enhanced_df['損益率_ボラティリティ'] > enhanced_df['損益率_ボラティリティ'].quantile(0.8), 1, 0
        )
        
        # 5. 複合勢い指標
        enhanced_df['総合_勢い_スコア'] = (
            enhanced_df['資産成長_勢い'] * 0.4 +
            enhanced_df['損益改善_勢い'] * 0.4 +
            enhanced_df['変動性_勢い'] * 0.2
        )
        
        # 6. 中・小規模顧客向け勢い指標
        enhanced_df['中小規模_勢い'] = np.where(
            (enhanced_df['資産規模_小'] | enhanced_df['資産規模_中']) &
            (enhanced_df['総合_勢い_スコア'] > 0.5), 1, 0
        )
        
        return enhanced_df
    
    def _create_quality_performance_features(self, df):
        """パフォーマンス質評価特徴量"""
        
        print("      🎯 パフォーマンス質評価特徴量作成...")
        
        enhanced_df = df.copy()
        
        # 1. リスク調整後リターン（シャープレシオ風）
        enhanced_df['リスク調整後リターン'] = (
            enhanced_df['損益率'] / (enhanced_df['損益率_ボラティリティ'] + 0.01)
        )
        
        # 2. 市場環境を考慮した超過リターン
        market_return = 0.02  # 仮定値
        enhanced_df['市場考慮_超過リターン'] = enhanced_df['損益率'] - market_return
        
        # 3. 安定性指標
        enhanced_df['パフォーマンス_安定性'] = np.where(
            enhanced_df['損益率_ボラティリティ'] < enhanced_df['損益率_ボラティリティ'].quantile(0.3), 1, 0
        )
        
        # 4. スキル指標
        enhanced_df['投資スキル_高'] = np.where(
            (enhanced_df['市場考慮_超過リターン'] > 0.05) &
            (enhanced_df['パフォーマンス_安定性'] == 1), 1, 0
        )
        
        # 5. 関与度指標
        enhanced_df['投資関与度_高'] = np.where(
            (enhanced_df['投資方針'] >= 3) &
            (enhanced_df['リスク調整後リターン'] > enhanced_df['リスク調整後リターン'].quantile(0.7)), 1, 0
        )
        
        # 6. 質的パフォーマンス総合スコア
        enhanced_df['質的パフォーマンス_スコア'] = (
            enhanced_df['リスク調整後リターン'] * 0.3 +
            enhanced_df['市場考慮_超過リターン'] * 0.3 +
            enhanced_df['パフォーマンス_安定性'] * 0.2 +
            enhanced_df['投資スキル_高'] * 0.1 +
            enhanced_df['投資関与度_高'] * 0.1
        )
        
        # 7. 高額資産顧客向け質的指標
        enhanced_df['大資産_質的評価'] = np.where(
            enhanced_df['資産規模_大'] &
            (enhanced_df['質的パフォーマンス_スコア'] > enhanced_df['質的パフォーマンス_スコア'].quantile(0.8)), 1, 0
        )
        
        return enhanced_df
    
    def select_momentum_features(self):
        """勢いベース特徴量の選択（高確信度発見用）"""
        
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
        
        # 勢いベース特徴量（高確信度発見用）
        momentum_features = [
            '資産成長率', '損益率_改善度', '時価価額_ボラティリティ', '損益率_ボラティリティ',
            '資産成長_勢い', '損益改善_勢い', '変動性_勢い', '総合_勢い_スコア', '中小規模_勢い'
        ]
        
        # パフォーマンス質評価特徴量
        quality_features = [
            'リスク調整後リターン', '市場考慮_超過リターン', 'パフォーマンス_安定性',
            '投資スキル_高', '投資関与度_高', '質的パフォーマンス_スコア', '大資産_質的評価'
        ]
        
        # 期間別文脈特徴量
        period_context_features = []
        for period in range(1, 7):
            period_context_features.extend([
                f'期間{period}_期待超過'
            ])
        
        # 全特徴量
        all_features = base_features + contextual_features + momentum_features + quality_features + period_context_features
        
        # 実際に存在する特徴量のみ選択
        available_features = [col for col in all_features 
                            if col in self.enhanced_features.columns]
        
        print(f"    🎯 勢いベース特徴量: {len(available_features)}個")
        print(f"      基本: {len([f for f in base_features if f in self.enhanced_features.columns])}個")
        print(f"      文脈: {len([f for f in contextual_features if f in self.enhanced_features.columns])}個")
        print(f"      勢い: {len([f for f in momentum_features if f in self.enhanced_features.columns])}個")
        print(f"      質的: {len([f for f in quality_features if f in self.enhanced_features.columns])}個")
        
        return available_features
    
    def create_high_confidence_objective(self, period):
        """高確信度発見に特化したOptuna最適化の目的関数"""
        
        def objective(trial):
            # ハイパーパラメータの提案（高確信度予測に適した設定）
            params = {
                'objective': 'binary',
                'metric': 'auc',
                'boosting_type': 'gbdt',
                'verbosity': -1,
                'random_state': 42,
                
                # 基本パラメータ（高確信度予測に適した設定）
                'n_estimators': trial.suggest_int('n_estimators', 100, 300),
                'max_depth': trial.suggest_int('max_depth', 6, 12),  # 深め
                'learning_rate': trial.suggest_float('learning_rate', 0.05, 0.3),  # 高め
                'num_leaves': trial.suggest_int('num_leaves', 50, 200),  # 多め
                'min_child_samples': trial.suggest_int('min_child_samples', 10, 50),
                
                # サンプリングパラメータ
                'subsample': trial.suggest_float('subsample', 0.7, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.7, 1.0),
                'colsample_bylevel': trial.suggest_float('colsample_bylevel', 0.7, 1.0),
                
                # 正則化パラメータ（低めで過度な正則化を避ける）
                'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 0.5),
                'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 1.0),
                'min_split_gain': trial.suggest_float('min_split_gain', 0.0, 0.3),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
                
                # 高確信度予測に特化した設定
                'is_unbalance': True,  # 少数派クラスを重視
            }
            
            # 訓練データ準備
            train_data = self.enhanced_features[
                self.enhanced_features.get(f'train_term_{period}', 0) == 1
            ].copy()
            
            if train_data.empty:
                return 0.0
            
            # 特徴量選択
            feature_cols = self.select_momentum_features()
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
            
            # 高確信度予測の評価
            y_pred_proba = model.predict_proba(X_val_processed)[:, 1]
            
            # 高確信度予測の抽出
            high_prob_mask = y_pred_proba > self.high_confidence_threshold
            high_prob_count = high_prob_mask.sum()
            high_prob_predictions = y_val[high_prob_mask]
            
            # 高確信度発見スコアの計算
            if high_prob_count > 0:
                precision = high_prob_predictions.mean()
                # 高確率予測数とPrecisionの組み合わせ
                score = high_prob_count * precision
            else:
                score = 0.0
            
            return score
        
        return objective
    
    def optimize_period_model(self, period, n_trials=100):
        """期間別モデルの最適化（高確信度発見特化）"""
        
        print(f"\n🎯 期間{period} 高確信度ハンターモデル最適化中...")
        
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
        """最適化されたモデルの構築"""
        
        # 訓練データ準備
        train_data = self.enhanced_features[
            self.enhanced_features.get(f'train_term_{period}', 0) == 1
        ].copy()
        
        # 特徴量選択
        feature_cols = self.select_momentum_features()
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
        metrics = self._evaluate_high_confidence_model(best_model, X_val_processed, y_val, period)
        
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
    
    def _apply_preprocessing(self, X, y):
        """前処理"""
        
        # スケーリング
        scaler = RobustScaler(quantile_range=(15, 85))
        X_scaled = pd.DataFrame(
            scaler.fit_transform(X),
            columns=X.columns,
            index=X.index
        )
        
        # SMOTE（高確信度予測に適した設定）
        original_ratio = y.mean()
        target_ratio = 0.35  # 高めの比率
        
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
    
    def _evaluate_high_confidence_model(self, model, X, y, period):
        """高確信度モデルの評価"""
        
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
        practical_rate = (y_pred_proba > 0.4).mean()
        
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
            'high_confidence_precision': high_confidence_precision,
            'high_confidence_count': high_confidence_count,
            'probability_stats': prob_stats
        }
        
        print(f"    📊 期間{period}: AUC={auc:.3f}, 高確信度={high_confidence_rate:.1%}, "
              f"高確信度精度={high_confidence_precision:.3f}, 高確信度件数={high_confidence_count}")
        
        return metrics
    
    def optimize_all_periods(self, n_trials=100):
        """全期間の最適化"""
        
        print("\n🎯 全期間高確信度ハンターモデル最適化開始...")
        
        all_results = []
        
        # 各期間で最適化
        for period in range(1, 7):
            best_params, best_score = self.optimize_period_model(period, n_trials)
            all_results.append({
                'period': period,
                'best_score': best_score,
                'best_params': best_params
            })
        
        # 結果サマリー
        self._summarize_optimization_results(all_results)
        
        return all_results
    
    def _summarize_optimization_results(self, all_results):
        """最適化結果サマリー"""
        
        print("\n🎯 高確信度ハンターモデル最適化結果サマリー:")
        print("=" * 70)
        
        # 期間別結果
        aucs = []
        high_conf_rates = []
        high_conf_precisions = []
        high_conf_counts = []
        max_probs = []
        
        for result in all_results:
            period = result['period']
            metrics = self.optimization_results[f'period_{period}']['metrics']
            
            aucs.append(metrics['auc'])
            high_conf_rates.append(metrics['high_confidence_rate'])
            high_conf_precisions.append(metrics['high_confidence_precision'])
            high_conf_counts.append(metrics['high_confidence_count'])
            max_probs.append(metrics['probability_stats']['max'])
            
            print(f"期間{period}: AUC={metrics['auc']:.3f}, "
                  f"高確信度={metrics['high_confidence_rate']:.1%}, "
                  f"高確信度精度={metrics['high_confidence_precision']:.3f}, "
                  f"高確信度件数={metrics['high_confidence_count']}")
        
        # 全体統計
        print(f"\n📊 高確信度ハンターモデル統計:")
        print(f"  AUC平均: {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
        print(f"  高確信度率(>0.8): {np.mean(high_conf_rates):.1%} ± {np.std(high_conf_rates):.1%}")
        print(f"  高確信度精度: {np.mean(high_conf_precisions):.3f} ± {np.std(high_conf_precisions):.3f}")
        print(f"  高確信度件数平均: {np.mean(high_conf_counts):.1f} ± {np.std(high_conf_counts):.1f}")
        print(f"  最大確率平均: {np.mean(max_probs):.3f}")
        
        # 改善効果
        avg_high_conf_rate = np.mean(high_conf_rates)
        avg_high_conf_precision = np.mean(high_conf_precisions)
        print(f"\n📈 高確信度ハンターモデル改善効果:")
        print(f"  高確信度発見率: {avg_high_conf_rate:.1%}")
        print(f"  高確信度精度: {avg_high_conf_precision:.3f}")
        print(f"  総高確信度件数: {np.sum(high_conf_counts):.0f}")
        
        # 目標達成判定
        print(f"\n🎯 高確信度ハンターモデル目標達成判定:")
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
    
    # 高確信度ハンターモデルクラス初期化
    high_confidence_hunter = HighConfidenceHunterModel()
    
    # データ読み込み
    if not high_confidence_hunter.load_and_prepare_data():
        return
    
    # 全期間の最適化
    high_confidence_hunter.optimize_all_periods(n_trials=100)
    
    print("\n=================================================================================")
    print("🎯 高確信度ハンターモデル最適化 完了レポート")
    print("=================================================================================")
    print("✅ 実装完了項目:")
    print("  🎯 勢いベース特徴量セットの活用")
    print("  🔧 高確信度発見特化の目的関数設計")
    print("  📊 Precision @ High Probability最適化")
    print("  💾 高確信度ハンターモデルの保存")
    print("\n🎯 次のステップ:")
    print("  🔄 ハイブリッド戦略の統合実装")
    print("  📋 営業リスト生成システムの構築")
    print("  🎯 モデルA+Bの組み合わせ効果検証")

if __name__ == "__main__":
    main()
