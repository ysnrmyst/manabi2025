#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
戦略3改善実装：勢いベース特徴量の安定化・頑健化
市場ニュートラル化、リスク調整、正則化強化
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE
from scipy import stats as scipy_stats
import warnings
warnings.filterwarnings('ignore')

class RobustMomentumFeatureEngineer:
    """頑健化勢いベース特徴量エンジニアリングクラス"""
    
    def __init__(self, base_path="/content/drive/MyDrive/MDXQ"):
        self.base_path = base_path
        self.enhanced_features = None
        self.train_df = None
        self.test_df = None
        self.robust_results = {}
        
        print("=================================================================================")
        print("🛡️ 頑健化勢いベース特徴量エンジニアリング - 戦略3安定化")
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
            
            # 特徴量エンジニアリング実行
            self.enhanced_features = self._create_robust_enhanced_features()
            print(f"    ✅ 頑健化特徴量: {self.enhanced_features.shape}")
            
            return True
            
        except Exception as e:
            print(f"    ❌ データ読み込みエラー: {e}")
            return False
    
    def _create_robust_enhanced_features(self):
        """頑健化勢いベース特徴量エンジニアリング"""
        
        print("    🛡️ 頑健化勢いベース特徴量エンジニアリング...")
        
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
        
        # 5. 頑健化勢いベース特徴量（新規追加）
        enhanced_data = self._create_robust_momentum_features(enhanced_data)
        
        # 6. 頑健化パフォーマンス質評価特徴量（新規追加）
        enhanced_data = self._create_robust_quality_features(enhanced_data)
        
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
    
    def _create_robust_momentum_features(self, df):
        """頑健化勢いベース特徴量（戦略1：市場ニュートラル化・リスク調整）"""
        
        print("      🛡️ 頑健化勢いベース特徴量作成...")
        
        enhanced_df = df.copy()
        
        # 1. 市場ニュートラル化（Market Neutralization）
        # 仮想的な市場リターン（期間別に異なる）
        period_market_returns = {
            1: 0.03, 2: 0.05, 3: -0.02, 
            4: 0.04, 5: -0.01, 6: -0.03
        }
        
        # 超過資産成長率
        enhanced_df['超過資産成長率'] = enhanced_df['損益率'] - 0.02  # 仮想的な市場成長率
        
        # 超過損益率（期間別）
        for period in range(1, 7):
            market_return = period_market_returns.get(period, 0.0)
            enhanced_df[f'期間{period}_超過損益率'] = enhanced_df['損益率'] - market_return
        
        # 2. リスク調整（Risk Adjustment）
        # ボラティリティ計算
        enhanced_df['時価価額_ボラティリティ'] = enhanced_df['時価価額'].rolling(6, min_periods=1).std()
        enhanced_df['損益率_ボラティリティ'] = enhanced_df['損益率'].rolling(6, min_periods=1).std()
        
        # リスク調整後リターン
        enhanced_df['リスク調整後リターン'] = (
            enhanced_df['損益率'] / (enhanced_df['損益率_ボラティリティ'] + 0.01)
        )
        
        # 3. 頑健化勢い指標
        # 市場環境を考慮した勢い
        enhanced_df['市場考慮_資産成長_勢い'] = np.where(
            enhanced_df['超過資産成長率'] > enhanced_df['超過資産成長率'].quantile(0.7), 1, 0
        )
        
        # リスク調整済み勢い
        enhanced_df['リスク調整_勢い'] = np.where(
            enhanced_df['リスク調整後リターン'] > enhanced_df['リスク調整後リターン'].quantile(0.7), 1, 0
        )
        
        # 4. 安定性指標
        enhanced_df['パフォーマンス_安定性'] = np.where(
            enhanced_df['損益率_ボラティリティ'] < enhanced_df['損益率_ボラティリティ'].quantile(0.3), 1, 0
        )
        
        # 5. 複合頑健化勢い指標
        enhanced_df['頑健化_総合_勢い_スコア'] = (
            enhanced_df['市場考慮_資産成長_勢い'] * 0.3 +
            enhanced_df['リスク調整_勢い'] * 0.3 +
            enhanced_df['パフォーマンス_安定性'] * 0.2 +
            enhanced_df['市場アウトパフォーム'] * 0.2
        )
        
        # 6. 中・小規模顧客向け頑健化勢い指標
        enhanced_df['中小規模_頑健化_勢い'] = np.where(
            (enhanced_df['資産規模_小'] | enhanced_df['資産規模_中']) &
            (enhanced_df['頑健化_総合_勢い_スコア'] > 0.5), 1, 0
        )
        
        return enhanced_df
    
    def _create_robust_quality_features(self, df):
        """頑健化パフォーマンス質評価特徴量（戦略1：質的評価強化）"""
        
        print("      🎯 頑健化パフォーマンス質評価特徴量作成...")
        
        enhanced_df = df.copy()
        
        # 1. 市場環境を考慮した超過リターン
        market_return = 0.02  # 仮定値
        enhanced_df['市場考慮_超過リターン'] = enhanced_df['損益率'] - market_return
        
        # 2. スキル指標（市場環境を考慮）
        enhanced_df['投資スキル_高'] = np.where(
            (enhanced_df['市場考慮_超過リターン'] > 0.05) &
            (enhanced_df['パフォーマンス_安定性'] == 1), 1, 0
        )
        
        # 3. 関与度指標（リスク調整済み）
        enhanced_df['投資関与度_高'] = np.where(
            (enhanced_df['投資方針'] >= 3) &
            (enhanced_df['リスク調整後リターン'] > enhanced_df['リスク調整後リターン'].quantile(0.7)), 1, 0
        )
        
        # 4. 質的パフォーマンス総合スコア（頑健化）
        enhanced_df['頑健化_質的パフォーマンス_スコア'] = (
            enhanced_df['リスク調整後リターン'] * 0.25 +
            enhanced_df['市場考慮_超過リターン'] * 0.25 +
            enhanced_df['パフォーマンス_安定性'] * 0.2 +
            enhanced_df['投資スキル_高'] * 0.15 +
            enhanced_df['投資関与度_高'] * 0.15
        )
        
        # 5. 高額資産顧客向け頑健化質的指標
        enhanced_df['大資産_頑健化_質的評価'] = np.where(
            enhanced_df['資産規模_大'] &
            (enhanced_df['頑健化_質的パフォーマンス_スコア'] > enhanced_df['頑健化_質的パフォーマンス_スコア'].quantile(0.8)), 1, 0
        )
        
        # 6. 無謀取引 vs 堅実運用の区別
        enhanced_df['堅実運用_指標'] = np.where(
            (enhanced_df['リスク調整後リターン'] > 0.5) &
            (enhanced_df['損益率_ボラティリティ'] < enhanced_df['損益率_ボラティリティ'].quantile(0.5)), 1, 0
        )
        
        enhanced_df['無謀取引_指標'] = np.where(
            (enhanced_df['損益率'] > 0.3) &
            (enhanced_df['損益率_ボラティリティ'] > enhanced_df['損益率_ボラティリティ'].quantile(0.8)), 1, 0
        )
        
        return enhanced_df
    
    def select_robust_features(self):
        """頑健化特徴量の選択"""
        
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
        
        # 頑健化勢いベース特徴量（新規追加）
        robust_momentum_features = [
            '超過資産成長率', '時価価額_ボラティリティ', '損益率_ボラティリティ',
            'リスク調整後リターン', '市場考慮_資産成長_勢い', 'リスク調整_勢い',
            'パフォーマンス_安定性', '頑健化_総合_勢い_スコア', '中小規模_頑健化_勢い'
        ]
        
        # 頑健化パフォーマンス質評価特徴量（新規追加）
        robust_quality_features = [
            '市場考慮_超過リターン', '投資スキル_高', '投資関与度_高',
            '頑健化_質的パフォーマンス_スコア', '大資産_頑健化_質的評価',
            '堅実運用_指標', '無謀取引_指標'
        ]
        
        # 期間別頑健化特徴量
        period_robust_features = []
        for period in range(1, 7):
            period_robust_features.extend([
                f'期間{period}_期待超過',
                f'期間{period}_超過損益率'
            ])
        
        # 全特徴量
        all_features = (base_features + contextual_features + 
                       robust_momentum_features + robust_quality_features + 
                       period_robust_features)
        
        # 実際に存在する特徴量のみ選択
        available_features = [col for col in all_features 
                            if col in self.enhanced_features.columns]
        
        print(f"    🛡️ 頑健化特徴量: {len(available_features)}個")
        print(f"      基本: {len([f for f in base_features if f in self.enhanced_features.columns])}個")
        print(f"      文脈: {len([f for f in contextual_features if f in self.enhanced_features.columns])}個")
        print(f"      頑健化勢い: {len([f for f in robust_momentum_features if f in self.enhanced_features.columns])}個")
        print(f"      頑健化質的: {len([f for f in robust_quality_features if f in self.enhanced_features.columns])}個")
        
        return available_features
    
    def evaluate_robust_model(self, period):
        """頑健化特徴量モデルの評価（戦略2：正則化強化）"""
        
        print(f"\n🛡️ 期間{period} 頑健化特徴量モデル評価中...")
        
        # 訓練データ準備
        train_data = self.enhanced_features[
            self.enhanced_features.get(f'train_term_{period}', 0) == 1
        ].copy()
        
        if train_data.empty:
            print(f"    ⚠️ 期間{period}の訓練データが空です")
            return None
        
        # 特徴量選択
        feature_cols = self.select_robust_features()
        X = train_data[feature_cols].fillna(0)
        y = train_data['y']
        
        # データ分割
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, 
            test_size=0.2,
            random_state=42,
            stratify=y
        )
        
        print(f"      📊 データ分割: 学習={len(X_train)}件, 検証={len(X_val)}件")
        
        # 前処理
        X_train_processed, y_train_processed = self._apply_preprocessing(X_train, y_train)
        X_val_processed = self._apply_validation_scaling(X_val)
        
        # 頑健化LightGBMモデル構築（正則化強化）
        model = lgb.LGBMClassifier(
            objective='binary',
            metric='auc',
            boosting_type='gbdt',
            verbosity=-1,
            random_state=42,
            n_estimators=150,  # 削減
            max_depth=6,       # 削減
            learning_rate=0.08, # 削減
            num_leaves=50,     # 削減
            min_child_samples=30, # 増加
            subsample=0.7,     # 削減
            colsample_bytree=0.6, # 削減（特徴量サンプリング強化）
            colsample_bylevel=0.7, # 追加
            reg_alpha=0.3,     # 強化（L1正則化）
            reg_lambda=1.0,    # 強化（L2正則化）
            min_split_gain=0.1, # 増加
            min_child_weight=5, # 追加
        )
        
        # モデル訓練
        model.fit(X_train_processed, y_train_processed)
        
        # 評価
        metrics = self._evaluate_model(model, X_val_processed, y_val, period)
        
        return metrics
    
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
        
        print(f"    ✅ 期間{period}: 頑健化AUC={auc:.3f}, 高確信度={high_confidence_rate:.1%}")
        
        return metrics
    
    def evaluate_all_periods(self):
        """全期間の頑健化特徴量評価"""
        
        print("\n🛡️ 全期間頑健化特徴量評価開始...")
        
        all_results = []
        
        # 各期間で評価
        for period in range(1, 7):
            metrics = self.evaluate_robust_model(period)
            if metrics:
                all_results.append(metrics)
                self.robust_results[f'period_{period}'] = metrics
        
        # 結果サマリー
        self._summarize_robust_results(all_results)
        
        return all_results
    
    def _summarize_robust_results(self, all_results):
        """頑健化特徴量結果サマリー"""
        
        print("\n🛡️ 頑健化特徴量評価結果サマリー:")
        print("=" * 70)
        
        # 期間別結果
        aucs = []
        high_conf_rates = []
        medium_conf_rates = []
        practical_rates = []
        max_probs = []
        
        for result in all_results:
            aucs.append(result['auc'])
            high_conf_rates.append(result['high_confidence_rate'])
            medium_conf_rates.append(result['medium_confidence_rate'])
            practical_rates.append(result['practical_rate'])
            max_probs.append(result['probability_stats']['max'])
            
            print(f"期間{result['period']}: AUC={result['auc']:.3f}, "
                  f"高確信度={result['high_confidence_rate']:.1%}, "
                  f"最大確率={result['probability_stats']['max']:.3f}")
        
        # 全体統計
        print(f"\n📊 頑健化特徴量統計:")
        print(f"  AUC平均: {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
        print(f"  AUC標準偏差: {np.std(aucs):.3f}")
        print(f"  高確信度率(>0.7): {np.mean(high_conf_rates):.1%} ± {np.std(high_conf_rates):.1%}")
        print(f"  中確信度率(>0.5): {np.mean(medium_conf_rates):.1%} ± {np.std(medium_conf_rates):.1%}")
        print(f"  実用率(>0.4): {np.mean(practical_rates):.1%} ± {np.std(practical_rates):.1%}")
        print(f"  最大確率平均: {np.mean(max_probs):.3f}")
        
        # 改善効果
        avg_auc = np.mean(aucs)
        auc_std = np.std(aucs)
        print(f"\n📈 頑健化改善効果:")
        print(f"  勢いベース: 0.624 → 頑健化: {avg_auc:.3f}")
        print(f"  改善幅: {avg_auc-0.624:+.3f} ({((avg_auc-0.624)/0.624)*100:+.1f}%)")
        print(f"  安定性改善: 標準偏差 {0.095:.3f} → {auc_std:.3f}")
        
        # 目標達成判定
        print(f"\n🎯 頑健化目標達成判定:")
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
        
        avg_high_conf = np.mean(high_conf_rates)
        print(f"  高確信度1%目標: {avg_high_conf:.1%} ", end="")
        if avg_high_conf >= 0.01:
            print("✅ 達成！")
        elif avg_high_conf >= 0.005:
            print("🔸 ほぼ達成")
        else:
            print("⚠️ 要改善")

def main():
    """メイン実行関数"""
    
    # 頑健化勢いベース特徴量エンジニアリングクラス初期化
    robust_engineer = RobustMomentumFeatureEngineer()
    
    # データ読み込み
    if not robust_engineer.load_and_prepare_data():
        return
    
    # 全期間の頑健化特徴量評価
    robust_engineer.evaluate_all_periods()
    
    print("\n=================================================================================")
    print("🛡️ 頑健化勢いベース特徴量エンジニアリング 完了レポート")
    print("=================================================================================")
    print("✅ 実装完了項目:")
    print("  🛡️ 市場ニュートラル化（Market Neutralization）")
    print("  🎯 リスク調整（Risk Adjustment）")
    print("  🔧 正則化強化（Regularization Enhancement）")
    print("  📊 特徴量サンプリング（Feature Sampling）")
    print("\n🎯 期待効果:")
    print("  📈 期間間の安定性向上")
    print("  🎯 過学習の抑制")
    print("  ⚖️ 汎化性能の向上")
    print("  💼 実用的な予測精度の確保")

if __name__ == "__main__":
    main()
