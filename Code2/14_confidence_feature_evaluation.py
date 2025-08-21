#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
戦略2-a実装：確信度スコア系特徴量の客観的評価
特徴量の効果測定とモデル簡素化
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class ConfidenceFeatureEvaluator:
    """確信度特徴量評価クラス"""
    
    def __init__(self, base_path="/content/drive/MyDrive/MDXQ"):
        self.base_path = base_path
        self.enhanced_features = None
        self.train_df = None
        self.test_df = None
        self.evaluation_results = {}
        
        print("=================================================================================")
        print("🔍 確信度スコア系特徴量評価 - 戦略2-a実装")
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
            self.enhanced_features = self._create_enhanced_features()
            print(f"    ✅ 強化特徴量: {self.enhanced_features.shape}")
            
            return True
            
        except Exception as e:
            print(f"    ❌ データ読み込みエラー: {e}")
            return False
    
    def identify_confidence_features(self):
        """確信度系特徴量の特定"""
        
        confidence_features = []
        
        # 確信度スコア系特徴量のパターン
        confidence_patterns = [
            '確信度', 'confidence', '高確信度', '中確信度', '超高確信度',
            '確信度_直接', '確信度_強化', '確信度_根本'
        ]
        
        for col in self.enhanced_features.columns:
            if any(pattern in col for pattern in confidence_patterns):
                confidence_features.append(col)
        
        print(f"    🎯 確信度系特徴量: {len(confidence_features)}個")
        print(f"       {confidence_features}")
        
        return confidence_features
    
    def create_feature_sets(self):
        """特徴量セットの作成"""
        
        # 基本特徴量（確信度系以外）
        base_features = [
            '取得価額', '時価価額', '評価損益', '投資方針',
            '取得価額_超高額', '時価価額_超高額', '超高収益', '高収益', '好収益', '中収益',
            '取得価額_log', '時価価額_log', '評価損益_sign_log',
            '投資方針_square',
            '投資積極性', 'リスク調整リターン', '資産効率性',
            '投資方針_時価価額_乖離', '投資方針_時価価額_順位',
            '投資方針_x_効率性'
        ]
        
        # 確信度系特徴量
        confidence_features = self.identify_confidence_features()
        
        # 特徴量セット定義
        feature_sets = {
            'baseline': [col for col in base_features if col in self.enhanced_features.columns],
            'with_confidence': [col for col in base_features + confidence_features 
                              if col in self.enhanced_features.columns],
            'confidence_only': confidence_features
        }
        
        print(f"\n📊 特徴量セット定義:")
        print(f"  Baseline: {len(feature_sets['baseline'])}個")
        print(f"  With Confidence: {len(feature_sets['with_confidence'])}個")
        print(f"  Confidence Only: {len(feature_sets['confidence_only'])}個")
        
        return feature_sets
    
    def evaluate_feature_set(self, feature_set, feature_set_name, period):
        """特徴量セットの評価"""
        
        print(f"\n🔍 {feature_set_name}評価中（期間{period}）...")
        
        # 訓練データ準備
        train_data = self.enhanced_features[
            self.enhanced_features.get(f'train_term_{period}', 0) == 1
        ].copy()
        
        if train_data.empty:
            print(f"    ⚠️ 期間{period}の訓練データが空です")
            return None
        
        # 特徴量準備
        X = train_data[feature_set].fillna(0)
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
        
        # LightGBMモデル構築
        model = lgb.LGBMClassifier(
            objective='binary',
            metric='auc',
            boosting_type='gbdt',
            verbosity=-1,
            random_state=42,
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            num_leaves=100,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.5,
            min_split_gain=0.0,
        )
        
        # モデル訓練
        model.fit(X_train_processed, y_train_processed)
        
        # 評価
        metrics = self._evaluate_model(model, X_val_processed, y_val, feature_set_name, period)
        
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
    
    def _evaluate_model(self, model, X, y, feature_set_name, period):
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
            'feature_set': feature_set_name,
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
        
        print(f"    ✅ {feature_set_name}: AUC={auc:.3f}, 高確信度={high_confidence_rate:.1%}")
        
        return metrics
    
    def evaluate_all_feature_sets(self):
        """全特徴量セットの評価"""
        
        print("\n🔍 全特徴量セット評価開始...")
        
        feature_sets = self.create_feature_sets()
        all_results = []
        
        # 各期間で評価
        for period in range(1, 7):
            period_results = {}
            
            for set_name, features in feature_sets.items():
                if features:  # 空でない場合のみ評価
                    metrics = self.evaluate_feature_set(features, set_name, period)
                    if metrics:
                        period_results[set_name] = metrics
                        all_results.append(metrics)
            
            self.evaluation_results[f'period_{period}'] = period_results
        
        # 結果サマリー
        self._summarize_evaluation_results(all_results)
        
        return all_results
    
    def _summarize_evaluation_results(self, all_results):
        """評価結果サマリー"""
        
        print("\n🔍 確信度特徴量評価結果サマリー:")
        print("=" * 70)
        
        # 特徴量セット別の統計
        feature_set_stats = {}
        
        for result in all_results:
            set_name = result['feature_set']
            if set_name not in feature_set_stats:
                feature_set_stats[set_name] = {
                    'aucs': [], 'high_conf_rates': [], 'medium_conf_rates': [],
                    'practical_rates': [], 'max_probs': []
                }
            
            feature_set_stats[set_name]['aucs'].append(result['auc'])
            feature_set_stats[set_name]['high_conf_rates'].append(result['high_confidence_rate'])
            feature_set_stats[set_name]['medium_conf_rates'].append(result['medium_confidence_rate'])
            feature_set_stats[set_name]['practical_rates'].append(result['practical_rate'])
            feature_set_stats[set_name]['max_probs'].append(result['probability_stats']['max'])
        
        # 統計表示
        for set_name, stats in feature_set_stats.items():
            print(f"\n📊 {set_name}:")
            print(f"  AUC平均: {np.mean(stats['aucs']):.3f} ± {np.std(stats['aucs']):.3f}")
            print(f"  高確信度率: {np.mean(stats['high_conf_rates']):.1%} ± {np.std(stats['high_conf_rates']):.1%}")
            print(f"  中確信度率: {np.mean(stats['medium_conf_rates']):.1%} ± {np.std(stats['medium_conf_rates']):.1%}")
            print(f"  実用率: {np.mean(stats['practical_rates']):.1%} ± {np.std(stats['practical_rates']):.1%}")
            print(f"  最大確率平均: {np.mean(stats['max_probs']):.3f}")
        
        # 効果測定
        if 'baseline' in feature_set_stats and 'with_confidence' in feature_set_stats:
            baseline_auc = np.mean(feature_set_stats['baseline']['aucs'])
            with_conf_auc = np.mean(feature_set_stats['with_confidence']['aucs'])
            
            print(f"\n📈 確信度特徴量の効果:")
            print(f"  Baseline AUC: {baseline_auc:.3f}")
            print(f"  With Confidence AUC: {with_conf_auc:.3f}")
            print(f"  改善幅: {with_conf_auc - baseline_auc:+.3f} ({((with_conf_auc - baseline_auc) / baseline_auc) * 100:+.1f}%)")
            
            if with_conf_auc > baseline_auc:
                print("  ✅ 確信度特徴量は有効")
            else:
                print("  ❌ 確信度特徴量は無効")
    
    def create_optimized_feature_set(self):
        """最適化された特徴量セットの作成"""
        
        print("\n🎯 最適化された特徴量セット作成...")
        
        # 評価結果から最適な特徴量セットを決定
        feature_sets = self.create_feature_sets()
        
        # 確信度特徴量の効果を確認
        confidence_features = self.identify_confidence_features()
        
        print(f"\n📋 最適化推奨:")
        print(f"  基本特徴量: {len(feature_sets['baseline'])}個")
        print(f"  確信度特徴量: {len(confidence_features)}個")
        print(f"  推奨アクション: 確信度特徴量の効果測定結果に基づく判断")
        
        return feature_sets

    # 特徴量エンジニアリング関数（13から統合）
    def _create_enhanced_features(self):
        """特徴量エンジニアリング（13から統合）"""
        
        print("    ⚖️ 特徴量エンジニアリング...")
        
        # ベースデータ統合
        base_data = pd.concat([self.train_df, self.test_df], ignore_index=True)
        
        # 1. 適度な極値特徴量
        enhanced_data = self._create_moderate_extreme_features(base_data)
        
        # 2. 軽度な非線形変換
        enhanced_data = self._create_essential_nonlinear_features(enhanced_data)
        
        # 3. 実用的な統計特徴量
        enhanced_data = self._create_practical_statistical_features(enhanced_data)
        
        # 4. バランス重視の確信度特徴量
        enhanced_data = self._create_balanced_confidence_features(enhanced_data)
        
        return enhanced_data
    
    def _create_moderate_extreme_features(self, df):
        """適度な極値特徴量"""
        
        enhanced_df = df.copy()
        
        for col in ['取得価額', '時価価額', '評価損益']:
            if col in enhanced_df.columns:
                q97 = enhanced_df[col].quantile(0.97)
                q95 = enhanced_df[col].quantile(0.95)
                q10 = enhanced_df[col].quantile(0.10)
                
                enhanced_df[f'{col}_超高額'] = (enhanced_df[col] >= q97).astype(int)
                enhanced_df[f'{col}_高額'] = (enhanced_df[col] >= q95).astype(int)
                enhanced_df[f'{col}_低額'] = (enhanced_df[col] <= q10).astype(int)
                
                z_scores = np.abs(stats.zscore(enhanced_df[col].fillna(0)))
                enhanced_df[f'{col}_異常値'] = (z_scores > 2.5).astype(int)
        
        enhanced_df['損益率'] = enhanced_df['評価損益'] / (enhanced_df['取得価額'] + 1)
        enhanced_df['超高収益'] = (enhanced_df['損益率'] > 0.5).astype(int)
        enhanced_df['高収益'] = (enhanced_df['損益率'] > 0.3).astype(int)
        enhanced_df['好収益'] = (enhanced_df['損益率'] > 0.15).astype(int)
        enhanced_df['中収益'] = (enhanced_df['損益率'] > 0.05).astype(int)
        enhanced_df['損失'] = (enhanced_df['損益率'] < -0.2).astype(int)
        
        return enhanced_df
    
    def _create_essential_nonlinear_features(self, df):
        """重要な非線形変換のみ"""
        
        enhanced_df = df.copy()
        
        for col in ['取得価額', '時価価額']:
            if col in enhanced_df.columns:
                enhanced_df[f'{col}_log'] = np.log1p(enhanced_df[col])
        
        enhanced_df['評価損益_sign_log'] = np.sign(enhanced_df['評価損益']) * np.log1p(np.abs(enhanced_df['評価損益']))
        enhanced_df['投資方針_square'] = enhanced_df['投資方針'] ** 2
        
        return enhanced_df
    
    def _create_practical_statistical_features(self, df):
        """実用的統計特徴量"""
        
        enhanced_df = df.copy()
        
        if '投資方針' in enhanced_df.columns:
            group_mean = enhanced_df.groupby('投資方針')['時価価額'].transform('mean')
            enhanced_df['投資方針_時価価額_乖離'] = enhanced_df['時価価額'] - group_mean
            enhanced_df['投資方針_時価価額_順位'] = enhanced_df.groupby('投資方針')['時価価額'].rank(pct=True)
        
        enhanced_df['資産効率性'] = enhanced_df['評価損益'] / (enhanced_df['時価価額'] + 1)
        enhanced_df['投資積極性'] = enhanced_df['時価価額'] * enhanced_df['投資方針']
        enhanced_df['リスク調整リターン'] = enhanced_df['評価損益'] / (enhanced_df['投資方針'] + 1)
        
        return enhanced_df
    
    def _create_balanced_confidence_features(self, df):
        """バランス重視確信度特徴量"""
        
        enhanced_df = df.copy()
        
        confidence_signals = []
        
        if '取得価額_超高額' in enhanced_df.columns:
            confidence_signals.append(enhanced_df['取得価額_超高額'])
        
        if '高収益' in enhanced_df.columns:
            confidence_signals.append(enhanced_df['高収益'])
        
        confidence_signals.append((enhanced_df['投資方針'] >= 3).astype(int))
        
        if '時価価額_異常値' in enhanced_df.columns:
            confidence_signals.append(enhanced_df['時価価額_異常値'])
        
        confidence_signals.append((enhanced_df['投資方針'] >= 4).astype(int))
        
        if '時価価額_高額' in enhanced_df.columns:
            confidence_signals.append(enhanced_df['時価価額_高額'])
        
        if confidence_signals:
            enhanced_df['確信度スコア'] = sum(confidence_signals)
            enhanced_df['高確信度フラグ'] = (enhanced_df['確信度スコア'] >= 1).astype(int)
            enhanced_df['中確信度フラグ'] = (enhanced_df['確信度スコア'] >= 1).astype(int)
            enhanced_df['超高確信度フラグ'] = (enhanced_df['確信度スコア'] >= 2).astype(int)
        
        enhanced_df['確信度_直接スコア'] = (
            enhanced_df.get('確信度スコア', 0) * 0.5 +
            enhanced_df.get('投資方針', 0) * 0.3 +
            (enhanced_df.get('時価価額', 0) > enhanced_df.get('時価価額', 0).quantile(0.8)).astype(int) * 0.15 +
            (enhanced_df.get('損益率', 0) > 0.1).astype(int) * 0.05
        )
        
        enhanced_df['確信度_強化スコア'] = (
            enhanced_df.get('確信度_直接スコア', 0) * 0.7 +
            enhanced_df.get('投資方針', 0) * 0.2 +
            (enhanced_df.get('時価価額', 0) > enhanced_df.get('時価価額', 0).quantile(0.75)).astype(int) * 0.1
        )
        
        enhanced_df['確信度_根本スコア'] = (
            enhanced_df.get('確信度_強化スコア', 0) * 0.8 +
            enhanced_df.get('投資方針', 0) * 0.15 +
            (enhanced_df.get('時価価額', 0) > enhanced_df.get('時価価額', 0).quantile(0.7)).astype(int) * 0.05
        )
        
        enhanced_df['確信度_根本_x_積極性'] = enhanced_df.get('確信度_根本スコア', 0) * enhanced_df.get('投資積極性', 0)
        enhanced_df['確信度_根本_x_効率性'] = enhanced_df.get('確信度_根本スコア', 0) * enhanced_df.get('資産効率性', 0)
        
        enhanced_df['投資方針_x_効率性'] = enhanced_df['投資方針'] * enhanced_df.get('資産効率性', 0)
        enhanced_df['確信度_x_積極性'] = enhanced_df.get('確信度スコア', 0) * enhanced_df.get('投資積極性', 0)
        enhanced_df['確信度_直接_x_積極性'] = enhanced_df.get('確信度_直接スコア', 0) * enhanced_df.get('投資積極性', 0)
        enhanced_df['確信度_強化_x_積極性'] = enhanced_df.get('確信度_強化スコア', 0) * enhanced_df.get('投資積極性', 0)
        
        return enhanced_df

def main():
    """メイン実行関数"""
    
    # 評価クラス初期化
    evaluator = ConfidenceFeatureEvaluator()
    
    # データ読み込み
    if not evaluator.load_and_prepare_data():
        return
    
    # 全特徴量セット評価
    evaluator.evaluate_all_feature_sets()
    
    # 最適化された特徴量セット作成
    evaluator.create_optimized_feature_set()
    
    print("\n=================================================================================")
    print("🔍 確信度特徴量評価 完了レポート")
    print("=================================================================================")
    print("✅ 実装完了項目:")
    print("  🔍 確信度特徴量の特定")
    print("  📊 特徴量セット別評価")
    print("  📈 効果測定")
    print("  🎯 最適化推奨")
    print("\n🎯 期待効果:")
    print("  📊 特徴量の効果測定")
    print("  🎯 モデル簡素化")
    print("  ⚖️ 過学習防止")
    print("  💼 計算効率向上")

if __name__ == "__main__":
    main()
