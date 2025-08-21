#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
戦略3実装：エラー分析による新規特徴量アイデア発見
False Positive/Negative分析とビジネス洞察
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix
from imblearn.over_sampling import SMOTE
from scipy import stats as scipy_stats
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class ErrorAnalyzer:
    """エラー分析クラス"""
    
    def __init__(self, base_path="/content/drive/MyDrive/MDXQ"):
        self.base_path = base_path
        self.enhanced_features = None
        self.train_df = None
        self.test_df = None
        self.error_analysis_results = {}
        
        print("=================================================================================")
        print("🔍 エラー分析による新規特徴量発見 - 戦略3実装")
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
    
    def select_best_features(self):
        """最良の特徴量セット選択"""
        
        # 戦略2-bまでの最良結果に基づく特徴量
        best_features = [
            # 基本特徴量
            '取得価額', '時価価額', '評価損益', '投資方針',
            '取得価額_超高額', '時価価額_超高額', '超高収益', '高収益', '好収益', '中収益',
            '取得価額_log', '時価価額_log', '評価損益_sign_log',
            '投資方針_square',
            '投資積極性', 'リスク調整リターン', '資産効率性',
            '投資方針_時価価額_乖離', '投資方針_時価価額_順位',
            
            # 確信度特徴量（効果確認済み）
            '確信度スコア', '高確信度フラグ', '中確信度フラグ', '超高確信度フラグ',
            '確信度_直接スコア', '確信度_強化スコア', '確信度_根本スコア',
            '確信度_根本_x_積極性', '確信度_根本_x_効率性',
            '確信度_x_積極性', '確信度_直接_x_積極性', '確信度_強化_x_積極性',
            
            # 文脈特徴量（新規追加）
            '損益率_vs_市場', '市場アウトパフォーム', '市場大幅アウトパフォーム',
            '市場環境_強気_相対', '市場環境_弱気_相対',
            '投資方針_相対損益率', '投資方針_損益率_順位',
            '投資方針_優秀', '投資方針_平均以上', '投資方針_平均以下',
            '資産規模_大', '資産規模_中', '資産規模_小',
            '資産規模_相対損益率',
            '大資産_高収益', '小資産_高収益', '積極投資_高収益', '保守投資_安定',
            '時系列_上昇トレンド', '時系列_下降トレンド'
        ]
        
        # 実際に存在する特徴量のみ選択
        available_features = [col for col in best_features 
                            if col in self.enhanced_features.columns]
        
        print(f"    🎯 最良特徴量: {len(available_features)}個")
        
        return available_features
    
    def build_baseline_model(self, period):
        """ベースラインモデル構築"""
        
        print(f"\n🔍 期間{period} ベースラインモデル構築...")
        
        # 訓練データ準備
        train_data = self.enhanced_features[
            self.enhanced_features.get(f'train_term_{period}', 0) == 1
        ].copy()
        
        if train_data.empty:
            print(f"    ⚠️ 期間{period}の訓練データが空です")
            return None
        
        # 特徴量選択
        feature_cols = self.select_best_features()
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
        
        # 予測
        y_pred_proba = model.predict_proba(X_val_processed)[:, 1]
        y_pred = model.predict(X_val_processed)
        
        # 評価
        auc = roc_auc_score(y_val, y_pred_proba)
        precision = precision_score(y_val, y_pred)
        recall = recall_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred)
        
        print(f"    ✅ 期間{period}: AUC={auc:.3f}, Precision={precision:.3f}, Recall={recall:.3f}")
        
        return {
            'model': model,
            'X_val': X_val_processed,
            'y_val': y_val,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'metrics': {
                'auc': auc,
                'precision': precision,
                'recall': recall,
                'f1': f1
            }
        }
    
    def analyze_errors(self, period):
        """エラー分析実行"""
        
        print(f"\n🔍 期間{period} エラー分析実行...")
        
        # ベースラインモデル構築
        model_result = self.build_baseline_model(period)
        
        if model_result is None:
            return None
        
        # データ準備
        X_val = model_result['X_val']
        y_val = model_result['y_val']
        y_pred = model_result['y_pred']
        y_pred_proba = model_result['y_pred_proba']
        
        # エラータイプの特定
        fp_mask = (y_pred == 1) & (y_val == 0)  # False Positive
        fn_mask = (y_pred == 0) & (y_val == 1)  # False Negative
        tp_mask = (y_pred == 1) & (y_val == 1)  # True Positive
        tn_mask = (y_pred == 0) & (y_val == 0)  # True Negative
        
        # エラー分析結果
        error_analysis = {
            'period': period,
            'fp_count': fp_mask.sum(),
            'fn_count': fn_mask.sum(),
            'tp_count': tp_mask.sum(),
            'tn_count': tn_mask.sum(),
            'fp_rate': fp_mask.mean(),
            'fn_rate': fn_mask.mean(),
            'fp_data': X_val[fp_mask],
            'fn_data': X_val[fn_mask],
            'tp_data': X_val[tp_mask],
            'tn_data': X_val[tn_mask],
            'fp_proba': y_pred_proba[fp_mask],
            'fn_proba': y_pred_proba[fn_mask],
            'tp_proba': y_pred_proba[tp_mask],
            'tn_proba': y_pred_proba[tn_mask]
        }
        
        # エラー統計
        print(f"    📊 エラー統計:")
        print(f"      False Positive: {error_analysis['fp_count']}件 ({error_analysis['fp_rate']:.1%})")
        print(f"      False Negative: {error_analysis['fn_count']}件 ({error_analysis['fn_rate']:.1%})")
        print(f"      True Positive: {error_analysis['tp_count']}件")
        print(f"      True Negative: {error_analysis['tn_count']}件")
        
        return error_analysis
    
    def analyze_false_positives(self, error_analysis):
        """False Positive詳細分析"""
        
        print(f"\n🔍 期間{error_analysis['period']} False Positive詳細分析...")
        
        fp_data = error_analysis['fp_data']
        fp_proba = error_analysis['fp_proba']
        
        if len(fp_data) == 0:
            print("    ⚠️ False Positiveデータがありません")
            return None
        
        # 特徴量別分析
        feature_analysis = {}
        
        for col in fp_data.columns:
            fp_values = fp_data[col]
            tp_values = error_analysis['tp_data'][col]
            
            # 統計比較
            fp_mean = fp_values.mean()
            tp_mean = tp_values.mean()
            fp_std = fp_values.std()
            tp_std = tp_values.std()
            
            # t検定
            if len(tp_values) > 0:
                t_stat, p_value = scipy_stats.ttest_ind(fp_values, tp_values)
            else:
                t_stat, p_value = 0, 1
            
            # 効果量（Cohen's d）
            pooled_std = np.sqrt(((len(fp_values) - 1) * fp_std**2 + (len(tp_values) - 1) * tp_std**2) / 
                               (len(fp_values) + len(tp_values) - 2))
            cohens_d = (fp_mean - tp_mean) / pooled_std if pooled_std > 0 else 0
            
            feature_analysis[col] = {
                'fp_mean': fp_mean,
                'tp_mean': tp_mean,
                'fp_std': fp_std,
                'tp_std': tp_std,
                'difference': fp_mean - tp_mean,
                't_stat': t_stat,
                'p_value': p_value,
                'cohens_d': cohens_d,
                'significant': p_value < 0.05
            }
        
        # 重要な特徴量の特定
        significant_features = {col: statistics for col, statistics in feature_analysis.items() 
                              if statistics['significant'] and abs(statistics['cohens_d']) > 0.2}
        
        print(f"    📊 重要な特徴量: {len(significant_features)}個")
        
        # 上位10個の特徴量を表示
        sorted_features = sorted(significant_features.items(), 
                               key=lambda x: abs(x[1]['cohens_d']), reverse=True)
        
        print(f"    🎯 上位特徴量（効果量順）:")
        for i, (col, statistics) in enumerate(sorted_features[:10]):
            print(f"      {i+1}. {col}: d={statistics['cohens_d']:.3f}, p={statistics['p_value']:.4f}")
        
        return {
            'feature_analysis': feature_analysis,
            'significant_features': significant_features,
            'fp_proba_stats': {
                'mean': fp_proba.mean(),
                'std': fp_proba.std(),
                'min': fp_proba.min(),
                'max': fp_proba.max()
            }
        }
    
    def analyze_false_negatives(self, error_analysis):
        """False Negative詳細分析"""
        
        print(f"\n🔍 期間{error_analysis['period']} False Negative詳細分析...")
        
        fn_data = error_analysis['fn_data']
        fn_proba = error_analysis['fn_proba']
        
        if len(fn_data) == 0:
            print("    ⚠️ False Negativeデータがありません")
            return None
        
        # 特徴量別分析
        feature_analysis = {}
        
        for col in fn_data.columns:
            fn_values = fn_data[col]
            tp_values = error_analysis['tp_data'][col]
            
            # 統計比較
            fn_mean = fn_values.mean()
            tp_mean = tp_values.mean()
            fn_std = fn_values.std()
            tp_std = tp_values.std()
            
            # t検定
            if len(tp_values) > 0:
                t_stat, p_value = scipy_stats.ttest_ind(fn_values, tp_values)
            else:
                t_stat, p_value = 0, 1
            
            # 効果量（Cohen's d）
            pooled_std = np.sqrt(((len(fn_values) - 1) * fn_std**2 + (len(tp_values) - 1) * tp_std**2) / 
                               (len(fn_values) + len(tp_values) - 2))
            cohens_d = (fn_mean - tp_mean) / pooled_std if pooled_std > 0 else 0
            
            feature_analysis[col] = {
                'fn_mean': fn_mean,
                'tp_mean': tp_mean,
                'fn_std': fn_std,
                'tp_std': tp_std,
                'difference': fn_mean - tp_mean,
                't_stat': t_stat,
                'p_value': p_value,
                'cohens_d': cohens_d,
                'significant': p_value < 0.05
            }
        
        # 重要な特徴量の特定
        significant_features = {col: statistics for col, statistics in feature_analysis.items() 
                              if statistics['significant'] and abs(statistics['cohens_d']) > 0.2}
        
        print(f"    📊 重要な特徴量: {len(significant_features)}個")
        
        # 上位10個の特徴量を表示
        sorted_features = sorted(significant_features.items(), 
                               key=lambda x: abs(x[1]['cohens_d']), reverse=True)
        
        print(f"    🎯 上位特徴量（効果量順）:")
        for i, (col, statistics) in enumerate(sorted_features[:10]):
            print(f"      {i+1}. {col}: d={statistics['cohens_d']:.3f}, p={statistics['p_value']:.4f}")
        
        return {
            'feature_analysis': feature_analysis,
            'significant_features': significant_features,
            'fn_proba_stats': {
                'mean': fn_proba.mean(),
                'std': fn_proba.std(),
                'min': fn_proba.min(),
                'max': fn_proba.max()
            }
        }
    
    def generate_new_feature_ideas(self, fp_analysis, fn_analysis):
        """新規特徴量アイデア生成"""
        
        print(f"\n💡 新規特徴量アイデア生成...")
        
        new_features = []
        
        # False Positive分析からのアイデア
        if fp_analysis and 'significant_features' in fp_analysis:
            fp_features = fp_analysis['significant_features']
            
            # 高確信度False Positiveの特徴
            high_conf_fp_features = [col for col, statistics in fp_features.items() 
                                   if statistics['cohens_d'] > 0.5]
            
            if high_conf_fp_features:
                new_features.append({
                    'type': 'FP_高確信度_除外',
                    'description': '高確信度False Positiveを除外する特徴量',
                    'features': high_conf_fp_features,
                    'logic': '高確信度だが実際は投資しない顧客の特徴を除外'
                })
        
        # False Negative分析からのアイデア
        if fn_analysis and 'significant_features' in fn_analysis:
            fn_features = fn_analysis['significant_features']
            
            # 見逃された優良顧客の特徴
            missed_good_features = [col for col, statistics in fn_features.items() 
                                  if statistics['cohens_d'] < -0.5]
            
            if missed_good_features:
                new_features.append({
                    'type': 'FN_見逃し_補正',
                    'description': '見逃された優良顧客を補正する特徴量',
                    'features': missed_good_features,
                    'logic': '低確信度だが実際は投資する顧客の特徴を強化'
                })
        
        # 複合アイデア
        if fp_analysis and fn_analysis:
            new_features.append({
                'type': 'エラー_統合_特徴量',
                'description': 'False PositiveとFalse Negativeを統合した特徴量',
                'logic': 'エラーパターンの統合分析による新規特徴量'
            })
        
        print(f"    💡 生成されたアイデア: {len(new_features)}個")
        
        for i, idea in enumerate(new_features):
            print(f"      {i+1}. {idea['type']}: {idea['description']}")
        
        return new_features
    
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

    # 特徴量エンジニアリング関数（15から統合）
    def _create_enhanced_features(self):
        """特徴量エンジニアリング（15から統合）"""
        
        print("    🌍 特徴量エンジニアリング...")
        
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

def main():
    """メイン実行関数"""
    
    # エラー分析クラス初期化
    error_analyzer = ErrorAnalyzer()
    
    # データ読み込み
    if not error_analyzer.load_and_prepare_data():
        return
    
    # 期間1でのエラー分析実行
    period = 1
    error_analysis = error_analyzer.analyze_errors(period)
    
    if error_analysis:
        # False Positive分析
        fp_analysis = error_analyzer.analyze_false_positives(error_analysis)
        
        # False Negative分析
        fn_analysis = error_analyzer.analyze_false_negatives(error_analysis)
        
        # 新規特徴量アイデア生成
        new_features = error_analyzer.generate_new_feature_ideas(fp_analysis, fn_analysis)
        
        print("\n=================================================================================")
        print("🔍 エラー分析 完了レポート")
        print("=================================================================================")
        print("✅ 実装完了項目:")
        print("  🔍 False Positive詳細分析")
        print("  🔍 False Negative詳細分析")
        print("  💡 新規特徴量アイデア生成")
        print("  📊 ビジネス洞察の深化")
        print("\n🎯 期待効果:")
        print("  💡 新規特徴量アイデアの発見")
        print("  🎯 モデル改善の方向性特定")
        print("  📊 ビジネス洞察の強化")
        print("  ⚖️ エラー削減の実現")

if __name__ == "__main__":
    main()
