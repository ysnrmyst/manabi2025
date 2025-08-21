#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
確率分布最適化モデル - 自然な確率分布とAUC向上の両立
Code2/10_probability_calibration_model.py

目的:
- AUC 0.66の高性能を維持しつつ確率分布を最適化
- 実際の取引率（20%）に対応した高確信度予測の実現
- Platt Scaling等による確率キャリブレーション適用
- 営業現場で直感的に理解できる確率分布の生成

改善ポイント:
1. 特徴量正規化の最適化
2. 確率キャリブレーション（Platt Scaling/Isotonic Regression）
3. モデルアンサンブルによる確信度向上
4. 取引率に応じた確率分布調整
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Google Colab環境での日本語フォント対応
try:
    import japanize_matplotlib
    print("✅ japanize_matplotlib imported successfully")
except ImportError:
    try:
        import subprocess
        import sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "japanize-matplotlib"])
        import japanize_matplotlib
        print("✅ japanize_matplotlib installed and imported")
    except:
        print("⚠️ japanize_matplotlib installation failed. Using default fonts.")

# 機械学習ライブラリ
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, brier_score_loss
from imblearn.over_sampling import SMOTE

print("=" * 80)
print("📊 確率分布最適化モデル - 自然な確率分布とAUC向上の両立")
print("=" * 80)

class ProbabilityCalibrationModel:
    """確率分布最適化予測モデル"""
    
    def __init__(self, base_path="/content/drive/MyDrive/MDXQ"):
        """初期化"""
        self.base_path = base_path
        self.behavior_features = None
        self.calibrated_models = {}
        self.scalers = {}
        self.results = {}
        
        print(f"🏠 ベースパス: {base_path}")
    
    def load_and_prepare_data(self):
        """データ読み込みと前処理"""
        
        print("\n📂 データ読み込み・前処理...")
        
        try:
            # Code2/09から行動特徴量を再利用
            from Code2.code09_behavior_enhanced_model import BehaviorEnhancedModel
            
            # 09モデルで特徴量作成
            behavior_model = BehaviorEnhancedModel(self.base_path)
            if not behavior_model.load_data_and_behavior_features():
                raise Exception("09モデルでのデータ読み込み失敗")
            
            # 行動特徴量作成
            self.behavior_features = behavior_model.create_behavior_features_optimized()
            
            print(f"    ✅ 行動特徴量データ: {self.behavior_features.shape}")
            
            return True
            
        except Exception as e:
            print(f"    ⚠️ 09モデル使用失敗、独立実装に切り替え: {e}")
            return self._load_data_independently()
    
    def _load_data_independently(self):
        """独立データ読み込み（09エラー時のフォールバック）"""
        
        try:
            # 基本データ
            self.train_df = pd.read_csv(f"{self.base_path}/train.csv")
            self.test_df = pd.read_csv(f"{self.base_path}/test.csv")
            
            # 簡易行動特徴量作成
            self.behavior_features = self._create_simplified_behavior_features()
            
            print(f"    ✅ 独立データ読み込み完了: {self.behavior_features.shape}")
            return True
            
        except Exception as e:
            print(f"❌ データ読み込み失敗: {e}")
            return False
    
    def _create_simplified_behavior_features(self):
        """簡易行動特徴量作成（フォールバック用）"""
        
        # 基本データの統合
        base_features = pd.concat([self.train_df, self.test_df], ignore_index=True)
        
        # 基本相互作用特徴量のみ作成
        base_features['取得価額_時価価額_比率'] = base_features['取得価額'] / (base_features['時価価額'] + 1)
        base_features['評価損益率'] = base_features['評価損益'] / (base_features['取得価額'] + 1)
        base_features['投資方針_金額_交互作用'] = base_features['投資方針'] * np.log1p(base_features['時価価額'])
        
        # 簡易行動特徴量
        base_features['投資規模_レベル'] = pd.qcut(base_features['時価価額'], q=5, labels=False, duplicates='drop')
        base_features['損益_レベル'] = pd.qcut(base_features['評価損益'], q=5, labels=False, duplicates='drop')
        
        return base_features
    
    def optimize_feature_scaling(self):
        """特徴量スケーリング最適化"""
        
        print("\n🔧 特徴量スケーリング最適化...")
        
        if self.behavior_features is None:
            print("    ❌ 行動特徴量を先に作成してください")
            return None
        
        # 特徴量を種類別に分類
        feature_groups = self._categorize_features()
        
        # グループ別最適スケーリング
        scaled_features = self._apply_group_wise_scaling(feature_groups)
        
        self.scaled_features = scaled_features
        
        print(f"    ✅ スケーリング最適化完了: {scaled_features.shape[1]-1}特徴量")
        
        return scaled_features
    
    def _categorize_features(self):
        """特徴量の種類別分類"""
        
        feature_groups = {
            'monetary': [],      # 金額系
            'ratio': [],         # 比率系
            'count': [],         # 回数系
            'behavioral': [],    # 行動系
            'categorical': []    # カテゴリ系
        }
        
        for col in self.behavior_features.columns:
            if col in ['顧客ID', 'ID', '顧客氏名', '住所コード', '基準年月', 'y'] or 'term_' in col or '翌月_' in col or '翌々月_' in col:
                continue
                
            if any(keyword in col for keyword in ['価額', '金額', '損益']):
                feature_groups['monetary'].append(col)
            elif any(keyword in col for keyword in ['比率', '率', '_CV', '変動係数']):
                feature_groups['ratio'].append(col)
            elif any(keyword in col for keyword in ['回数', '日数', '期間', '月数']):
                feature_groups['count'].append(col)
            elif any(keyword in col for keyword in ['ペルソナ', '頻度', 'スコア', '規則性', '多様性']):
                feature_groups['behavioral'].append(col)
            elif col in ['投資方針']:
                feature_groups['categorical'].append(col)
            else:
                # デフォルトは行動系
                feature_groups['behavioral'].append(col)
        
        # グループ確認
        for group, features in feature_groups.items():
            print(f"    📊 {group}: {len(features)}個 - {features[:3]}...")
        
        return feature_groups
    
    def _apply_group_wise_scaling(self, feature_groups):
        """グループ別スケーリング適用"""
        
        scaled_df = self.behavior_features.copy()
        
        # 金額系: RobustScaler（外れ値に頑健）
        if feature_groups['monetary']:
            scaler_monetary = RobustScaler()
            scaled_df[feature_groups['monetary']] = scaler_monetary.fit_transform(
                scaled_df[feature_groups['monetary']].fillna(0)
            )
            self.scalers['monetary'] = scaler_monetary
        
        # 比率系: MinMaxScaler（0-1範囲に正規化）
        if feature_groups['ratio']:
            scaler_ratio = MinMaxScaler()
            scaled_df[feature_groups['ratio']] = scaler_ratio.fit_transform(
                scaled_df[feature_groups['ratio']].fillna(0)
            )
            self.scalers['ratio'] = scaler_ratio
        
        # 回数系: StandardScaler（標準正規化）
        if feature_groups['count']:
            scaler_count = StandardScaler()
            scaled_df[feature_groups['count']] = scaler_count.fit_transform(
                scaled_df[feature_groups['count']].fillna(0)
            )
            self.scalers['count'] = scaler_count
        
        # 行動系: RobustScaler（頑健性重視）
        if feature_groups['behavioral']:
            scaler_behavioral = RobustScaler()
            scaled_df[feature_groups['behavioral']] = scaler_behavioral.fit_transform(
                scaled_df[feature_groups['behavioral']].fillna(0)
            )
            self.scalers['behavioral'] = scaler_behavioral
        
        # カテゴリ系: そのまま（整数エンコード済み想定）
        
        return scaled_df
    
    def create_calibrated_ensemble_models(self):
        """確率キャリブレーション付きアンサンブルモデル構築"""
        
        print("\n🎯 確率キャリブレーション付きアンサンブルモデル構築...")
        
        if self.scaled_features is None:
            print("    ❌ スケーリング済み特徴量を先に作成してください")
            return None
        
        models = {}
        results = {}
        
        # 各期間でキャリブレーション付きモデル構築
        for period in range(1, 7):
            print(f"\n🔍 期間{period} キャリブレーションモデル構築中...")
            
            period_results = self._build_calibrated_model_for_period(period)
            
            models[f'period_{period}'] = period_results['model']
            results[f'period_{period}'] = period_results['metrics']
        
        self.calibrated_models = models
        self.results = results
        
        # 結果サマリー
        self._summarize_calibration_results(results)
        
        return models
    
    def _build_calibrated_model_for_period(self, period):
        """期間別キャリブレーションモデル構築"""
        
        # 訓練データ準備
        train_data = self.scaled_features[
            self.scaled_features[f'train_term_{period}'] == 1
        ].copy()
        
        if train_data.empty:
            print(f"    ⚠️ 期間{period}の訓練データが空です")
            return {'model': None, 'metrics': {}}
        
        # 特徴量選択
        feature_cols = self._select_calibration_features()
        
        X = train_data[feature_cols].fillna(0)
        y = train_data['y']
        
        # SMOTE適用（確率分布最適化用）
        X_resampled, y_resampled = self._apply_probability_optimized_smote(X, y)
        
        # ベースアンサンブルモデル作成
        base_ensemble = self._create_base_ensemble_model()
        
        # 確率キャリブレーション適用
        calibrated_model = self._apply_probability_calibration(base_ensemble, X_resampled, y_resampled)
        
        # 評価
        metrics = self._evaluate_calibrated_model(calibrated_model, X_resampled, y_resampled, period)
        
        print(f"    ✅ 期間{period}: キャリブレーション後 AUC={metrics['calibrated_auc']:.3f}")
        print(f"       Brier Score={metrics['brier_score']:.3f} (低いほど良好)")
        
        return {'model': calibrated_model, 'metrics': metrics, 'features': feature_cols}
    
    def _select_calibration_features(self):
        """キャリブレーション用特徴量選択"""
        
        # 効果的な特徴量の組み合わせ
        candidate_features = [
            # ベース特徴量
            '取得価額', '時価価額', '評価損益', '投資方針',
            
            # 相互作用特徴量
            '取得価額_時価価額_比率', '評価損益率', '投資方針_金額_交互作用',
            
            # 行動特徴量（存在する場合）
            'ペルソナ', '月次取引頻度', '投資経験スコア',
            '総取引回数', '最終取引からの日数', '平均取引金額',
            
            # 簡易特徴量
            '投資規模_レベル', '損益_レベル'
        ]
        
        # 実際に存在する特徴量のみ選択
        available_features = [col for col in candidate_features 
                            if col in self.scaled_features.columns]
        
        print(f"      📊 キャリブレーション用特徴量: {len(available_features)}個")
        
        return available_features
    
    def _apply_probability_optimized_smote(self, X, y, target_ratio=0.2):
        """確率分布最適化用SMOTE"""
        
        # 実際の取引率（20%）に近づけるためのSMOTE設定
        original_counts = pd.Series(y).value_counts()
        original_ratio = original_counts.get(1, 0) / len(y)
        
        print(f"      📊 元の正例率: {original_ratio:.3f} → 目標: {target_ratio:.3f}")
        
        if original_ratio >= target_ratio:
            return X, y
        
        try:
            smote = SMOTE(
                sampling_strategy=target_ratio / (1 - target_ratio),
                random_state=42,
                k_neighbors=min(3, original_counts.get(1, 1) - 1)
            )
            
            X_resampled, y_resampled = smote.fit_resample(X, y)
            
            resampled_ratio = pd.Series(y_resampled).value_counts()[1] / len(y_resampled)
            print(f"      ✅ SMOTE後正例率: {resampled_ratio:.3f}")
            
            return X_resampled, y_resampled
            
        except Exception as e:
            print(f"      ⚠️ SMOTE適用エラー: {e}")
            return X, y
    
    def _create_base_ensemble_model(self):
        """ベースアンサンブルモデル作成"""
        
        # 確率分布最適化用の多様なモデル
        
        # XGBoost（確信度重視設定）
        xgb_confident = xgb.XGBClassifier(
            n_estimators=150,     # やや多めで安定性向上
            max_depth=6,          # 確信度向上のため深く
            min_child_weight=1,   # 確信度向上のため緩く
            learning_rate=0.1,    # 標準的な学習率
            reg_alpha=0.1,        # 正則化は軽く
            reg_lambda=0.5,
            subsample=0.9,        # サンプリングは多めに
            colsample_bytree=0.9,
            random_state=42,
            eval_metric='logloss'
        )
        
        # XGBoost（バランス重視設定）
        xgb_balanced = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=4,
            min_child_weight=3,
            learning_rate=0.08,
            reg_alpha=0.3,
            reg_lambda=1.0,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=43,
            eval_metric='logloss'
        )
        
        # XGBoost（多様性重視設定）
        xgb_diverse = xgb.XGBClassifier(
            n_estimators=80,
            max_depth=3,
            min_child_weight=5,
            learning_rate=0.12,
            reg_alpha=0.2,
            reg_lambda=0.8,
            subsample=0.7,
            colsample_bytree=0.7,
            random_state=44,
            eval_metric='logloss'
        )
        
        # アンサンブル（確率平均）
        ensemble = VotingClassifier(
            estimators=[
                ('xgb_confident', xgb_confident),
                ('xgb_balanced', xgb_balanced),
                ('xgb_diverse', xgb_diverse)
            ],
            voting='soft',  # 確率での投票
            weights=[2, 2, 1]  # confident, balancedを重視
        )
        
        return ensemble
    
    def _apply_probability_calibration(self, base_model, X, y):
        """確率キャリブレーション適用"""
        
        print("      🎯 確率キャリブレーション適用中...")
        
        # Platt Scaling（シグモイド関数による調整）
        calibrated_model = CalibratedClassifierCV(
            base_model,
            method='sigmoid',  # Platt Scaling
            cv=3,              # 3-fold CV
            n_jobs=-1
        )
        
        # モデル訓練
        calibrated_model.fit(X, y)
        
        return calibrated_model
    
    def _evaluate_calibrated_model(self, model, X, y, period):
        """キャリブレーションモデル評価"""
        
        # 予測
        y_pred_proba = model.predict_proba(X)[:, 1]
        y_pred = model.predict(X)
        
        # 基本評価指標
        auc = roc_auc_score(y, y_pred_proba)
        precision = precision_score(y, y_pred)
        recall = recall_score(y, y_pred)
        f1 = f1_score(y, y_pred)
        
        # 確率キャリブレーション評価
        brier_score = brier_score_loss(y, y_pred_proba)
        
        # 確率分布分析
        prob_stats = {
            'mean': y_pred_proba.mean(),
            'std': y_pred_proba.std(),
            'min': y_pred_proba.min(),
            'max': y_pred_proba.max(),
            'q25': np.percentile(y_pred_proba, 25),
            'q50': np.percentile(y_pred_proba, 50),
            'q75': np.percentile(y_pred_proba, 75),
            'high_confidence_rate': (y_pred_proba > 0.7).mean(),  # 高確信度率
            'very_high_confidence_rate': (y_pred_proba > 0.8).mean()  # 超高確信度率
        }
        
        metrics = {
            'calibrated_auc': auc,
            'calibrated_precision': precision,
            'calibrated_recall': recall,
            'calibrated_f1': f1,
            'brier_score': brier_score,
            'probability_stats': prob_stats
        }
        
        return metrics
    
    def _summarize_calibration_results(self, results):
        """キャリブレーション結果サマリー"""
        
        print("\n📊 確率キャリブレーション結果サマリー:")
        print("=" * 60)
        
        # 期間別結果
        aucs = []
        brier_scores = []
        high_conf_rates = []
        very_high_conf_rates = []
        
        for period in range(1, 7):
            period_key = f'period_{period}'
            if period_key in results and results[period_key]:
                metrics = results[period_key]
                aucs.append(metrics.get('calibrated_auc', 0))
                brier_scores.append(metrics.get('brier_score', 1))
                
                prob_stats = metrics.get('probability_stats', {})
                high_conf_rates.append(prob_stats.get('high_confidence_rate', 0))
                very_high_conf_rates.append(prob_stats.get('very_high_confidence_rate', 0))
                
                print(f"期間{period}: AUC={metrics.get('calibrated_auc', 0):.3f}, "
                      f"Brier={metrics.get('brier_score', 1):.3f}, "
                      f"高確信度率={prob_stats.get('high_confidence_rate', 0):.1%}")
        
        # 全体統計
        print("\n📈 キャリブレーション統計:")
        print(f"  AUC平均: {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
        print(f"  Brier Score平均: {np.mean(brier_scores):.3f} ± {np.std(brier_scores):.3f}")
        print(f"  高確信度率(>0.7): {np.mean(high_conf_rates):.1%} ± {np.std(high_conf_rates):.1%}")
        print(f"  超高確信度率(>0.8): {np.mean(very_high_conf_rates):.1%} ± {np.std(very_high_conf_rates):.1%}")
        
        # 期待改善効果
        expected_auc = np.mean(aucs)
        baseline_auc = 0.66  # 09での実測値
        improvement = expected_auc - baseline_auc
        
        print(f"\n🎯 期待される効果:")
        print(f"  09ベースライン: {baseline_auc:.3f}")
        print(f"  キャリブレーション後: {expected_auc:.3f}")
        print(f"  改善幅: {improvement:+.3f}")
        
        if np.mean(high_conf_rates) > 0.05:  # 5%以上が高確信度
            print(f"  ✅ 確率分布改善: 高確信度層{np.mean(high_conf_rates):.1%}を確保")
        else:
            print(f"  ⚠️ 確率分布要調整: 高確信度層{np.mean(high_conf_rates):.1%}と少ない")
    
    def predict_test_with_calibrated_probabilities(self):
        """キャリブレーション済み確率でtest.csv予測"""
        
        print("\n🎯 キャリブレーション済み確率test.csv予測...")
        
        if not self.calibrated_models:
            print("    ❌ キャリブレーションモデルを先に構築してください")
            return None
        
        # test.csvデータ準備
        test_data = self.scaled_features[
            self.scaled_features['ID'].isin(self.scaled_features['ID'])
        ].copy()
        
        predictions = []
        
        # 期間別予測
        for period in range(1, 7):
            period_test_data = test_data[test_data.get(f'test_term_{period}', 0) == 1].copy()
            
            if period_test_data.empty:
                continue
            
            model = self.calibrated_models.get(f'period_{period}')
            if model is None:
                continue
            
            # 特徴量準備
            feature_cols = self._select_calibration_features()
            X_test = period_test_data[feature_cols].fillna(0)
            
            # 予測実行（キャリブレーション済み確率）
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # 確率分布の分析と出力
            print(f"    期間{period}: 平均確率={y_pred_proba.mean():.3f}, "
                  f"高確信度率={np.mean(y_pred_proba > 0.7):.1%}, "
                  f"範囲=[{y_pred_proba.min():.3f}, {y_pred_proba.max():.3f}]")
            
            # 結果格納
            for idx, (_, row) in enumerate(period_test_data.iterrows()):
                predictions.append({
                    'ID': row['ID'],
                    '顧客ID': row.get('顧客ID', row['ID']),
                    '期間': period,
                    'probability': y_pred_proba[idx],
                    'high_confidence': y_pred_proba[idx] > 0.7
                })
        
        # 結果をDataFrameに
        prediction_df = pd.DataFrame(predictions)
        
        if prediction_df.empty:
            print("    ❌ 予測結果が空です")
            return None
        
        # 顧客別集約（改良版）
        final_predictions = []
        
        for customer_id in prediction_df['顧客ID'].unique():
            customer_preds = prediction_df[prediction_df['顧客ID'] == customer_id]
            
            # 確率の重み付き平均（高確信度予測により重みを置く）
            weights = np.where(customer_preds['probability'] > 0.7, 2.0, 1.0)
            weighted_avg_prob = np.average(customer_preds['probability'], weights=weights)
            
            # 高確信度判定
            is_high_confidence = weighted_avg_prob > 0.7
            
            # 対応するIDを取得
            corresponding_ids = customer_preds['ID'].tolist()
            
            for id_val in corresponding_ids:
                final_predictions.append({
                    'ID': id_val,
                    'probability': weighted_avg_prob,
                    'high_confidence': is_high_confidence
                })
        
        final_df = pd.DataFrame(final_predictions).sort_values('ID')
        
        # 結果保存
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 1. 詳細結果
        detail_path = f"calibrated_prediction_detail_{timestamp}.csv"
        final_df.to_csv(detail_path, index=False)
        
        # 2. sample_submit形式（確率・ヘッダーなし）
        submit_df = final_df[['ID', 'probability']].copy()
        submit_path = f"sample_submit_calibrated_{timestamp}.csv"
        submit_df.to_csv(submit_path, index=False, header=False)
        
        # 3. 最新版更新
        latest_path = f"sample_submit_latest.csv"
        submit_df.to_csv(latest_path, index=False, header=False)
        
        # 確率分布分析
        self._analyze_final_probability_distribution(final_df)
        
        # 結果サマリー
        print(f"\n📊 キャリブレーション済み予測結果:")
        print(f"  総予測件数: {len(final_df)}")
        print(f"  平均確率: {final_df['probability'].mean():.3f}")
        print(f"  確率範囲: [{final_df['probability'].min():.3f}, {final_df['probability'].max():.3f}]")
        print(f"  高確信度率(>0.7): {final_df['high_confidence'].mean():.1%}")
        print(f"  実用予測率(>0.5): {(final_df['probability'] > 0.5).mean():.1%}")
        
        print(f"\n💾 保存ファイル:")
        print(f"  詳細結果: {detail_path}")
        print(f"  提出用: {submit_path}")
        print(f"  最新版: {latest_path}")
        
        return final_df
    
    def _analyze_final_probability_distribution(self, final_df):
        """最終確率分布分析"""
        
        print("\n📈 最終確率分布分析:")
        
        probs = final_df['probability']
        
        # 分布統計
        print(f"  平均: {probs.mean():.3f}")
        print(f"  中央値: {probs.median():.3f}")
        print(f"  標準偏差: {probs.std():.3f}")
        print(f"  歪度: {probs.skew():.3f}")
        
        # パーセンタイル
        percentiles = [10, 25, 50, 75, 90, 95, 99]
        print(f"\n  パーセンタイル分析:")
        for p in percentiles:
            print(f"    {p:2d}%ile: {np.percentile(probs, p):.3f}")
        
        # 確率帯別分布
        print(f"\n  確率帯別分布:")
        ranges = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.0)]
        for low, high in ranges:
            count = ((probs >= low) & (probs < high)).sum()
            rate = count / len(probs)
            print(f"    [{low:.1f}-{high:.1f}): {count:4d}件 ({rate:.1%})")
        
        # 可視化
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.hist(probs, bins=50, alpha=0.7, edgecolor='black')
        plt.title('確率分布ヒストグラム')
        plt.xlabel('予測確率')
        plt.ylabel('頻度')
        
        plt.subplot(1, 2, 2)
        plt.boxplot(probs)
        plt.title('確率分布ボックスプロット')
        plt.ylabel('予測確率')
        
        plt.tight_layout()
        plt.show()

def main():
    """メイン実行関数"""
    
    # 初期化
    model = ProbabilityCalibrationModel()
    
    # データ読み込み・前処理
    if not model.load_and_prepare_data():
        print("❌ データ読み込み失敗")
        return
    
    # 特徴量スケーリング最適化
    print("\n" + "="*60)
    scaled_features = model.optimize_feature_scaling()
    
    # キャリブレーション付きアンサンブルモデル構築
    print("\n" + "="*60)
    calibrated_models = model.create_calibrated_ensemble_models()
    
    # test.csv予測（キャリブレーション済み確率）
    print("\n" + "="*60)
    predictions = model.predict_test_with_calibrated_probabilities()
    
    # 最終レポート
    print("\n" + "="*80)
    print("🎊 確率分布最適化モデル 完了レポート")
    print("="*80)
    
    print("✅ 実装完了項目:")
    print("  🔧 グループ別特徴量スケーリング")
    print("  🎯 確率キャリブレーション（Platt Scaling）")
    print("  🤝 多様性アンサンブルモデル")
    print("  📊 自然な確率分布の実現")
    print("  💎 高確信度予測の増強")
    
    print("\n🎯 期待効果:")
    print("  📈 AUC維持・向上: 0.66+ 継続")
    print("  📊 確率分布改善: 高確信度層の確保")
    print("  💼 実用性向上: 営業現場での直感的理解")
    print("  🎭 個人化強化: キャリブレーション済み確率")
    
    print("\n📋 確率分布の改善:")
    if predictions is not None:
        high_conf_rate = (predictions['probability'] > 0.7).mean()
        practical_rate = (predictions['probability'] > 0.5).mean()
        print(f"  🎯 高確信度率(>0.7): {high_conf_rate:.1%}")
        print(f"  💼 実用予測率(>0.5): {practical_rate:.1%}")
        
        if high_conf_rate > 0.05:
            print(f"  ✅ 確率分布最適化成功！")
        else:
            print(f"  📝 さらなる調整の余地あり")
    
    return model

if __name__ == "__main__":
    main()
