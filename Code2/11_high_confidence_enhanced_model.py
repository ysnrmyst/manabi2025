#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
高確信度予測強化モデル - 0.7+の営業価値高い予測の実現
Code2/11_high_confidence_enhanced_model.py

目的:
- 10の改善（平均0.206）を基盤に高確信度層を創出
- 0.7+の確率を持つ営業優先顧客の特定
- 保守的すぎるキャリブレーションの調整
- 実用的な確率分布（0.05-0.95）の実現

戦略:
1. より攻撃的なモデル設定
2. 確信度ブースト技術
3. 選択的キャリブレーション
4. 高確信度層の強制創出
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
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, PowerTransformer
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, brier_score_loss
from imblearn.over_sampling import SMOTE, BorderlineSMOTE, ADASYN
from scipy import stats

print("=" * 80)
print("🚀 高確信度予測強化モデル - 営業価値最大化版")
print("=" * 80)

class HighConfidenceEnhancedModel:
    """高確信度予測強化モデル"""
    
    def __init__(self, base_path="/content/drive/MyDrive/MDXQ"):
        """初期化"""
        self.base_path = base_path
        self.enhanced_features = None
        self.confidence_models = {}
        self.confidence_scalers = {}
        self.results = {}
        
        print(f"🏠 ベースパス: {base_path}")
    
    def load_and_enhance_features(self):
        """データ読み込みと高確信度向け特徴量強化"""
        
        print("\n📂 高確信度向けデータ強化...")
        
        try:
            # 基本データ
            self.train_df = pd.read_csv(f"{self.base_path}/train.csv")
            self.test_df = pd.read_csv(f"{self.base_path}/test.csv")
            
            # 統合データ作成
            self.enhanced_features = self._create_confidence_enhanced_features()
            
            print(f"    ✅ 高確信度向け特徴量: {self.enhanced_features.shape}")
            
            return True
            
        except Exception as e:
            print(f"❌ データ強化失敗: {e}")
            return False
    
    def _create_confidence_enhanced_features(self):
        """高確信度予測向け特徴量強化"""
        
        print("    🔥 高確信度特徴量エンジニアリング...")
        
        # ベースデータ統合
        base_data = pd.concat([self.train_df, self.test_df], ignore_index=True)
        
        # 1. 極値・異常値特徴量（高確信度の源泉）
        enhanced_data = self._create_extreme_value_features(base_data)
        
        # 2. 非線形変換特徴量（確信度向上）
        enhanced_data = self._create_nonlinear_transformation_features(enhanced_data)
        
        # 3. 集約・統計特徴量（パターン強化）
        enhanced_data = self._create_statistical_aggregation_features(enhanced_data)
        
        # 4. 確信度ブースト特徴量
        enhanced_data = self._create_confidence_boost_features(enhanced_data)
        
        return enhanced_data
    
    def _create_extreme_value_features(self, df):
        """極値・異常値特徴量（高確信度の指標）"""
        
        print("      💥 極値特徴量作成...")
        
        enhanced_df = df.copy()
        
        # 極値検出
        for col in ['取得価額', '時価価額', '評価損益']:
            if col in enhanced_df.columns:
                # パーセンタイル基準
                q99 = enhanced_df[col].quantile(0.99)
                q95 = enhanced_df[col].quantile(0.95)
                q05 = enhanced_df[col].quantile(0.05)
                q01 = enhanced_df[col].quantile(0.01)
                
                # 極値フラグ
                enhanced_df[f'{col}_超高額'] = (enhanced_df[col] >= q99).astype(int)
                enhanced_df[f'{col}_高額'] = (enhanced_df[col] >= q95).astype(int)
                enhanced_df[f'{col}_低額'] = (enhanced_df[col] <= q05).astype(int)
                enhanced_df[f'{col}_超低額'] = (enhanced_df[col] <= q01).astype(int)
                
                # Z-score異常値
                z_scores = np.abs(stats.zscore(enhanced_df[col].fillna(0)))
                enhanced_df[f'{col}_異常値'] = (z_scores > 3).astype(int)
                enhanced_df[f'{col}_準異常値'] = (z_scores > 2).astype(int)
        
        # 損益率の極値
        enhanced_df['損益率'] = enhanced_df['評価損益'] / (enhanced_df['取得価額'] + 1)
        enhanced_df['超高収益'] = (enhanced_df['損益率'] > 0.5).astype(int)  # 50%以上の利益
        enhanced_df['高収益'] = (enhanced_df['損益率'] > 0.2).astype(int)   # 20%以上の利益
        enhanced_df['大損失'] = (enhanced_df['損益率'] < -0.3).astype(int)  # 30%以上の損失
        enhanced_df['損失'] = (enhanced_df['損益率'] < -0.1).astype(int)   # 10%以上の損失
        
        return enhanced_df
    
    def _create_nonlinear_transformation_features(self, df):
        """非線形変換特徴量（確信度向上）"""
        
        print("      🌀 非線形変換特徴量作成...")
        
        enhanced_df = df.copy()
        
        # 対数変換（右裾の拡張）
        for col in ['取得価額', '時価価額']:
            if col in enhanced_df.columns:
                enhanced_df[f'{col}_log'] = np.log1p(enhanced_df[col])
                enhanced_df[f'{col}_sqrt'] = np.sqrt(enhanced_df[col])
                enhanced_df[f'{col}_square'] = enhanced_df[col] ** 2
        
        # 指数変換（極値の強調）
        enhanced_df['評価損益_exp'] = np.sign(enhanced_df['評価損益']) * np.expm1(np.abs(enhanced_df['評価損益'] / 1000000))
        
        # Box-Cox風変換
        for col in ['取得価額', '時価価額']:
            if col in enhanced_df.columns and enhanced_df[col].min() > 0:
                try:
                    # 簡易Box-Cox（λ=0.5）
                    enhanced_df[f'{col}_boxcox'] = (enhanced_df[col] ** 0.5 - 1) / 0.5
                except:
                    enhanced_df[f'{col}_boxcox'] = enhanced_df[col]
        
        # 投資方針の非線形強化
        enhanced_df['投資方針_square'] = enhanced_df['投資方針'] ** 2
        enhanced_df['投資方針_sqrt'] = np.sqrt(enhanced_df['投資方針'])
        
        return enhanced_df
    
    def _create_statistical_aggregation_features(self, df):
        """統計的集約特徴量（パターン強化）"""
        
        print("      📊 統計集約特徴量作成...")
        
        enhanced_df = df.copy()
        
        # 顧客レベル集約統計
        for group_col in ['住所コード', '投資方針']:
            if group_col in enhanced_df.columns:
                # 平均からの乖離
                group_mean = enhanced_df.groupby(group_col)['時価価額'].transform('mean')
                enhanced_df[f'{group_col}_時価価額_乖離'] = enhanced_df['時価価額'] - group_mean
                
                # グループ内順位
                enhanced_df[f'{group_col}_時価価額_順位'] = enhanced_df.groupby(group_col)['時価価額'].rank(pct=True)
                
                # グループサイズ
                enhanced_df[f'{group_col}_グループサイズ'] = enhanced_df.groupby(group_col)['顧客ID'].transform('count')
        
        # 複合統計指標
        enhanced_df['資産効率性'] = enhanced_df['評価損益'] / (enhanced_df['時価価額'] + 1)
        enhanced_df['投資積極性'] = enhanced_df['時価価額'] * enhanced_df['投資方針']
        enhanced_df['リスク調整リターン'] = enhanced_df['評価損益'] / (enhanced_df['投資方針'] + 1)
        
        return enhanced_df
    
    def _create_confidence_boost_features(self, df):
        """確信度ブースト特徴量"""
        
        print("      🚀 確信度ブースト特徴量作成...")
        
        enhanced_df = df.copy()
        
        # 高確信度シグナル組み合わせ
        confidence_signals = []
        
        # シグナル1: 高額投資
        if '取得価額_超高額' in enhanced_df.columns:
            confidence_signals.append(enhanced_df['取得価額_超高額'])
        
        # シグナル2: 高収益
        if '超高収益' in enhanced_df.columns:
            confidence_signals.append(enhanced_df['超高収益'])
        
        # シグナル3: 積極的投資方針
        confidence_signals.append((enhanced_df['投資方針'] >= 3).astype(int))
        
        # シグナル4: 異常値検出
        if '時価価額_異常値' in enhanced_df.columns:
            confidence_signals.append(enhanced_df['時価価額_異常値'])
        
        # 確信度スコア（複数シグナルの組み合わせ）
        if confidence_signals:
            enhanced_df['確信度スコア'] = sum(confidence_signals)
            enhanced_df['高確信度フラグ'] = (enhanced_df['確信度スコア'] >= 2).astype(int)
            enhanced_df['超高確信度フラグ'] = (enhanced_df['確信度スコア'] >= 3).astype(int)
        
        # 相互作用の強化
        enhanced_df['投資方針_x_資産効率性'] = enhanced_df['投資方針'] * enhanced_df.get('資産効率性', 0)
        enhanced_df['確信度_x_投資積極性'] = enhanced_df.get('確信度スコア', 0) * enhanced_df.get('投資積極性', 0)
        
        return enhanced_df
    
    def create_aggressive_confidence_models(self):
        """攻撃的高確信度モデル構築"""
        
        print("\n🔥 攻撃的高確信度モデル構築...")
        
        if self.enhanced_features is None:
            print("    ❌ 強化特徴量を先に作成してください")
            return None
        
        models = {}
        results = {}
        
        # 各期間で攻撃的モデル構築
        for period in range(1, 7):
            print(f"\n🎯 期間{period} 攻撃的モデル構築中...")
            
            period_results = self._build_aggressive_model_for_period(period)
            
            models[f'period_{period}'] = period_results['model']
            results[f'period_{period}'] = period_results['metrics']
        
        self.confidence_models = models
        self.results = results
        
        # 結果サマリー
        self._summarize_aggressive_results(results)
        
        return models
    
    def _build_aggressive_model_for_period(self, period):
        """期間別攻撃的モデル構築"""
        
        # 訓練データ準備
        train_data = self.enhanced_features[
            self.enhanced_features.get(f'train_term_{period}', 0) == 1
        ].copy()
        
        if train_data.empty:
            print(f"    ⚠️ 期間{period}の訓練データが空です")
            return {'model': None, 'metrics': {}}
        
        # 攻撃的特徴量選択
        feature_cols = self._select_aggressive_features()
        
        X = train_data[feature_cols].fillna(0)
        y = train_data['y']
        
        # 攻撃的前処理
        X_processed, y_processed = self._apply_aggressive_preprocessing(X, y)
        
        # 攻撃的アンサンブルモデル作成
        aggressive_model = self._create_aggressive_ensemble()
        
        # 選択的キャリブレーション適用
        final_model = self._apply_selective_calibration(aggressive_model, X_processed, y_processed)
        
        # 評価
        metrics = self._evaluate_aggressive_model(final_model, X_processed, y_processed, period)
        
        print(f"    ✅ 期間{period}: 攻撃的AUC={metrics['aggressive_auc']:.3f}")
        print(f"       高確信度率={metrics['high_confidence_rate']:.1%}")
        
        return {'model': final_model, 'metrics': metrics, 'features': feature_cols}
    
    def _select_aggressive_features(self):
        """攻撃的特徴量選択"""
        
        # 確信度向上に効果的な特徴量を優先選択
        priority_features = [
            # ベース特徴量
            '取得価額', '時価価額', '評価損益', '投資方針',
            
            # 極値特徴量（高確信度の源泉）
            '取得価額_超高額', '時価価額_超高額', '評価損益_異常値',
            '超高収益', '高収益', '大損失',
            
            # 非線形変換
            '取得価額_log', '時価価額_log', '評価損益_exp',
            '投資方針_square',
            
            # 確信度ブースト
            '確信度スコア', '高確信度フラグ', '超高確信度フラグ',
            '投資積極性', 'リスク調整リターン',
            
            # 相互作用
            '投資方針_x_資産効率性', '確信度_x_投資積極性'
        ]
        
        # 実際に存在する特徴量のみ選択
        available_features = [col for col in priority_features 
                            if col in self.enhanced_features.columns]
        
        print(f"      🎯 攻撃的特徴量: {len(available_features)}個")
        
        return available_features
    
    def _apply_aggressive_preprocessing(self, X, y):
        """攻撃的前処理"""
        
        print("      🔥 攻撃的前処理適用...")
        
        # 1. 攻撃的スケーリング（極値を保持）
        scaler = RobustScaler(quantile_range=(10, 90))  # より極値を保持
        X_scaled = pd.DataFrame(
            scaler.fit_transform(X),
            columns=X.columns,
            index=X.index
        )
        self.confidence_scalers[f'scaler'] = scaler
        
        # 2. 攻撃的SMOTE（高い正例率）
        X_resampled, y_resampled = self._apply_aggressive_smote(X_scaled, y)
        
        return X_resampled, y_resampled
    
    def _apply_aggressive_smote(self, X, y, target_ratio=0.35):
        """攻撃的SMOTE（高確信度層創出用）"""
        
        original_counts = pd.Series(y).value_counts()
        original_ratio = original_counts.get(1, 0) / len(y)
        
        print(f"      💥 攻撃的SMOTE: {original_ratio:.3f} → {target_ratio:.3f}")
        
        if original_ratio >= target_ratio:
            return X, y
        
        try:
            # BorderlineSMOTE（境界付近の難しいケースに特化）
            smote = BorderlineSMOTE(
                sampling_strategy=target_ratio / (1 - target_ratio),
                random_state=42,
                k_neighbors=min(3, original_counts.get(1, 1) - 1),
                kind='borderline-1'
            )
            
            X_resampled, y_resampled = smote.fit_resample(X, y)
            
            resampled_ratio = pd.Series(y_resampled).value_counts()[1] / len(y_resampled)
            print(f"      ✅ 攻撃的SMOTE後: {resampled_ratio:.3f}")
            
            return X_resampled, y_resampled
            
        except Exception as e:
            print(f"      ⚠️ 攻撃的SMOTE失敗: {e}")
            # フォールバック: 通常SMOTE
            try:
                smote = SMOTE(
                    sampling_strategy=target_ratio / (1 - target_ratio),
                    random_state=42,
                    k_neighbors=min(3, original_counts.get(1, 1) - 1)
                )
                return smote.fit_resample(X, y)
            except:
                return X, y
    
    def _create_aggressive_ensemble(self):
        """攻撃的アンサンブルモデル作成"""
        
        # 確信度重視の攻撃的設定
        
        # XGBoost確信度特化型
        xgb_confident = xgb.XGBClassifier(
            n_estimators=200,     # 多めでパターン学習強化
            max_depth=8,          # 深く（確信度向上）
            min_child_weight=1,   # 少なく（細かいパターン検出）
            learning_rate=0.12,   # やや高く（攻撃的学習）
            reg_alpha=0.05,       # L1正則化は最小限
            reg_lambda=0.3,       # L2正則化も軽く
            subsample=0.95,       # サンプリングは多めに
            colsample_bytree=0.95,
            colsample_bylevel=0.95,
            random_state=42,
            eval_metric='logloss'
        )
        
        # XGBoost極値検出型
        xgb_extreme = xgb.XGBClassifier(
            n_estimators=150,
            max_depth=10,         # 非常に深く（極値パターン）
            min_child_weight=1,
            learning_rate=0.15,   # 高学習率
            reg_alpha=0.01,       # 正則化ほぼなし
            reg_lambda=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=43,
            eval_metric='logloss'
        )
        
        # XGBoost多様性型（バランス）
        xgb_diverse = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            min_child_weight=2,
            learning_rate=0.1,
            reg_alpha=0.1,
            reg_lambda=0.5,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=44,
            eval_metric='logloss'
        )
        
        # 攻撃的アンサンブル（確信度重視の重み）
        ensemble = VotingClassifier(
            estimators=[
                ('xgb_confident', xgb_confident),
                ('xgb_extreme', xgb_extreme),
                ('xgb_diverse', xgb_diverse)
            ],
            voting='soft',
            weights=[3, 3, 1]  # 攻撃的モデルを重視
        )
        
        return ensemble
    
    def _apply_selective_calibration(self, model, X, y):
        """選択的キャリブレーション（高確信度保持）"""
        
        print("      🎯 選択的キャリブレーション適用...")
        
        # まずモデル訓練
        model.fit(X, y)
        
        # 生の確率取得
        raw_proba = model.predict_proba(X)[:, 1]
        
        # 高確信度（上位10%）はキャリブレーションをスキップ
        high_confidence_threshold = np.percentile(raw_proba, 90)
        
        # 低・中確信度のみキャリブレーション
        low_mid_mask = raw_proba < high_confidence_threshold
        
        if low_mid_mask.sum() > 0:
            # 部分的キャリブレーション
            partial_calibrator = CalibratedClassifierCV(
                model,
                method='isotonic',  # より柔軟な調整
                cv=2,               # 軽いCV
            )
            partial_calibrator.fit(X[low_mid_mask], y[low_mid_mask])
            
            # カスタムラッパー作成
            class SelectivelyCallibratedModel:
                def __init__(self, base_model, calibrator, threshold):
                    self.base_model = base_model
                    self.calibrator = calibrator
                    self.threshold = threshold
                
                def predict_proba(self, X):
                    # 生確率
                    raw_proba = self.base_model.predict_proba(X)
                    
                    # 高確信度は生確率をそのまま使用
                    high_conf_mask = raw_proba[:, 1] >= self.threshold
                    
                    # 低・中確信度はキャリブレーション
                    result_proba = raw_proba.copy()
                    if (~high_conf_mask).sum() > 0:
                        calibrated_proba = self.calibrator.predict_proba(X[~high_conf_mask])
                        result_proba[~high_conf_mask] = calibrated_proba
                    
                    return result_proba
                
                def predict(self, X):
                    proba = self.predict_proba(X)
                    return (proba[:, 1] > 0.5).astype(int)
            
            return SelectivelyCallibratedModel(model, partial_calibrator, high_confidence_threshold)
        
        else:
            # 高確信度層がない場合は通常のキャリブレーション
            calibrated = CalibratedClassifierCV(model, method='isotonic', cv=2)
            calibrated.fit(X, y)
            return calibrated
    
    def _evaluate_aggressive_model(self, model, X, y, period):
        """攻撃的モデル評価"""
        
        # 予測
        y_pred_proba = model.predict_proba(X)[:, 1]
        y_pred = model.predict(X)
        
        # 基本評価指標
        auc = roc_auc_score(y, y_pred_proba)
        precision = precision_score(y, y_pred)
        recall = recall_score(y, y_pred)
        f1 = f1_score(y, y_pred)
        
        # 高確信度分析
        high_confidence_rate = (y_pred_proba > 0.7).mean()
        very_high_confidence_rate = (y_pred_proba > 0.8).mean()
        ultra_high_confidence_rate = (y_pred_proba > 0.9).mean()
        
        # 確率分布統計
        prob_stats = {
            'mean': y_pred_proba.mean(),
            'std': y_pred_proba.std(),
            'min': y_pred_proba.min(),
            'max': y_pred_proba.max(),
            'q90': np.percentile(y_pred_proba, 90),
            'q95': np.percentile(y_pred_proba, 95),
            'q99': np.percentile(y_pred_proba, 99),
        }
        
        metrics = {
            'aggressive_auc': auc,
            'aggressive_precision': precision,
            'aggressive_recall': recall,
            'aggressive_f1': f1,
            'high_confidence_rate': high_confidence_rate,
            'very_high_confidence_rate': very_high_confidence_rate,
            'ultra_high_confidence_rate': ultra_high_confidence_rate,
            'probability_stats': prob_stats
        }
        
        return metrics
    
    def _summarize_aggressive_results(self, results):
        """攻撃的結果サマリー"""
        
        print("\n🔥 攻撃的高確信度モデル結果サマリー:")
        print("=" * 60)
        
        # 期間別結果
        aucs = []
        high_conf_rates = []
        very_high_conf_rates = []
        ultra_high_conf_rates = []
        max_probs = []
        
        for period in range(1, 7):
            period_key = f'period_{period}'
            if period_key in results and results[period_key]:
                metrics = results[period_key]
                aucs.append(metrics.get('aggressive_auc', 0))
                high_conf_rates.append(metrics.get('high_confidence_rate', 0))
                very_high_conf_rates.append(metrics.get('very_high_confidence_rate', 0))
                ultra_high_conf_rates.append(metrics.get('ultra_high_confidence_rate', 0))
                
                prob_stats = metrics.get('probability_stats', {})
                max_probs.append(prob_stats.get('max', 0))
                
                print(f"期間{period}: AUC={metrics.get('aggressive_auc', 0):.3f}, "
                      f"高確信度={metrics.get('high_confidence_rate', 0):.1%}, "
                      f"最大確率={prob_stats.get('max', 0):.3f}")
        
        # 全体統計
        print("\n🎯 攻撃的モデル統計:")
        print(f"  AUC平均: {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
        print(f"  高確信度率(>0.7): {np.mean(high_conf_rates):.1%} ± {np.std(high_conf_rates):.1%}")
        print(f"  超高確信度率(>0.8): {np.mean(very_high_conf_rates):.1%} ± {np.std(very_high_conf_rates):.1%}")
        print(f"  極高確信度率(>0.9): {np.mean(ultra_high_conf_rates):.1%} ± {np.std(ultra_high_conf_rates):.1%}")
        print(f"  最大確率平均: {np.mean(max_probs):.3f}")
        
        # 成功判定
        success_rate = np.mean(high_conf_rates)
        if success_rate > 0.05:  # 5%以上
            print(f"  ✅ 高確信度層創出成功！ ({success_rate:.1%})")
        elif success_rate > 0.01:  # 1%以上
            print(f"  🔸 部分的成功 ({success_rate:.1%})")
        else:
            print(f"  ❌ 高確信度層創出失敗 ({success_rate:.1%})")
    
    def predict_test_with_high_confidence(self):
        """高確信度test.csv予測"""
        
        print("\n🎯 高確信度test.csv予測...")
        
        if not self.confidence_models:
            print("    ❌ 攻撃的モデルを先に構築してください")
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
            
            model = self.confidence_models.get(f'period_{period}')
            if model is None:
                continue
            
            # 特徴量準備
            feature_cols = self._select_aggressive_features()
            X_test = period_test_data[feature_cols].fillna(0)
            
            # スケーリング適用
            if f'scaler' in self.confidence_scalers:
                scaler = self.confidence_scalers[f'scaler']
                X_test_scaled = pd.DataFrame(
                    scaler.transform(X_test),
                    columns=X_test.columns,
                    index=X_test.index
                )
            else:
                X_test_scaled = X_test
            
            # 高確信度予測実行
            y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
            
            # 確率分布分析
            print(f"    期間{period}: 平均={y_pred_proba.mean():.3f}, "
                  f"最大={y_pred_proba.max():.3f}, "
                  f"高確信度率={np.mean(y_pred_proba > 0.7):.1%}")
            
            # 結果格納
            for idx, (_, row) in enumerate(period_test_data.iterrows()):
                predictions.append({
                    'ID': row.get('ID', idx),
                    '顧客ID': row.get('顧客ID', row.get('ID', idx)),
                    '期間': period,
                    'probability': y_pred_proba[idx],
                    'high_confidence': y_pred_proba[idx] > 0.7,
                    'very_high_confidence': y_pred_proba[idx] > 0.8
                })
        
        # 結果をDataFrameに
        prediction_df = pd.DataFrame(predictions)
        
        if prediction_df.empty:
            print("    ❌ 予測結果が空です")
            return None
        
        # 顧客別集約（攻撃的版）
        final_predictions = []
        
        for customer_id in prediction_df['顧客ID'].unique():
            customer_preds = prediction_df[prediction_df['顧客ID'] == customer_id]
            
            # 確率の最大値重視集約
            max_probability = customer_preds['probability'].max()
            mean_probability = customer_preds['probability'].mean()
            
            # 攻撃的集約（最大値に重みを置く）
            aggressive_probability = 0.7 * max_probability + 0.3 * mean_probability
            
            # 高確信度判定
            is_high_confidence = aggressive_probability > 0.7
            is_very_high_confidence = aggressive_probability > 0.8
            
            # 対応するIDを取得
            corresponding_ids = customer_preds['ID'].tolist()
            
            for id_val in corresponding_ids:
                final_predictions.append({
                    'ID': id_val,
                    'probability': aggressive_probability,
                    'high_confidence': is_high_confidence,
                    'very_high_confidence': is_very_high_confidence
                })
        
        final_df = pd.DataFrame(final_predictions).sort_values('ID')
        
        # 結果保存
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 1. 詳細結果
        detail_path = f"high_confidence_prediction_detail_{timestamp}.csv"
        final_df.to_csv(detail_path, index=False)
        
        # 2. sample_submit形式
        submit_df = final_df[['ID', 'probability']].copy()
        submit_path = f"sample_submit_high_confidence_{timestamp}.csv"
        submit_df.to_csv(submit_path, index=False, header=False)
        
        # 3. 最新版更新
        latest_path = f"sample_submit_latest.csv"
        submit_df.to_csv(latest_path, index=False, header=False)
        
        # 最終分析
        self._analyze_high_confidence_distribution(final_df)
        
        return final_df
    
    def _analyze_high_confidence_distribution(self, final_df):
        """高確信度分布分析"""
        
        print("\n🔥 高確信度分布分析:")
        
        probs = final_df['probability']
        
        # 基本統計
        print(f"  平均確率: {probs.mean():.3f}")
        print(f"  最大確率: {probs.max():.3f}")
        print(f"  最小確率: {probs.min():.3f}")
        print(f"  標準偏差: {probs.std():.3f}")
        
        # 高確信度統計
        print(f"\n  確信度レベル分析:")
        print(f"    >0.5 (実用レベル): {(probs > 0.5).mean():.1%}")
        print(f"    >0.6 (高レベル): {(probs > 0.6).mean():.1%}")
        print(f"    >0.7 (高確信度): {(probs > 0.7).mean():.1%}")
        print(f"    >0.8 (超高確信度): {(probs > 0.8).mean():.1%}")
        print(f"    >0.9 (極高確信度): {(probs > 0.9).mean():.1%}")
        
        # パーセンタイル
        print(f"\n  確率パーセンタイル:")
        for p in [50, 75, 90, 95, 99]:
            print(f"    {p:2d}%ile: {np.percentile(probs, p):.3f}")
        
        # 営業価値分析
        high_value_rate = (probs > 0.7).mean()
        practical_rate = (probs > 0.5).mean()
        
        print(f"\n💼 営業価値分析:")
        print(f"  高価値層(>0.7): {high_value_rate:.1%} → {int(len(final_df) * high_value_rate)}件")
        print(f"  実用層(>0.5): {practical_rate:.1%} → {int(len(final_df) * practical_rate)}件")
        
        if high_value_rate > 0.05:
            print(f"  ✅ 営業価値の高い層を確保！")
        elif practical_rate > 0.15:
            print(f"  🔸 実用レベルは確保")
        else:
            print(f"  ⚠️ さらなる調整が必要")

def main():
    """メイン実行関数"""
    
    # 初期化
    model = HighConfidenceEnhancedModel()
    
    # データ読み込み・特徴量強化
    if not model.load_and_enhance_features():
        print("❌ データ強化失敗")
        return
    
    # 攻撃的高確信度モデル構築
    print("\n" + "="*60)
    confidence_models = model.create_aggressive_confidence_models()
    
    # test.csv高確信度予測
    print("\n" + "="*60)
    predictions = model.predict_test_with_high_confidence()
    
    # 最終レポート
    print("\n" + "="*80)
    print("🚀 高確信度予測強化モデル 完了レポート")
    print("="*80)
    
    print("✅ 実装完了項目:")
    print("  💥 極値・異常値特徴量エンジニアリング")
    print("  🌀 非線形変換によるパターン強化")
    print("  🔥 攻撃的アンサンブルモデル")
    print("  🎯 選択的キャリブレーション")
    print("  🚀 確信度ブースト技術")
    
    print("\n🎯 期待効果:")
    print("  📈 AUC維持: 0.65+ 継続期待")
    print("  🎯 高確信度創出: >0.7層の確保")
    print("  💼 営業価値最大化: 優先層の明確化")
    print("  🔥 攻撃的予測: 保守性からの脱却")
    
    if predictions is not None:
        high_conf_rate = (predictions['probability'] > 0.7).mean()
        practical_rate = (predictions['probability'] > 0.5).mean()
        max_prob = predictions['probability'].max()
        
        print(f"\n📊 最終確率分布:")
        print(f"  🎯 高確信度率(>0.7): {high_conf_rate:.1%}")
        print(f"  💼 実用率(>0.5): {practical_rate:.1%}")
        print(f"  🚀 最大確率: {max_prob:.3f}")
        
        if high_conf_rate > 0.05:
            print(f"  ✅ 高確信度層創出成功！")
        elif practical_rate > 0.15:
            print(f"  🔸 実用レベル確保")
        else:
            print(f"  📈 改善の継続が必要")
    
    return model

if __name__ == "__main__":
    main()
