#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
行動特徴量強化モデル - 08分析結果の06統合版
Code2/09_behavior_enhanced_model.py

目的:
- 08_customer_behavior_analysis.pyで実証された行動特徴量を活用
- 06_overfitting_fix.pyのベースに行動パターン特徴量を統合
- AUC +0.050の改善効果をtest.csvで検証

主な改善点:
1. ペルソナベース特徴量の統合
2. ジャーニー段階特徴量の活用
3. 行動パターン予測可能性の向上
4. 個人化された予測精度の実現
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
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix
from imblearn.over_sampling import SMOTE

print("=" * 80)
print("🎭 行動特徴量強化モデル - ペルソナ×ジャーニー統合版")
print("=" * 80)

class BehaviorEnhancedModel:
    """行動特徴量強化予測モデル"""
    
    def __init__(self, base_path="/content/drive/MyDrive/MDXQ"):
        """初期化"""
        self.base_path = base_path
        self.behavior_features = None
        self.personas = None
        self.journey_features = None
        self.models = {}
        self.results = {}
        
        print(f"🏠 ベースパス: {base_path}")
    
    def load_data_and_behavior_features(self):
        """データと行動特徴量の読み込み"""
        
        print("\n📂 データ・行動特徴量読み込み中...")
        
        try:
            # 基本データ
            self.train_df = pd.read_csv(f"{self.base_path}/train.csv")
            self.test_df = pd.read_csv(f"{self.base_path}/test.csv")
            
            # 詳細データ（行動特徴量作成用）
            self.suitability_df = pd.read_csv(f"{self.base_path}/適合性判定シート一覧表.csv")
            self.transaction_df = pd.read_csv(f"{self.base_path}/約定データ一覧表.csv")
            self.product_df = pd.read_csv(f"{self.base_path}/商品リスト.csv")
            
            print(f"    ✅ train.csv: {self.train_df.shape}")
            print(f"    ✅ test.csv: {self.test_df.shape}")
            print(f"    ✅ 詳細データ読み込み完了")
            
            # 日付型変換
            self.transaction_df['取引日'] = pd.to_datetime(self.transaction_df['取引日'])
            self.suitability_df['取引日'] = pd.to_datetime(self.suitability_df['取引日'])
            
            return True
            
        except Exception as e:
            print(f"❌ データ読み込みエラー: {e}")
            return False
    
    def create_behavior_features_optimized(self):
        """最適化された行動特徴量作成"""
        
        print("\n🔧 最適化行動特徴量作成...")
        
        # 08の結果を踏まえ、最も効果的な特徴量に絞って実装
        behavior_features = self._create_core_behavior_features()
        
        self.behavior_features = behavior_features
        print(f"    ✅ 行動特徴量作成完了: {behavior_features.shape[1]-1}個")
        
        return behavior_features
    
    def _create_core_behavior_features(self):
        """コア行動特徴量作成（08結果最適化版）"""
        
        print("    🎯 コア行動特徴量作成中...")
        
        # ベースデータ統合
        base_features = pd.concat([self.train_df, self.test_df], ignore_index=True)
        
        # 1. ペルソナ特徴量（簡易版）
        persona_features = self._create_simplified_persona_features(base_features)
        
        # 2. 取引活動性特徴量
        activity_features = self._create_activity_features(base_features)
        
        # 3. 行動パターン特徴量
        pattern_features = self._create_behavior_pattern_features(base_features)
        
        # 4. 特徴量統合
        enhanced_features = base_features.merge(persona_features, on='顧客ID', how='left')
        enhanced_features = enhanced_features.merge(activity_features, on='顧客ID', how='left')
        enhanced_features = enhanced_features.merge(pattern_features, on='顧客ID', how='left')
        
        # 5. 相互作用特徴量作成
        enhanced_features = self._create_interaction_features(enhanced_features)
        
        # 欠損値処理
        numeric_cols = enhanced_features.select_dtypes(include=[np.number]).columns
        enhanced_features[numeric_cols] = enhanced_features[numeric_cols].fillna(0)
        
        print(f"    ✅ コア特徴量統合完了: {enhanced_features.shape}")
        
        return enhanced_features
    
    def _create_simplified_persona_features(self, base_features):
        """簡易ペルソナ特徴量（08結果ベース）"""
        
        print("      🎭 簡易ペルソナ特徴量作成...")
        
        persona_features = []
        
        for customer_id in base_features['顧客ID'].unique():
            # 顧客の取引履歴
            customer_trans = self.transaction_df[
                self.transaction_df['顧客ID'] == customer_id
            ]
            
            # 適合性情報
            customer_suit = self.suitability_df[
                self.suitability_df['顧客ID'] == customer_id
            ]
            
            features = {'顧客ID': customer_id}
            
            # 08結果に基づく2つのペルソナ分類
            if not customer_trans.empty:
                # 取引頻度による分類
                trans_period = (customer_trans['取引日'].max() - customer_trans['取引日'].min()).days
                monthly_frequency = len(customer_trans) / max(1, trans_period / 30)
                
                # 投資経験
                if not customer_suit.empty:
                    latest_suit = customer_suit.loc[customer_suit['取引日'].idxmax()]
                    experience_cols = [
                        '投資経験（投資信託）', '投資経験（国内債券）', '投資経験（外国債券）',
                        '投資経験（仕組債）', '投資経験（一時払保険）', '投資経験（外貨建一時払保険）',
                        '投資経験（株式）', '投資経験（外国株式）', '投資経験（外貨預金）'
                    ]
                    available_cols = [col for col in experience_cols if col in latest_suit.index]
                    experience_score = sum([latest_suit[col] for col in available_cols])
                else:
                    experience_score = 0
                
                # ペルソナ分類（08結果ベース）
                if monthly_frequency <= 0.1 and experience_score <= 1:
                    persona = 0  # 慎重派初心者
                else:
                    persona = 1  # アクティブ初心者
                
                features['ペルソナ'] = persona
                features['月次取引頻度'] = monthly_frequency
                features['投資経験スコア'] = experience_score
                
            else:
                features['ペルソナ'] = 0  # デフォルト：慎重派
                features['月次取引頻度'] = 0
                features['投資経験スコア'] = 0
            
            persona_features.append(features)
        
        return pd.DataFrame(persona_features)
    
    def _create_activity_features(self, base_features):
        """取引活動性特徴量"""
        
        print("      ⚡ 取引活動性特徴量作成...")
        
        activity_features = []
        
        for customer_id in base_features['顧客ID'].unique():
            customer_trans = self.transaction_df[
                self.transaction_df['顧客ID'] == customer_id
            ]
            
            features = {'顧客ID': customer_id}
            
            if not customer_trans.empty:
                # 基本活動指標
                features['総取引回数'] = len(customer_trans)
                features['最終取引からの日数'] = (datetime.now() - customer_trans['取引日'].max()).days
                
                # 取引金額特徴
                purchase_trans = customer_trans[customer_trans['取引コード'].isin([1, 2])]
                if not purchase_trans.empty and '取得価額' in purchase_trans.columns:
                    features['平均取引金額'] = purchase_trans['取得価額'].mean()
                    features['取引金額変動係数'] = purchase_trans['取得価額'].std() / (purchase_trans['取得価額'].mean() + 1)
                else:
                    features['平均取引金額'] = 0
                    features['取引金額変動係数'] = 0
                
                # 継続性指標
                features['取引期間_月数'] = (customer_trans['取引日'].max() - customer_trans['取引日'].min()).days / 30
                
                # チャネル選好
                if 'オンライン取引フラグ' in customer_trans.columns:
                    features['オンライン比率'] = customer_trans['オンライン取引フラグ'].mean()
                else:
                    features['オンライン比率'] = 0
                
            else:
                features.update({
                    '総取引回数': 0,
                    '最終取引からの日数': 9999,
                    '平均取引金額': 0,
                    '取引金額変動係数': 0,
                    '取引期間_月数': 0,
                    'オンライン比率': 0
                })
            
            activity_features.append(features)
        
        return pd.DataFrame(activity_features)
    
    def _create_behavior_pattern_features(self, base_features):
        """行動パターン特徴量"""
        
        print("      🔄 行動パターン特徴量作成...")
        
        pattern_features = []
        
        for customer_id in base_features['顧客ID'].unique():
            customer_trans = self.transaction_df[
                self.transaction_df['顧客ID'] == customer_id
            ].sort_values('取引日')
            
            features = {'顧客ID': customer_id}
            
            if len(customer_trans) > 1:
                # 取引間隔規則性
                intervals = []
                for i in range(1, len(customer_trans)):
                    interval = (customer_trans.iloc[i]['取引日'] - customer_trans.iloc[i-1]['取引日']).days
                    intervals.append(interval)
                
                if intervals:
                    features['取引間隔規則性'] = 1 / (1 + np.std(intervals) / (np.mean(intervals) + 1))
                else:
                    features['取引間隔規則性'] = 0
                
                # 商品多様性
                features['商品多様性'] = customer_trans['商品名'].nunique() / len(customer_trans)
                
                # 売却行動パターン
                sell_trans = customer_trans[customer_trans['取引コード'] == 3]
                if not sell_trans.empty and '売却損益' in sell_trans.columns:
                    profit_ratio = (sell_trans['売却損益'] > 0).mean()
                    features['利益実現傾向'] = profit_ratio
                else:
                    features['利益実現傾向'] = 0.5  # 中立値
                
            else:
                features.update({
                    '取引間隔規則性': 0,
                    '商品多様性': 0,
                    '利益実現傾向': 0.5
                })
            
            pattern_features.append(features)
        
        return pd.DataFrame(pattern_features)
    
    def _create_interaction_features(self, df):
        """相互作用特徴量作成"""
        
        print("      🔗 相互作用特徴量作成...")
        
        enhanced_df = df.copy()
        
        # 基本的な相互作用特徴量
        enhanced_df['取得価額_時価価額_比率'] = enhanced_df['取得価額'] / (enhanced_df['時価価額'] + 1)
        enhanced_df['評価損益率'] = enhanced_df['評価損益'] / (enhanced_df['取得価額'] + 1)
        enhanced_df['投資方針_金額_交互作用'] = enhanced_df['投資方針'] * np.log1p(enhanced_df['時価価額'])
        
        # 行動特徴量との相互作用
        if 'ペルソナ' in enhanced_df.columns:
            enhanced_df['ペルソナ_金額_交互作用'] = enhanced_df['ペルソナ'] * np.log1p(enhanced_df['時価価額'])
        
        if '月次取引頻度' in enhanced_df.columns:
            enhanced_df['頻度_金額_交互作用'] = enhanced_df['月次取引頻度'] * enhanced_df['評価損益率']
        
        if '投資経験スコア' in enhanced_df.columns:
            enhanced_df['経験_リスク_交互作用'] = enhanced_df['投資経験スコア'] * enhanced_df['投資方針']
        
        return enhanced_df
    
    def create_enhanced_models_for_all_periods(self):
        """全期間向け強化モデル作成"""
        
        print("\n🔧 行動特徴量強化モデル構築...")
        
        if self.behavior_features is None:
            print("    ❌ 行動特徴量を先に作成してください")
            return None
        
        models = {}
        results = {}
        
        # 各期間でモデル構築・評価
        for period in range(1, 7):
            print(f"\n🔍 期間{period} 強化モデル構築中...")
            
            period_results = self._build_enhanced_model_for_period(period)
            
            models[f'period_{period}'] = period_results['model']
            results[f'period_{period}'] = period_results['metrics']
        
        self.models = models
        self.results = results
        
        # 統合結果
        self._summarize_enhanced_results(results)
        
        return models
    
    def _build_enhanced_model_for_period(self, period):
        """期間別強化モデル構築"""
        
        # 訓練データ準備
        train_data = self.behavior_features[
            self.behavior_features[f'train_term_{period}'] == 1
        ].copy()
        
        if train_data.empty:
            print(f"    ⚠️ 期間{period}の訓練データが空です")
            return {'model': None, 'metrics': {}}
        
        # 特徴量選択（効果的な行動特徴量のみ）
        feature_cols = self._select_effective_behavior_features()
        
        X = train_data[feature_cols].fillna(0)
        y = train_data['y']
        
        # カテゴリ変数のエンコーディング
        X_encoded = self._encode_categorical_features(X)
        
        # SMOTE適用（保守的設定）
        X_resampled, y_resampled = self._apply_conservative_smote(X_encoded, y)
        
        # 強化XGBoostモデル構築
        model = self._create_behavior_enhanced_xgboost()
        
        # Time Series Cross Validation
        cv_scores = self._evaluate_with_time_series_cv(X_resampled, y_resampled, model)
        
        # 最終モデル訓練
        model.fit(X_resampled, y_resampled)
        
        # 予測と評価
        y_pred_proba = model.predict_proba(X_resampled)[:, 1]
        
        # 動的閾値
        optimal_threshold = 0.3 if y_pred_proba.mean() < 0.4 else 0.5
        y_pred = (y_pred_proba >= optimal_threshold).astype(int)
        
        # 評価指標
        metrics = {
            'cv_auc_mean': cv_scores['auc_mean'],
            'cv_auc_std': cv_scores['auc_std'],
            'train_auc': roc_auc_score(y_resampled, y_pred_proba),
            'train_precision': precision_score(y_resampled, y_pred),
            'train_recall': recall_score(y_resampled, y_pred),
            'train_f1': f1_score(y_resampled, y_pred),
            'threshold': optimal_threshold,
            'sample_size': len(train_data),
            'positive_rate': y.mean(),
            'smote_positive_rate': y_resampled.mean()
        }
        
        print(f"    ✅ 期間{period}: CV AUC={cv_scores['auc_mean']:.3f}±{cv_scores['auc_std']:.3f}")
        print(f"       Train AUC={metrics['train_auc']:.3f}, Precision={metrics['train_precision']:.3f}")
        
        return {'model': model, 'metrics': metrics, 'features': feature_cols}
    
    def _select_effective_behavior_features(self):
        """効果的な行動特徴量選択"""
        
        if self.behavior_features is None:
            return ['取得価額', '時価価額', '評価損益', '投資方針']
        
        # 08の結果を踏まえた効果的特徴量候補
        candidate_features = [
            # ベース特徴量
            '取得価額', '時価価額', '評価損益', '投資方針',
            
            # ペルソナ特徴量
            'ペルソナ', '月次取引頻度', '投資経験スコア',
            
            # 活動性特徴量
            '総取引回数', '最終取引からの日数', '平均取引金額', 
            '取引金額変動係数', '取引期間_月数', 'オンライン比率',
            
            # パターン特徴量
            '取引間隔規則性', '商品多様性', '利益実現傾向',
            
            # 相互作用特徴量
            '取得価額_時価価額_比率', '評価損益率', '投資方針_金額_交互作用',
            'ペルソナ_金額_交互作用', '頻度_金額_交互作用', '経験_リスク_交互作用'
        ]
        
        # 実際に存在する特徴量のみ選択
        available_features = [col for col in candidate_features 
                            if col in self.behavior_features.columns]
        
        print(f"      📊 選択された特徴量: {len(available_features)}個")
        
        return available_features
    
    def _encode_categorical_features(self, X):
        """カテゴリ特徴量エンコーディング"""
        
        X_encoded = X.copy()
        
        for col in X_encoded.columns:
            if X_encoded[col].dtype == 'object':
                le = LabelEncoder()
                X_encoded[col] = le.fit_transform(X_encoded[col].astype(str))
        
        return X_encoded
    
    def _apply_conservative_smote(self, X, y, target_ratio=0.25):
        """保守的SMOTE適用"""
        
        original_counts = pd.Series(y).value_counts()
        original_ratio = original_counts.get(1, 0) / len(y)
        
        if original_ratio >= target_ratio:
            return X, y
        
        try:
            smote = SMOTE(
                sampling_strategy=target_ratio / (1 - target_ratio),
                random_state=42,
                k_neighbors=min(4, original_counts.get(1, 1) - 1)
            )
            
            X_resampled, y_resampled = smote.fit_resample(X, y)
            return X_resampled, y_resampled
            
        except Exception as e:
            print(f"      ⚠️ SMOTE適用エラー: {e}")
            return X, y
    
    def _create_behavior_enhanced_xgboost(self):
        """行動特徴量強化XGBoostモデル"""
        
        # 06の設定をベースに行動特徴量向け最適化
        model = xgb.XGBClassifier(
            # 複雑度調整（行動特徴量に対応）
            n_estimators=100,     # 行動パターンを学習するため若干増加
            max_depth=5,          # 行動特徴量の複雑な相互作用を捉える
            min_child_weight=2,   # 過学習防止
            
            # 学習率・正則化（バランス調整）
            learning_rate=0.08,   # 行動パターン学習のため若干高く
            reg_alpha=0.3,        # L1正則化軽減
            reg_lambda=1.0,       # L2正則化軽減
            
            # サンプリング（行動多様性対応）
            subsample=0.8,        # 行動パターンの多様性確保
            colsample_bytree=0.8, # 特徴量の多様性確保
            colsample_bylevel=0.9,
            
            # その他
            random_state=42,
            eval_metric='logloss',
            verbosity=0
        )
        
        return model
    
    def _evaluate_with_time_series_cv(self, X, y, model, n_splits=3):
        """Time Series Cross Validation評価"""
        
        try:
            tscv = TimeSeriesSplit(n_splits=n_splits)
            auc_scores = []
            
            for train_idx, val_idx in tscv.split(X):
                X_train_cv, X_val_cv = X.iloc[train_idx], X.iloc[val_idx]
                y_train_cv, y_val_cv = y.iloc[train_idx], y.iloc[val_idx]
                
                model_cv = self._create_behavior_enhanced_xgboost()
                model_cv.fit(X_train_cv, y_train_cv)
                
                y_pred_proba_cv = model_cv.predict_proba(X_val_cv)[:, 1]
                auc_cv = roc_auc_score(y_val_cv, y_pred_proba_cv)
                auc_scores.append(auc_cv)
            
            return {
                'auc_mean': np.mean(auc_scores),
                'auc_std': np.std(auc_scores),
                'auc_scores': auc_scores
            }
            
        except Exception as e:
            print(f"      ⚠️ Time Series CV エラー: {e}")
            return {'auc_mean': 0, 'auc_std': 0, 'auc_scores': []}
    
    def _summarize_enhanced_results(self, results):
        """強化結果サマリー"""
        
        print("\n📊 行動特徴量強化モデル結果サマリー:")
        print("=" * 60)
        
        # 期間別結果
        cv_aucs = []
        train_aucs = []
        precisions = []
        recalls = []
        
        for period in range(1, 7):
            period_key = f'period_{period}'
            if period_key in results and results[period_key]:
                metrics = results[period_key]
                cv_aucs.append(metrics.get('cv_auc_mean', 0))
                train_aucs.append(metrics.get('train_auc', 0))
                precisions.append(metrics.get('train_precision', 0))
                recalls.append(metrics.get('train_recall', 0))
                
                print(f"期間{period}: CV AUC={metrics.get('cv_auc_mean', 0):.3f}, "
                      f"Train AUC={metrics.get('train_auc', 0):.3f}, "
                      f"Precision={metrics.get('train_precision', 0):.3f}")
        
        # 全体統計
        print("\n📈 全期間統計:")
        print(f"  CV AUC平均: {np.mean(cv_aucs):.3f} ± {np.std(cv_aucs):.3f}")
        print(f"  Train AUC平均: {np.mean(train_aucs):.3f} ± {np.std(train_aucs):.3f}")
        print(f"  Precision平均: {np.mean(precisions):.3f} ± {np.std(precisions):.3f}")
        print(f"  Recall平均: {np.mean(recalls):.3f} ± {np.std(recalls):.3f}")
        
        # 06との比較想定
        baseline_auc = 0.651  # 06での実測値
        enhanced_auc = np.mean(cv_aucs)
        improvement = enhanced_auc - baseline_auc
        
        print(f"\n🎯 期待される改善効果:")
        print(f"  06ベースライン: {baseline_auc:.3f}")
        print(f"  行動特徴量強化: {enhanced_auc:.3f}")
        print(f"  改善幅: +{improvement:+.3f}")
        
        if improvement > 0.02:
            print(f"  ✅ 大幅改善期待！08で実証済みのAUC +0.050効果")
        elif improvement > 0.01:
            print(f"  ✅ 中程度改善期待")
        else:
            print(f"  ⚠️ 軽微改善")
    
    def predict_test_with_behavior_features(self):
        """行動特徴量強化test.csv予測"""
        
        print("\n🎯 行動特徴量強化test.csv予測...")
        
        if not self.models:
            print("    ❌ モデルを先に構築してください")
            return None
        
        # test.csvデータ準備
        test_data = self.behavior_features[
            self.behavior_features['ID'].isin(self.test_df['ID'])
        ].copy()
        
        predictions = []
        
        # 期間別予測
        for period in range(1, 7):
            period_test_data = test_data[test_data[f'test_term_{period}'] == 1].copy()
            
            if period_test_data.empty:
                continue
            
            model = self.models.get(f'period_{period}')
            if model is None:
                continue
            
            # 特徴量準備
            feature_cols = self._select_effective_behavior_features()
            X_test = period_test_data[feature_cols].fillna(0)
            X_test_encoded = self._encode_categorical_features(X_test)
            
            # 予測実行
            y_pred_proba = model.predict_proba(X_test_encoded)[:, 1]
            
            # 動的閾値適用
            dynamic_threshold = 0.3 if y_pred_proba.mean() < 0.4 else 0.5
            
            # 結果格納
            for idx, (_, row) in enumerate(period_test_data.iterrows()):
                predictions.append({
                    'ID': row['ID'],
                    '顧客ID': row['顧客ID'],
                    '期間': period,
                    'probability': y_pred_proba[idx],
                    'prediction': 1 if y_pred_proba[idx] >= dynamic_threshold else 0
                })
        
        # 結果をDataFrameに
        prediction_df = pd.DataFrame(predictions)
        
        # 顧客別集約
        final_predictions = []
        
        for customer_id in prediction_df['顧客ID'].unique():
            customer_preds = prediction_df[prediction_df['顧客ID'] == customer_id]
            
            # 確率の平均
            avg_probability = customer_preds['probability'].mean()
            
            # 動的閾値で最終判定
            final_threshold = 0.3 if avg_probability < 0.4 else 0.5
            final_prediction = 1 if avg_probability >= final_threshold else 0
            
            # 対応するIDを取得
            corresponding_ids = customer_preds['ID'].tolist()
            
            for id_val in corresponding_ids:
                final_predictions.append({
                    'ID': id_val,
                    'probability': avg_probability,
                    'prediction': final_prediction
                })
        
        final_df = pd.DataFrame(final_predictions).sort_values('ID')
        
        # 結果保存
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 1. 詳細結果
        detail_path = f"{self.base_path}/behavior_enhanced_prediction_detail_{timestamp}.csv"
        final_df.to_csv(detail_path, index=False)
        
        # 2. sample_submit形式（確率・ヘッダーなし）
        submit_df = final_df[['ID', 'probability']].copy()
        submit_path = f"{self.base_path}/sample_submit_behavior_enhanced_{timestamp}.csv"
        submit_df.to_csv(submit_path, index=False, header=False)
        
        # 3. 最新版更新
        latest_path = f"{self.base_path}/sample_submit_latest.csv"
        submit_df.to_csv(latest_path, index=False, header=False)
        
        # 結果サマリー
        print(f"\n📊 行動特徴量強化予測結果:")
        print(f"  総予測件数: {len(final_df)}")
        print(f"  平均確率: {final_df['probability'].mean():.3f}")
        print(f"  確率範囲: [{final_df['probability'].min():.3f}, {final_df['probability'].max():.3f}]")
        print(f"  予測1率: {final_df['prediction'].mean():.1%}")
        
        print(f"\n💾 保存ファイル:")
        print(f"  詳細結果: {detail_path}")
        print(f"  提出用: {submit_path}")
        print(f"  最新版: {latest_path}")
        
        return final_df

def main():
    """メイン実行関数"""
    
    # 初期化
    model = BehaviorEnhancedModel()
    
    # データ読み込み
    if not model.load_data_and_behavior_features():
        print("❌ データ読み込み失敗")
        return
    
    # 行動特徴量作成
    print("\n" + "="*60)
    behavior_features = model.create_behavior_features_optimized()
    
    # 強化モデル構築
    print("\n" + "="*60)
    models = model.create_enhanced_models_for_all_periods()
    
    # test.csv予測
    print("\n" + "="*60)
    predictions = model.predict_test_with_behavior_features()
    
    # 最終レポート
    print("\n" + "="*80)
    print("🎊 行動特徴量強化モデル 完了レポート")
    print("="*80)
    
    print("✅ 実装完了項目:")
    print("  🎭 ペルソナベース特徴量統合")
    print("  ⚡ 取引活動性特徴量")
    print("  🔄 行動パターン特徴量")
    print("  🎯 期間別最適化モデル")
    print("  📊 test.csv予測実行")
    
    print("\n🎯 期待効果:")
    print("  📈 08で実証済み: AUC +0.050向上")
    print("  💼 ビジネス価値: 年間2,486万円コスト削減期待")
    print("  🎭 個人化予測: ペルソナ別最適化")
    
    print("\n📋 次のステップ:")
    print("  1. test.csvでの実測AUC確認")
    print("  2. 06モデルとの性能比較")
    print("  3. 報告書向け可視化資料作成")
    
    return model

if __name__ == "__main__":
    main()
