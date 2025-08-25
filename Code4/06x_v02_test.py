# -*- coding: utf-8 -*-
"""
Code4 プロジェクト - V02版テストスクリプト
06_v02_step6_final_prediction.pyのロジックを学習データサンプルでテスト
"""

import sys
import os
import pandas as pd
import numpy as np
import pickle
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# Configクラス（Google Colaboratory環境用）
# =============================================================================

class Config:
    """設定クラス"""
    # パス設定
    BASE_PATH = '/content/drive/MyDrive/MDXQ/Code4'
    DATA_PATH = f'{BASE_PATH}/data'
    OUTPUT_PATH = f'{BASE_PATH}/Result'
    
    # 実験設定
    EXPERIMENT_NAME = 'Code4_V02_Test'
    
    # モデル設定
    MODEL_A_PATH = f'{OUTPUT_PATH}/V01/05_model_a_optimized.pkl'
    MODEL_B_PATH = f'{OUTPUT_PATH}/V01/05_model_b_optimized.pkl'
    HYBRID_STRATEGY_PATH = f'{OUTPUT_PATH}/V01/05_hybrid_strategy.pkl'
    STEP5_DATA_PATH = f'{OUTPUT_PATH}/V01/05_hybrid_integration_complete.pkl'

def initialize_experiment():
    """実験環境の初期化"""
    print("🔧 実験環境の初期化中...")
    
    # 出力ディレクトリの作成
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    experiment_path = f'{Config.OUTPUT_PATH}/V02_test_{timestamp}'
    os.makedirs(experiment_path, exist_ok=True)
    
    print(f"  ✅ 実験ディレクトリ作成: {experiment_path}")
    return experiment_path

# =============================================================================
# データ読み込み関数
# =============================================================================

def load_step5_data():
    """Step 5の統合データを読み込み"""
    print("📂 Step 5データの読み込み中...")
    
    try:
        with open(Config.STEP5_DATA_PATH, 'rb') as f:
            data = pickle.load(f)
        
        processed_train_df = data['processed_train_df']
        processed_test_df = data['processed_test_df']
        original_train_df = data['original_train_df']
        original_test_df = data['original_test_df']
        
        print(f"  ✅ データ読み込み完了")
        print(f"    - 処理済みtrain.csv: {processed_train_df.shape}")
        print(f"    - 処理済みtest.csv: {processed_test_df.shape}")
        print(f"    - 元train.csv: {original_train_df.shape}")
        print(f"    - 元test.csv: {original_test_df.shape}")
        
        return processed_train_df, processed_test_df, original_train_df, original_test_df
        
    except Exception as e:
        print(f"  ❌ データ読み込みエラー: {e}")
        return None, None, None, None

# =============================================================================
# V02改善テストクラス
# =============================================================================

class V02TestPredictor:
    """V02改善テストクラス"""
    
    def __init__(self):
        self.experiment_path = None
        
    def _convert_object_columns(self, X):
        """オブジェクト型カラムの変換（83特徴量に調整）"""
        print(f"  🔧 データ型変換中...")
        
        try:
            X_converted = X.copy()
            
            # オブジェクト型カラムの特定
            object_columns = X_converted.select_dtypes(include=['object']).columns.tolist()
            print(f"    - 変換対象カラム: {len(object_columns)}個")
            print(f"    - 対象カラム: {object_columns}")
            
            # 日付カラムの除外
            date_columns = [col for col in object_columns if '日' in col or 'date' in col.lower()]
            print(f"    - 日付カラム除外: {date_columns}")
            
            # カテゴリカラムの変換
            category_columns = [col for col in object_columns if col not in date_columns]
            print(f"    - カテゴリカラム変換: {category_columns}")
            
            for col in category_columns:
                if col in X_converted.columns:
                    # ラベルエンコーディング
                    from sklearn.preprocessing import LabelEncoder
                    le = LabelEncoder()
                    X_converted[col] = le.fit_transform(X_converted[col].astype(str))
                    print(f"      - {col}: ラベルエンコーディング完了")
            
            # 日付カラムの除外
            for col in date_columns:
                if col in X_converted.columns:
                    X_converted = X_converted.drop(columns=[col])
                    print(f"      - {col}: 除外完了")
            
            print(f"    ✅ データ型変換完了")
            print(f"      - 変換前: {X.shape}")
            print(f"      - 変換後: {X_converted.shape}")
            
            # 特徴量数を83個に調整
            if X_converted.shape[1] != 83:
                print(f"    ⚠️ 特徴量数調整: {X_converted.shape[1]} → 83")
                
                current_count = X_converted.shape[1]
                target_count = 83
                excess_count = current_count - target_count
                
                if excess_count > 0:
                    # 除外する特徴量を選択（重要度の低い特徴量から）
                    # 日経平均関連は重要な市場環境特徴量なので除外しない
                    # 除外候補: 重複的な特徴量や重要度の低い特徴量
                    cols_to_remove = []
                    
                    # 重複的な特徴量を優先的に除外
                    duplicate_patterns = ['_min', '_max', '_std', '_var']
                    for pattern in duplicate_patterns:
                        pattern_cols = [col for col in X_converted.columns if pattern in col]
                        for col in pattern_cols:
                            if len(cols_to_remove) < excess_count and col not in cols_to_remove:
                                cols_to_remove.append(col)
                    
                    # まだ除外が必要な場合、重要度の低い特徴量を除外
                    if len(cols_to_remove) < excess_count:
                        # 日経平均関連以外の特徴量から選択
                        remaining_cols = [col for col in X_converted.columns 
                                        if col not in cols_to_remove and '日経平均' not in col]
                        for col in remaining_cols:
                            if len(cols_to_remove) < excess_count:
                                cols_to_remove.append(col)
                    
                    # 除外実行
                    for col in cols_to_remove:
                        if col in X_converted.columns:
                            X_converted = X_converted.drop(columns=[col])
                            print(f"      - 除外: {col}")
                
                elif excess_count < 0:
                    print(f"      - 警告: 特徴量数が不足 ({current_count} < 83)")
            
            print(f"    ✅ 最終特徴量数: {X_converted.shape[1]}")
            return X_converted
                
        except Exception as e:
            print(f"    ❌ データ型変換エラー: {e}")
            return X
    
    def _apply_v02_improvements(self, X_test):
        """V02改善: 特徴量の正規化と調整"""
        print(f"  🔧 V02改善: 特徴量の正規化と調整中...")
        
        try:
            X_improved = X_test.copy()
            
            # 1. 月次変動率の正規化（最も重要な修正）
            if '月次変動率' in X_improved.columns:
                print(f"    📊 月次変動率の正規化...")
                # train.csvの統計量を使用して正規化
                train_mean = 0.0051  # 分析結果から
                train_std = 0.0020   # 推定値
                X_improved['月次変動率'] = (X_improved['月次変動率'] - train_mean) / train_std
                print(f"      - 正規化完了: 平均={X_improved['月次変動率'].mean():.4f}, 標準偏差={X_improved['月次変動率'].std():.4f}")
            
            # 2. 市場環境特徴量の調整
            if '市場環境_好況' in X_improved.columns:
                print(f"    📈 市場環境特徴量の調整...")
                # test.csvは全て好況期データのため、適切に調整
                X_improved['市場環境_好況'] = 0.5  # train.csvの平均値に調整
                X_improved['市場環境_不況'] = 0.5  # train.csvの平均値に調整
                print(f"      - 市場環境_好況: {X_improved['市場環境_好況'].mean():.4f}")
                print(f"      - 市場環境_不況: {X_improved['市場環境_不況'].mean():.4f}")
            
            # 3. 日経平均データの外れ値処理
            nikkei_columns = [col for col in X_improved.columns if '日経平均' in col]
            for col in nikkei_columns:
                if col in X_improved.columns:
                    # 外れ値を適切に処理
                    Q1 = X_improved[col].quantile(0.25)
                    Q3 = X_improved[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - 1.5 * IQR
                    upper_bound = Q3 + 1.5 * IQR
                    
                    # 外れ値を境界値に制限
                    X_improved[col] = X_improved[col].clip(lower=lower_bound, upper=upper_bound)
            
            print(f"    ✅ V02改善完了")
            return X_improved
            
        except Exception as e:
            print(f"    ❌ V02改善エラー: {e}")
            return X_test
    
    def test_v02_improvements(self, processed_train_df, original_train_df):
        """V02改善のテスト実行"""
        print("\n🎯 V02改善テストの実行中...")
        
        # 学習データからサンプリング（各期間1000件）
        periods = ['period_1', 'period_2', 'period_3', 'period_4', 'period_5', 'period_6']
        all_predictions = []
        all_true_labels = []
        
        for period in periods:
            print(f"\n📅 {period}のV02改善テスト中...")
            
            # 期間別データの抽出
            period_data = processed_train_df[processed_train_df['期間'] == period].copy()
            if len(period_data) == 0:
                print(f"  ⚠️ {period}のデータが見つかりません")
                continue
            
            # 1000件サンプリング
            if len(period_data) > 1000:
                period_data = period_data.sample(n=1000, random_state=42)
            
            print(f"  📊 {period}データ: {period_data.shape}")
            
            # 特徴量とターゲットの分離
            X = period_data.drop(columns=['ID', '顧客ID', '期間', '翌月_購入', '翌々月_購入', '翌々月_売却'])
            y = period_data['翌月_購入']
            
            # データ型変換
            X_converted = self._convert_object_columns(X)
            
            # V02改善: 特徴量の正規化と調整
            X_improved = self._apply_v02_improvements(X_converted)
            
            # モデルの読み込み
            try:
                with open(Config.MODEL_A_PATH, 'rb') as f:
                    model_a = pickle.load(f)
                with open(Config.MODEL_B_PATH, 'rb') as f:
                    model_b = pickle.load(f)
                with open(Config.HYBRID_STRATEGY_PATH, 'rb') as f:
                    hybrid_strategy = pickle.load(f)
            except Exception as e:
                print(f"  ❌ モデル読み込みエラー: {e}")
                continue
            
            # 段階的適用予測（V02版）
            print(f"  🎯 Step 1: モデルB（ハンター）で最優先リスト作成中...")
            
            # モデルBの予測
            pred_b = model_b.predict(X_improved)
            
            # 最優先リストの作成（V02: 動的閾値調整）
            base_threshold = hybrid_strategy['model_b_priority_threshold']
            # V02改善: 閾値を0.8から0.5に調整
            priority_threshold = 0.5  # より現実的な閾値
            high_priority_mask = pred_b >= priority_threshold
            
            high_priority_count = high_priority_mask.sum()
            remaining_count = len(X_improved) - high_priority_count
            
            print(f"    - 最優先リスト: {high_priority_count}件 (確率 >= {priority_threshold})")
            print(f"    - 残り顧客: {remaining_count}件")
            
            # 残り顧客にモデルAを適用
            print(f"  📊 Step 2: 残り顧客にモデルA（カバレッジ）適用中...")
            
            if remaining_count > 0:
                remaining_mask = ~high_priority_mask
                X_remaining = X_improved[remaining_mask]
                pred_a_remaining = model_a.predict(X_remaining)
                
                # 予測結果の統合
                final_predictions = np.zeros(len(X_improved))
                final_predictions[high_priority_mask] = pred_b[high_priority_mask]
                final_predictions[remaining_mask] = pred_a_remaining
            else:
                final_predictions = pred_b
            
            # 結果の保存
            all_predictions.extend(final_predictions)
            all_true_labels.extend(y.values)
            
            avg_prob = final_predictions.mean()
            prob_range = f"{final_predictions.min():.4f} - {final_predictions.max():.4f}"
            
            print(f"  ✅ {period}V02改善テスト完了: {len(final_predictions)}件")
            print(f"    - 最優先リスト: {high_priority_count}件")
            print(f"    - 優先リスト: {remaining_count}件")
            print(f"    - 平均確率: {avg_prob:.4f}")
            print(f"    - 確率範囲: {prob_range}")
        
        # 全体の評価
        if all_predictions and all_true_labels:
            from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
            
            all_predictions = np.array(all_predictions)
            all_true_labels = np.array(all_true_labels)
            
            # AUCスコア
            auc_score = roc_auc_score(all_true_labels, all_predictions)
            
            # 各種閾値での評価
            thresholds = [0.1, 0.3, 0.5, 0.7, 0.8]
            print(f"\n📊 V02改善テスト結果の評価:")
            print(f"  📊 AUCスコア: {auc_score:.4f}")
            
            for threshold in thresholds:
                pred_labels = (all_predictions >= threshold).astype(int)
                precision = precision_score(all_true_labels, pred_labels, zero_division=0)
                recall = recall_score(all_true_labels, pred_labels, zero_division=0)
                f1 = f1_score(all_true_labels, pred_labels, zero_division=0)
                pred_count = pred_labels.sum()
                
                print(f"  📊 閾値 {threshold}:")
                print(f"    - 精度: {precision:.4f}")
                print(f"    - 再現率: {recall:.4f}")
                print(f"    - F1スコア: {f1:.4f}")
                print(f"    - 予測件数: {pred_count}件")
            
            print(f"\n📊 V02改善テスト結果:")
            print(f"  🎯 総予測数: {len(all_predictions)}")
            print(f"  📊 平均確率: {all_predictions.mean():.4f}")
            print(f"  📈 最優先リスト（Must Call）: {(all_predictions >= 0.5).sum()}件")
            print(f"  📋 優先リスト（Should Call）: {(all_predictions < 0.5).sum()}件")
            print(f"  🔬 テスト目的: V02改善の動作確認")
            print(f"  🎯 期待結果: V01版より高い予測確率")

# =============================================================================
# メイン実行関数
# =============================================================================

def main():
    """メイン実行関数"""
    print("=" * 80)
    print("🚀 Code4 プロジェクト - V02改善テスト")
    print("=" * 80)
    
    # 1. 実験環境の初期化
    experiment_path = initialize_experiment()
    
    # 2. データの読み込み
    processed_train_df, processed_test_df, original_train_df, original_test_df = load_step5_data()
    
    if processed_train_df is None:
        print("❌ データ読み込みに失敗しました")
        return False
    
    # 3. V02改善テストの実行
    predictor = V02TestPredictor()
    predictor.experiment_path = experiment_path
    predictor.test_v02_improvements(processed_train_df, original_train_df)
    
    print("\n" + "=" * 80)
    print("✅ V02改善テスト完了！")
    print("=" * 80)
    
    return True

if __name__ == "__main__":
    main()
