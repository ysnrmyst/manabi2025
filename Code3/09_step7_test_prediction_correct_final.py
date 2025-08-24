#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 7: test.csv予測実行（正しい期間分割版）
段階的実行フレームワーク - Step 7
"""

import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import japanize_matplotlib
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# 日本語表示設定
plt.rcParams['font.family'] = ['DejaVu Sans', 'Hiragino Sans', 'Yu Gothic', 'Meiryo', 'Takao', 'IPAexGothic', 'IPAPGothic', 'VL PGothic', 'Noto Sans CJK JP']
plt.rcParams['axes.unicode_minus'] = False

class Step7TestPredictionCorrectFinal:
    """Step 7: test.csv予測実行クラス（正しい期間分割版）"""
    
    def __init__(self):
        self.base_path = "/content/drive/MyDrive/MDXQ"
        self.temp_path = "/content/drive/MyDrive/MDXQ/temp"
        self.enhanced_features = None
        self.selected_features = None
        self.model_a_results = {}
        self.model_b_results = {}
        self.hybrid_results = {}
        self.sales_strategy = {}
        self.high_confidence_threshold = 0.8
        self.adjusted_threshold = 0.85
        
        print("=================================================================================")
        print("📊 Step 7: test.csv予測実行（正しい期間分割版）")
        print("=================================================================================")
        print(f"🏠 ベースパス: {self.base_path}")
        print(f"📁 一時保存パス: {self.temp_path}")
        print("🎯 目標: test.csvを期間別に6分割して正しく予測実行（積み上げ処理含む）")
    
    def check_previous_steps(self):
        """前のステップの確認"""
        
        print("\n🔍 前のステップ確認中...")
        
        step6_file = os.path.join(self.temp_path, "06_final_prediction_results.pkl")
        
        if not os.path.exists(step6_file):
            print(f"    ❌ Step 6データが見つかりません: {step6_file}")
            print("    🔄 Step 6を先に実行してください")
            return False
        
        print(f"    ✅ Step 6データを発見: {step6_file}")
        return True
    
    def load_step6_data(self):
        """Step 6データの読み込み"""
        
        print("\n📂 Step 6データ読み込み中...")
        
        try:
            step6_file = os.path.join(self.temp_path, "06_final_prediction_results.pkl")
            print(f"    📁 ファイルパス: {step6_file}")
            
            with open(step6_file, 'rb') as f:
                step6_data = pickle.load(f)
            
            print(f"    ✅ pickle読み込み完了")
            
            # データの存在確認
            required_keys = ['model_a_results', 'model_b_results', 'hybrid_results', 'enhanced_features', 'selected_features']
            for key in required_keys:
                if key in step6_data:
                    print(f"    ✅ {key}: 存在確認")
                else:
                    print(f"    ❌ {key}: 見つかりません")
                    return False
            
            self.model_a_results = step6_data['model_a_results']
            self.model_b_results = step6_data['model_b_results']
            self.hybrid_results = step6_data['hybrid_results']
            self.enhanced_features = step6_data['enhanced_features']
            self.selected_features = step6_data['selected_features']
            self.high_confidence_threshold = step6_data.get('high_confidence_threshold', 0.8)
            self.adjusted_threshold = step6_data.get('adjusted_threshold', 0.85)
            
            print(f"    ✅ Step 6データ読み込み完了")
            print(f"    📊 読み込み内容:")
            print(f"      - モデルA: {len(self.model_a_results)}期間")
            print(f"      - モデルB: {len(self.model_b_results)}期間")
            print(f"      - ハイブリッド戦略: {len(self.hybrid_results)}期間")
            print(f"      - 選択特徴量数: {len(self.selected_features)}")
            print(f"      - バージョン: {step6_data.get('version', 'unknown')}")
            
            return True
            
        except Exception as e:
            print(f"    ❌ データ読み込みエラー: {e}")
            print(f"    🔍 エラー詳細: {type(e).__name__}")
            import traceback
            print(f"    📋 トレースバック: {traceback.format_exc()}")
            return False
    
    def check_existing_step7(self):
        """既存Step 7結果の確認"""
        
        print("\n🔍 既存Step 7結果確認中...")
        
        step7_file = os.path.join(self.temp_path, "07_test_prediction_results_correct_final.pkl")
        
        if os.path.exists(step7_file):
            print(f"    📂 既存のStep 7データを発見: {step7_file}")
            print(f"    🔄 既存データを削除して再実行します")
            try:
                os.remove(step7_file)
                print(f"    ✅ 既存データを削除しました")
                return False
            except:
                print(f"    ⚠️ 既存データの削除に失敗しました")
                return True
        else:
            print(f"    ⚠️ 既存のStep 7データが見つかりません")
            return False
    
    def load_test_csv(self):
        """test.csvの読み込み"""
        
        print("\n📊 test.csv読み込み中...")
        
        try:
            test_file = os.path.join(self.base_path, "test.csv")
            print(f"    📁 ファイルパス: {test_file}")
            
            if not os.path.exists(test_file):
                print(f"    ❌ test.csvが見つかりません: {test_file}")
                return None
            
            test_df = pd.read_csv(test_file)
            print(f"    ✅ test.csv読み込み完了: {test_df.shape}")
            print(f"    📊 基本統計:")
            print(f"      - 行数: {test_df.shape[0]}")
            print(f"      - 列数: {test_df.shape[1]}")
            print(f"      - 欠損値: {test_df.isnull().sum().sum()}")
            print(f"    📊 列名確認:")
            print(f"      - 列名: {test_df.columns.tolist()}")
            print(f"    📊 IDと顧客ID確認:")
            if 'ID' in test_df.columns:
                print(f"      - ID範囲: {test_df['ID'].min()} - {test_df['ID'].max()}")
                print(f"      - IDサンプル: {test_df['ID'].head().tolist()}")
            if '顧客ID' in test_df.columns:
                print(f"      - 顧客ID範囲: {test_df['顧客ID'].min()} - {test_df['顧客ID'].max()}")
                print(f"      - 顧客IDサンプル: {test_df['顧客ID'].head().tolist()}")
            
            return test_df
            
        except Exception as e:
            print(f"    ❌ test.csv読み込みエラー: {e}")
            import traceback
            print(f"    📋 トレースバック: {traceback.format_exc()}")
            return None
    
    def split_test_by_periods(self, test_df):
        """test.csvを期間別に6分割"""
        
        print("\n🔧 test.csv期間別分割中...")
        
        try:
            # 期間別フラグの確認
            period_columns = [f'test_term_{i}' for i in range(1, 7)]
            available_periods = [col for col in period_columns if col in test_df.columns]
            
            print(f"    📊 期間別フラグ状況:")
            print(f"      - 利用可能な期間フラグ: {len(available_periods)}")
            print(f"      - 期間フラグ: {available_periods}")
            
            if len(available_periods) == 0:
                print(f"    ⚠️ 期間別フラグが見つかりません。均等分割を使用します。")
                # 均等分割
                total_rows = len(test_df)
                rows_per_period = total_rows // 6
                
                test_periods = {}
                for period in range(1, 7):
                    start_idx = (period - 1) * rows_per_period
                    end_idx = period * rows_per_period if period < 6 else total_rows
                    test_periods[f'period_{period}'] = test_df.iloc[start_idx:end_idx].copy()
                    print(f"      ✅ 期間{period}: {len(test_periods[f'period_{period}'])}行")
                    if len(test_periods[f'period_{period}']) > 0:
                        print(f"        - ID範囲: {test_periods[f'period_{period}']['ID'].min()} - {test_periods[f'period_{period}']['ID'].max()}")
                
                return test_periods
            else:
                # 期間別フラグによる分割
                test_periods = {}
                for period in range(1, 7):
                    period_col = f'test_term_{period}'
                    if period_col in test_df.columns:
                        period_mask = test_df[period_col] == 1
                        test_periods[f'period_{period}'] = test_df[period_mask].copy()
                        print(f"      ✅ 期間{period}: {len(test_periods[f'period_{period}'])}行")
                        if len(test_periods[f'period_{period}']) > 0:
                            print(f"        - ID範囲: {test_periods[f'period_{period}']['ID'].min()} - {test_periods[f'period_{period}']['ID'].max()}")
                    else:
                        print(f"      ⚠️ 期間{period}のフラグが見つかりません")
                        test_periods[f'period_{period}'] = pd.DataFrame()
                
                return test_periods
            
        except Exception as e:
            print(f"    ❌ 期間分割エラー: {e}")
            import traceback
            print(f"    📋 トレースバック: {traceback.format_exc()}")
            return None
    
    def construct_features_for_period(self, test_period_df, period):
        """特定期間のtest.csvから特徴量を構築"""
        
        print(f"\n🔧 期間{period}特徴量構築中...")
        
        try:
            # 基本データのコピー
            test_features = test_period_df.copy()
            
            # IDと顧客IDの確認
            if 'ID' not in test_period_df.columns:
                print(f"    ❌ 期間{period}にID列が見つかりません")
                return None, None, None
            
            if '顧客ID' not in test_period_df.columns:
                print(f"    ❌ 期間{period}に顧客ID列が見つかりません")
                return None, None, None
            
            # IDと顧客IDを保存
            id_values = test_period_df['ID'].tolist()
            customer_id_values = test_period_df['顧客ID'].tolist()
            
            print(f"    📊 IDと顧客ID確認:")
            print(f"      - ID範囲: {min(id_values)} - {max(id_values)}")
            print(f"      - 顧客ID範囲: {min(customer_id_values)} - {max(customer_id_values)}")
            print(f"      - IDサンプル: {id_values[:5]}")  # 最初の5個のIDを表示
            print(f"      - 顧客IDサンプル: {customer_id_values[:5]}")  # 最初の5個の顧客IDを表示
            
            # 数値列の特定（IDと顧客IDを除く）
            numeric_columns = test_period_df.select_dtypes(include=[np.number]).columns.tolist()
            numeric_columns = [col for col in numeric_columns if col not in ['ID', '顧客ID']]
            print(f"    📊 数値列数: {len(numeric_columns)}")
            
            # 構築された特徴量の記録
            constructed_features = []
            
            # 1. 対数変換特徴量
            for col in numeric_columns:
                if col in test_period_df.columns and test_period_df[col].min() > 0:
                    log_col = f"{col}_log"
                    if log_col in self.selected_features:
                        test_features[log_col] = np.log(test_period_df[col] + 1)
                        constructed_features.append(log_col)
            
            # 1.5. 対数変換特徴量（直接指定）
            if '取得価額_log' in self.selected_features and '取得価額' in test_period_df.columns:
                test_features['取得価額_log'] = np.log(test_period_df['取得価額'] + 1)
                if '取得価額_log' not in constructed_features:
                    constructed_features.append('取得価額_log')
            
            if '時価価額_log' in self.selected_features and '時価価額' in test_period_df.columns:
                test_features['時価価額_log'] = np.log(test_period_df['時価価額'] + 1)
                if '時価価額_log' not in constructed_features:
                    constructed_features.append('時価価額_log')
            
            # 2. 平方根変換特徴量
            for col in numeric_columns:
                if col in test_period_df.columns and test_period_df[col].min() >= 0:
                    sqrt_col = f"{col}_sqrt"
                    if sqrt_col in self.selected_features:
                        test_features[sqrt_col] = np.sqrt(test_period_df[col] + 1)
                        constructed_features.append(sqrt_col)
            
            # 3. 高額フラグ特徴量
            for col in numeric_columns:
                if col in test_period_df.columns:
                    high_col = f"{col}_高額"
                    if high_col in self.selected_features:
                        threshold = test_period_df[col].quantile(0.9)
                        test_features[high_col] = (test_period_df[col] >= threshold).astype(int)
                        constructed_features.append(high_col)
            
            # 4. 収益関連特徴量
            profit_columns = [col for col in numeric_columns if '損益' in col or '収益' in col or '利益' in col]
            for col in profit_columns:
                if col in test_period_df.columns:
                    # 高収益フラグ
                    high_profit_col = f"{col}_高収益"
                    if high_profit_col in self.selected_features:
                        threshold = test_period_df[col].quantile(0.8)
                        test_features[high_profit_col] = (test_period_df[col] >= threshold).astype(int)
                        constructed_features.append(high_profit_col)
                    
                    # 好収益フラグ
                    good_profit_col = f"{col}_好収益"
                    if good_profit_col in self.selected_features:
                        threshold = test_period_df[col].quantile(0.6)
                        test_features[good_profit_col] = (test_period_df[col] >= threshold).astype(int)
                        constructed_features.append(good_profit_col)
            
            # 5. 市場関連特徴量
            market_features = ['市場アウトパフォーム', '市場アウトパフォーム_高', '市場アウトパフォーム_中']
            for feature in market_features:
                if feature in self.selected_features:
                    if feature == '市場アウトパフォーム':
                        market_avg = test_period_df['評価損益'].mean() if '評価損益' in test_period_df.columns else 0
                        test_features[feature] = (test_period_df['評価損益'] > market_avg).astype(int)
                        constructed_features.append(feature)
                    elif feature == '市場アウトパフォーム_高':
                        market_avg = test_period_df['評価損益'].mean() if '評価損益' in test_period_df.columns else 0
                        threshold = market_avg + test_period_df['評価損益'].std() if '評価損益' in test_period_df.columns else market_avg + 0.1
                        test_features[feature] = (test_period_df['評価損益'] > threshold).astype(int)
                        constructed_features.append(feature)
                    elif feature == '市場アウトパフォーム_中':
                        market_avg = test_period_df['評価損益'].mean() if '評価損益' in test_period_df.columns else 0
                        threshold = market_avg + test_period_df['評価損益'].std() * 0.5 if '評価損益' in test_period_df.columns else market_avg + 0.05
                        test_features[feature] = (test_period_df['評価損益'] > threshold).astype(int)
                        constructed_features.append(feature)
            
            # 6. 損益率関連特徴量
            if '評価損益' in test_period_df.columns and '取得価額' in test_period_df.columns:
                test_features['損益率'] = test_period_df['評価損益'] / (test_period_df['取得価額'] + 1e-8)
                
                if '損益率_vs_市場' in self.selected_features:
                    market_avg_return = test_features['損益率'].mean()
                    test_features['損益率_vs_市場'] = test_features['損益率'] - market_avg_return
                    constructed_features.append('損益率_vs_市場')
                
                if '損益率_高収益' in self.selected_features:
                    threshold = test_features['損益率'].quantile(0.8)
                    test_features['損益率_高収益'] = (test_features['損益率'] >= threshold).astype(int)
                    constructed_features.append('損益率_高収益')
                
                if '損益率_好収益' in self.selected_features:
                    threshold = test_features['損益率'].quantile(0.6)
                    test_features['損益率_好収益'] = (test_features['損益率'] >= threshold).astype(int)
                    constructed_features.append('損益率_好収益')
            
            # 7. 相互作用特徴量
            basic_features = ['取得価額', '時価価額', '評価損益']
            available_basic = [f for f in basic_features if f in test_period_df.columns]
            
            if len(available_basic) >= 2:
                for i, col1 in enumerate(available_basic):
                    for col2 in available_basic[i+1:]:
                        interaction_col = f"{col1}_x_{col2}"
                        if interaction_col in self.selected_features:
                            test_features[interaction_col] = test_period_df[col1] * test_period_df[col2]
                            constructed_features.append(interaction_col)
            
            # 8. 比率特徴量
            for col in numeric_columns:
                if col in test_period_df.columns:
                    ratio_col = f"{col}_ratio"
                    if ratio_col in self.selected_features:
                        total = test_period_df[col].sum()
                        if total > 0:
                            test_features[ratio_col] = test_period_df[col] / total
                            constructed_features.append(ratio_col)
            
            # 9. 高収益・好収益（単独）
            if '高収益' in self.selected_features:
                if '評価損益' in test_period_df.columns:
                    threshold = test_period_df['評価損益'].quantile(0.8)
                    test_features['高収益'] = (test_period_df['評価損益'] >= threshold).astype(int)
                    constructed_features.append('高収益')
            
            if '好収益' in self.selected_features:
                if '評価損益' in test_period_df.columns:
                    threshold = test_period_df['評価損益'].quantile(0.6)
                    test_features['好収益'] = (test_period_df['評価損益'] >= threshold).astype(int)
                    constructed_features.append('好収益')
            
            # 10. 投資方針関連特徴量
            if '投資方針' in test_period_df.columns:
                unique_policies = test_period_df['投資方針'].unique()
                for policy in unique_policies:
                    policy_col = f"投資方針_{policy}"
                    if policy_col in self.selected_features:
                        test_features[policy_col] = (test_period_df['投資方針'] == policy).astype(int)
                        constructed_features.append(policy_col)
            
            # 11. 資産規模関連特徴量
            if '資産規模_大' in self.selected_features and '取得価額' in test_period_df.columns:
                threshold = test_period_df['取得価額'].quantile(0.8)
                test_features['資産規模_大'] = (test_period_df['取得価額'] >= threshold).astype(int)
                constructed_features.append('資産規模_大')
            
            if '資産規模_小' in self.selected_features and '取得価額' in test_period_df.columns:
                threshold = test_period_df['取得価額'].quantile(0.2)
                test_features['資産規模_小'] = (test_period_df['取得価額'] <= threshold).astype(int)
                constructed_features.append('資産規模_小')
            
            # 12. 資産収益関連特徴量
            if '大資産_高収益' in self.selected_features and '取得価額' in test_period_df.columns and '評価損益' in test_period_df.columns:
                asset_threshold = test_period_df['取得価額'].quantile(0.8)
                profit_threshold = test_period_df['評価損益'].quantile(0.8)
                test_features['大資産_高収益'] = ((test_period_df['取得価額'] >= asset_threshold) & 
                                               (test_period_df['評価損益'] >= profit_threshold)).astype(int)
                constructed_features.append('大資産_高収益')
            
            if '小資産_高収益' in self.selected_features and '取得価額' in test_period_df.columns and '評価損益' in test_period_df.columns:
                asset_threshold = test_period_df['取得価額'].quantile(0.2)
                profit_threshold = test_period_df['評価損益'].quantile(0.8)
                test_features['小資産_高収益'] = ((test_period_df['取得価額'] <= asset_threshold) & 
                                               (test_period_df['評価損益'] >= profit_threshold)).astype(int)
                constructed_features.append('小資産_高収益')
            
            # 13. 資産成長関連特徴量
            if '資産成長率' in self.selected_features and '取得価額' in test_period_df.columns and '時価価額' in test_period_df.columns:
                test_features['資産成長率'] = (test_period_df['時価価額'] - test_period_df['取得価額']) / (test_period_df['取得価額'] + 1e-8)
                constructed_features.append('資産成長率')
            
            if '資産成長_勢い' in self.selected_features and '取得価額' in test_period_df.columns and '時価価額' in test_period_df.columns:
                growth_rate = (test_period_df['時価価額'] - test_period_df['取得価額']) / (test_period_df['取得価額'] + 1e-8)
                threshold = growth_rate.quantile(0.7)
                test_features['資産成長_勢い'] = (growth_rate >= threshold).astype(int)
                constructed_features.append('資産成長_勢い')
            
            # 14. 総合スコア関連特徴量
            if '総合_勢い_スコア' in self.selected_features:
                # 複数の指標を組み合わせた総合スコア
                score = 0
                if '取得価額' in test_period_df.columns and '時価価額' in test_period_df.columns:
                    growth_score = ((test_period_df['時価価額'] - test_period_df['取得価額']) / (test_period_df['取得価額'] + 1e-8)).clip(-1, 1)
                    score += growth_score
                if '評価損益' in test_period_df.columns:
                    profit_score = (test_period_df['評価損益'] / (test_period_df['評価損益'].abs().max() + 1e-8)).clip(-1, 1)
                    score += profit_score
                test_features['総合_勢い_スコア'] = score
                constructed_features.append('総合_勢い_スコア')
            
            if '中小規模_勢い' in self.selected_features and '取得価額' in test_period_df.columns:
                # 中小規模顧客の勢いスコア
                asset_threshold = test_period_df['取得価額'].quantile(0.8)
                small_medium_mask = test_period_df['取得価額'] < asset_threshold
                if small_medium_mask.sum() > 0:
                    small_medium_growth = ((test_period_df.loc[small_medium_mask, '時価価額'] - 
                                          test_period_df.loc[small_medium_mask, '取得価額']) / 
                                         (test_period_df.loc[small_medium_mask, '取得価額'] + 1e-8))
                    threshold = small_medium_growth.quantile(0.7) if len(small_medium_growth) > 0 else 0
                    test_features['中小規模_勢い'] = 0
                    test_features.loc[small_medium_mask, '中小規模_勢い'] = (small_medium_growth >= threshold).astype(int)
                    constructed_features.append('中小規模_勢い')
                else:
                    test_features['中小規模_勢い'] = 0
                    constructed_features.append('中小規模_勢い')
            
            # 必要な特徴量の確認
            available_features = [f for f in self.selected_features if f in test_features.columns]
            missing_features = [f for f in self.selected_features if f not in test_features.columns]
            
            print(f"    📊 特徴量詳細分析:")
            print(f"      - 選択特徴量数: {len(self.selected_features)}")
            print(f"      - 選択特徴量: {self.selected_features}")
            print(f"      - 構築された特徴量: {constructed_features}")
            print(f"      - 利用可能な特徴量: {available_features}")
            print(f"      - 不足している特徴量: {missing_features}")
            print(f"      - 構築率: {len(constructed_features)}/{len(self.selected_features)} = {len(constructed_features)/len(self.selected_features)*100:.1f}%")
            
            # 不足している特徴量を0で補完
            for feature in missing_features:
                test_features[feature] = 0
            
            # 最終的な特徴量の準備
            final_features = [f for f in self.selected_features if f in test_features.columns]
            X_test = test_features[final_features].fillna(0)
            
            print(f"    ✅ 期間{period}特徴量準備完了: {X_test.shape}")
            print(f"      - 構築された特徴量数: {len(constructed_features)}")
            print(f"      - 利用可能な特徴量数: {len(available_features)}")
            print(f"      - 補完された特徴量数: {len(missing_features)}")
            
            return X_test, id_values, customer_id_values  # 特徴量、ID、顧客IDを返す
            
        except Exception as e:
            print(f"    ❌ 期間{period}特徴量構築エラー: {e}")
            import traceback
            print(f"    📋 トレースバック: {traceback.format_exc()}")
            return None, None, None
    
    def check_train_test_features(self, train_features, test_features, period):
        """Train/Test特徴量の一貫性チェック"""
        
        print(f"\n🔍 期間{period}: Train/Test特徴量チェック中...")
        
        # 1. 基本統計の比較
        print(f"    📊 基本統計比較:")
        
        # 期間フラグを除外した特徴量列を特定
        train_feature_cols = [col for col in train_features.columns if 'train_term_' not in col and 'test_term_' not in col]
        test_feature_cols = [col for col in test_features.columns if 'train_term_' not in col and 'test_term_' not in col]
        
        print(f"      - Train特徴量数: {len(train_feature_cols)}")
        print(f"      - Test特徴量数: {len(test_feature_cols)}")
        print(f"      - Trainサンプル数: {train_features.shape[0]}")
        print(f"      - Testサンプル数: {test_features.shape[0]}")
        
        # 2. 特徴量名の比較
        train_cols = set(train_feature_cols)
        test_cols = set(test_feature_cols)
        
        missing_in_test = train_cols - test_cols
        extra_in_test = test_cols - train_cols
        
        print(f"    📋 特徴量名比較:")
        print(f"      - 共通特徴量数: {len(train_cols & test_cols)}")
        print(f"      - Testで不足: {len(missing_in_test)}")
        print(f"      - Testで余分: {len(extra_in_test)}")
        
        if missing_in_test:
            print(f"      - 不足している特徴量: {list(missing_in_test)[:5]}...")
        if extra_in_test:
            print(f"      - 余分な特徴量: {list(extra_in_test)[:5]}...")
        
        # 3. 基本統計の詳細比較
        common_cols = list(train_cols & test_cols)
        if common_cols:
            print(f"    📈 共通特徴量の統計比較:")
            for col in common_cols[:3]:  # 最初の3つだけ表示
                train_mean = train_features[col].mean()
                test_mean = test_features[col].mean()
                train_std = train_features[col].std()
                test_std = test_features[col].std()
                
                print(f"      - {col}:")
                print(f"        平均: Train={train_mean:.3f}, Test={test_mean:.3f}, 差={abs(train_mean-test_mean):.3f}")
                print(f"        標準偏差: Train={train_std:.3f}, Test={test_std:.3f}, 差={abs(train_std-test_std):.3f}")
        
        # 4. 構築率の計算
        construction_rate = len(common_cols) / len(train_cols) * 100
        print(f"    🎯 構築率: {construction_rate:.1f}% ({len(common_cols)}/{len(train_cols)})")
        
        # 5. 警告と推奨事項
        if construction_rate < 100:
            print(f"    ⚠️  警告: 構築率が100%未満です")
            print(f"    💡 推奨: 不足している特徴量の構築ロジックを確認してください")
        
        if len(missing_in_test) > 0:
            print(f"    ❌ 問題: {len(missing_in_test)}個の特徴量が不足しています")
        
        return {
            'construction_rate': construction_rate,
            'missing_features': list(missing_in_test),
            'common_features': len(common_cols),
            'total_train_features': len(train_cols)
        }

    def check_period_consistency(self, all_train_features, all_test_features):
        """期間別一貫性チェック"""
        
        print(f"\n🔍 期間別一貫性チェック中...")
        
        periods = sorted(all_train_features.keys())
        
        # 1. 各期間の特徴量数チェック
        print(f"    📊 期間別特徴量数:")
        for period in periods:
            train_count = all_train_features[period].shape[1]
            test_count = all_test_features[period].shape[1]
            print(f"      - 期間{period}: Train={train_count}, Test={test_count}")
        
        # 2. 特徴量名の一貫性チェック
        all_train_cols = set()
        all_test_cols = set()
        
        for period in periods:
            all_train_cols.update(all_train_features[period].columns)
            all_test_cols.update(all_test_features[period].columns)
        
        print(f"    📋 全期間特徴量名:")
        print(f"      - Train全期間: {len(all_train_cols)}種類")
        print(f"      - Test全期間: {len(all_test_cols)}種類")
        print(f"      - 共通: {len(all_train_cols & all_test_cols)}種類")
        
        # 3. 期間間での一貫性
        if len(periods) > 1:
            first_period = periods[0]
            first_train_cols = set(all_train_features[first_period].columns)
            first_test_cols = set(all_test_features[first_period].columns)
            
            consistent_train = True
            consistent_test = True
            
            for period in periods[1:]:
                if set(all_train_features[period].columns) != first_train_cols:
                    consistent_train = False
                if set(all_test_features[period].columns) != first_test_cols:
                    consistent_test = False
            
            print(f"    🔄 期間間一貫性:")
            print(f"      - Train特徴量一貫性: {'✅' if consistent_train else '❌'}")
            print(f"      - Test特徴量一貫性: {'✅' if consistent_test else '❌'}")
        
        return {
            'train_consistency': consistent_train if len(periods) > 1 else True,
            'test_consistency': consistent_test if len(periods) > 1 else True,
            'total_train_features': len(all_train_cols),
            'total_test_features': len(all_test_cols)
        }
    
    def predict_period(self, X_test, period):
        """特定期間の予測実行"""
        
        print(f"    🎯 期間{period}予測実行中...")
        
        try:
            period_key = f'period_{period}'
            
            if period_key not in self.model_a_results or period_key not in self.model_b_results:
                print(f"      ❌ 期間{period}のモデルが見つかりません")
                return None
            
            # モデルAの予測
            model_a_data = self.model_a_results[period_key]
            if 'best_model' not in model_a_data:
                print(f"      ❌ 期間{period}のモデルAが見つかりません")
                return None
            
            model_a = model_a_data['best_model']
            model_a_proba = model_a.predict_proba(X_test)[:, 1]
            
            # モデルBの予測
            model_b_data = self.model_b_results[period_key]
            if 'best_model' not in model_b_data:
                print(f"      ❌ 期間{period}のモデルBが見つかりません")
                return None
            
            model_b = model_b_data['best_model']
            model_b_proba = model_b.predict_proba(X_test)[:, 1]
            
            # ハイブリッド戦略に基づく予測統合
            strategy = self.hybrid_results[period_key]['strategy']
            
            if "期間5専用戦略" in strategy:
                final_proba = model_a_proba
                strategy_used = "モデルA優先"
            elif "ハイブリッド戦略" in strategy:
                final_proba = 0.6 * model_a_proba + 0.4 * model_b_proba
                strategy_used = "ハイブリッド戦略"
            elif "モデルB優先" in strategy:
                final_proba = 0.3 * model_a_proba + 0.7 * model_b_proba
                strategy_used = "モデルB優先"
            else:
                final_proba = model_a_proba
                strategy_used = "基本戦略"
            
            # 確率の再スケーリング（0.47付近に調整）
            current_mean = np.mean(final_proba)
            target_mean = 0.47
            
            print(f"        - 調整前: 平均 {current_mean:.3f}, 範囲 {final_proba.min():.3f} - {final_proba.max():.3f}")
            
            if current_mean > 0:
                # 線形スケーリング
                scale_factor = target_mean / current_mean
                print(f"        - 計算されたスケール係数: {scale_factor:.3f}")
                
                # スケーリングを制限（0.1-1.5の範囲）- より保守的に
                scale_factor = np.clip(scale_factor, 0.1, 1.5)
                print(f"        - 制限後のスケール係数: {scale_factor:.3f}")
                
                final_proba = final_proba * scale_factor
                # 確率を0-0.95の範囲に制限（上限を下げる）
                final_proba = np.clip(final_proba, 0.0, 0.95)
                
                print(f"        - 確率調整: 平均 {current_mean:.3f} → {np.mean(final_proba):.3f} (スケール: {scale_factor:.3f})")
                print(f"        - 確率範囲: {final_proba.min():.3f} - {final_proba.max():.3f}")
            else:
                print(f"        - 確率調整スキップ: 現在の平均が0以下")
            
            print(f"      ✅ 期間{period}予測完了")
            print(f"        - 戦略: {strategy_used}")
            print(f"        - 予測件数: {len(final_proba)}")
            print(f"        - 確率範囲: {final_proba.min():.3f} - {final_proba.max():.3f}")
            print(f"        - 平均確率: {np.mean(final_proba):.3f}")
            print(f"        - 確率分布: 0.0-0.1: {np.sum(final_proba < 0.1)}, 0.1-0.3: {np.sum((final_proba >= 0.1) & (final_proba < 0.3))}, 0.3-0.5: {np.sum((final_proba >= 0.3) & (final_proba < 0.5))}, 0.5-0.7: {np.sum((final_proba >= 0.5) & (final_proba < 0.7))}, 0.7-1.0: {np.sum(final_proba >= 0.7)}")
            
            return final_proba
            
        except Exception as e:
            print(f"      ❌ 期間{period}予測エラー: {e}")
            import traceback
            print(f"      📋 トレースバック: {traceback.format_exc()}")
            return None
    
    def save_predictions_with_ids(self, all_predictions, test_df):
        """IDと確率の2列で予測結果を保存（積み上げ処理含む）"""
        
        print("\n💾 予測結果保存中（IDと確率の2列）...")
        
        try:
            # 出力ディレクトリの作成
            output_dir = "/content/Code3/outputs"
            os.makedirs(output_dir, exist_ok=True)
            
            # 全予測結果を1つのDataFrameにまとめる
            all_results = []
            
            for period, (predictions, id_values, customer_id_values) in all_predictions.items():
                if predictions is not None and id_values is not None and customer_id_values is not None:
                    for i, (pred_prob, id_val, customer_id_val) in enumerate(zip(predictions, id_values, customer_id_values)):
                        all_results.append({
                            'ID': id_val,
                            'probability': pred_prob
                        })
            
            # DataFrameに変換
            results_df = pd.DataFrame(all_results)
            
            # IDでソート
            results_df = results_df.sort_values('ID')
            
            # 確率でソート（降順）
            results_df = results_df.sort_values('probability', ascending=False)
            
            # CSV保存（見出しあり）
            results_file = os.path.join(output_dir, "test_predictions_final.csv")
            results_df.to_csv(results_file, index=False)
            
            print(f"    ✅ 予測結果保存完了: {results_file}")
            print(f"      - 総予測件数: {len(results_df)}")
            print(f"      - ID範囲: {results_df['ID'].min()} - {results_df['ID'].max()}")
            print(f"      - IDサンプル: {results_df['ID'].head().tolist()}")  # 最初の5個のIDを表示
            print(f"      - 確率範囲: {results_df['probability'].min():.6f} - {results_df['probability'].max():.6f}")
            print(f"      - 平均確率: {results_df['probability'].mean():.6f}")
            
            # 見出しなしCSVも作成
            results_no_header_file = os.path.join(output_dir, "test_predictions_final_no_header.csv")
            results_df.to_csv(results_no_header_file, index=False, header=False)
            
            print(f"    ✅ 見出しなしCSV保存完了: {results_no_header_file}")
            
            # 期間別サマリー
            print(f"\n📊 期間別予測サマリー:")
            for period in range(1, 7):
                period_key = f'period_{period}'
                if period_key in all_predictions:
                    predictions, id_values, customer_id_values = all_predictions[period_key]
                    if predictions is not None:
                        print(f"  期間{period}: {len(predictions)}件")
            
            # 積み上げ処理：期間1-6の確率のみを抽出して積み上げCSV作成
            print(f"\n📊 期間1-6積み上げCSV作成中...")
            stacked_probabilities = []
            
            for period in range(1, 7):
                period_key = f'period_{period}'
                if period_key in all_predictions:
                    predictions, id_values, customer_id_values = all_predictions[period_key]
                    if predictions is not None:
                        stacked_probabilities.extend(predictions)
                        print(f"    ✅ 期間{period}: {len(predictions)}件を積み上げ")
            
            # 積み上げ確率をDataFrameに変換
            stacked_df = pd.DataFrame(stacked_probabilities, columns=['probability'])
            
            # 積み上げCSV保存（見出しなし）
            stacked_file = os.path.join(output_dir, "test_prediction_stacked_no_header.csv")
            stacked_df.to_csv(stacked_file, index=False, header=False)
            
            print(f"    ✅ 積み上げCSV保存完了: {stacked_file}")
            print(f"      - 積み上げ件数: {len(stacked_probabilities)}")
            print(f"      - 確率範囲: {min(stacked_probabilities):.6f} - {max(stacked_probabilities):.6f}")
            print(f"      - 平均確率: {np.mean(stacked_probabilities):.6f}")
            
            return True
            
        except Exception as e:
            print(f"    ❌ 予測結果保存エラー: {e}")
            import traceback
            print(f"    📋 トレースバック: {traceback.format_exc()}")
            return False
    
    def save_step7_data(self, all_predictions, test_df):
        """Step 7データの保存"""
        
        print("\n💾 Step 7データ保存中...")
        
        try:
            step7_data = {
                'all_predictions': all_predictions,
                'test_df_shape': test_df.shape if test_df is not None else None,
                'selected_features': self.selected_features,
                'high_confidence_threshold': self.high_confidence_threshold,
                'adjusted_threshold': self.adjusted_threshold,
                'step': 7,
                'version': 'test_prediction_correct_final',
                'description': 'test.csv予測実行完了（正しい期間分割版）'
            }
            
            step7_file = os.path.join(self.temp_path, "07_test_prediction_results_correct_final.pkl")
            
            with open(step7_file, 'wb') as f:
                pickle.dump(step7_data, f)
            
            print(f"    ✅ Step 7データ保存完了: {step7_file}")
            print(f"    📊 保存内容:")
            print(f"      - 期間別予測: {len(all_predictions)}期間")
            print(f"      - test.csv形状: {test_df.shape if test_df is not None else 'None'}")
            
            return True
            
        except Exception as e:
            print(f"    ❌ データ保存エラー: {e}")
            return False
    
    def execute_step7(self):
        """Step 7実行"""
        
        print("\n🚀 Step 7実行開始...")
        
        # 前のステップ確認
        if not self.check_previous_steps():
            print("    ❌ 前のステップ確認に失敗")
            return False
        
        # 既存Step 7結果確認（強制再実行）
        if self.check_existing_step7():
            print("    🔄 既存Step 7結果を使用してStep 7をスキップ")
            return True
        
        # Step 6データ読み込み
        if not self.load_step6_data():
            print("    ❌ Step 6データ読み込みに失敗")
            return False
        
        # test.csv読み込み
        test_df = self.load_test_csv()
        if test_df is None:
            print("    ❌ test.csv読み込みに失敗")
            return False
        
        # test.csvを期間別に6分割
        test_periods = self.split_test_by_periods(test_df)
        if test_periods is None:
            print("    ❌ test.csv期間分割に失敗")
            return False
        
        # Train特徴量の期間別分割
        train_features_by_period = None
        if self.enhanced_features is not None and isinstance(self.enhanced_features, pd.DataFrame):
            train_features_by_period = self.split_train_features_by_periods(self.enhanced_features)
        
        # 各期間ごとに特徴量構築と予測実行
        all_predictions = {}
        all_train_features = {}
        all_test_features = {}
        
        for period in range(1, 7):
            period_key = f'period_{period}'
            
            if period_key in test_periods and not test_periods[period_key].empty:
                print(f"\n📊 期間{period}処理中...")
                
                # 特徴量構築
                result = self.construct_features_for_period(test_periods[period_key], period)
                if result is None:
                    print(f"    ❌ 期間{period}特徴量構築に失敗")
                    continue
                
                X_test, id_values, customer_id_values = result
                
                # Train特徴量の取得（比較用）
                print(f"    🔍 Train特徴量データ確認中...")
                
                # 期間別Train特徴量の取得
                if train_features_by_period and period_key in train_features_by_period:
                    train_features = train_features_by_period[period_key]
                    all_train_features[period_key] = train_features
                    all_test_features[period_key] = X_test
                    
                    print(f"      ✅ Train特徴量取得成功: {train_features.shape}")
                    
                    # Train/Test特徴量チェック
                    check_result = self.check_train_test_features(train_features, X_test, period)
                    
                    # 特徴量重要度比較
                    importance_result = self.compare_feature_importance(train_features, X_test, period)
                    
                    # 構築率が低い場合は警告
                    if check_result['construction_rate'] < 100:
                        print(f"    ⚠️  警告: 期間{period}の構築率が{check_result['construction_rate']:.1f}%です")
                        print(f"    💡 不足している特徴量: {check_result['missing_features'][:5]}...")
                else:
                    print(f"      ❌ Train特徴量データが見つかりません")
                    print(f"      - period_key: {period_key}")
                    print(f"      - train_features_by_period存在: {train_features_by_period is not None}")
                    if train_features_by_period:
                        print(f"      - available keys: {list(train_features_by_period.keys())}")
                
                # 予測実行
                predictions = self.predict_period(X_test, period)
                if predictions is None:
                    print(f"    ❌ 期間{period}予測に失敗")
                    continue
                
                all_predictions[period_key] = (predictions, id_values, customer_id_values)
                print(f"    ✅ 期間{period}処理完了")
            else:
                print(f"    ⚠️ 期間{period}のデータが空です")
        
        # 期間別一貫性チェック
        print(f"\n🔍 期間別一貫性チェック準備中...")
        print(f"  - all_train_features keys: {list(all_train_features.keys())}")
        print(f"  - all_test_features keys: {list(all_test_features.keys())}")
        
        if len(all_train_features) > 0 and len(all_test_features) > 0:
            consistency_result = self.check_period_consistency(all_train_features, all_test_features)
            
            print(f"\n📊 期間別一貫性チェック結果:")
            print(f"    - Train特徴量一貫性: {'✅' if consistency_result['train_consistency'] else '❌'}")
            print(f"    - Test特徴量一貫性: {'✅' if consistency_result['test_consistency'] else '❌'}")
            print(f"    - 総Train特徴量数: {consistency_result['total_train_features']}")
            print(f"    - 総Test特徴量数: {consistency_result['total_test_features']}")
            
            if not consistency_result['train_consistency'] or not consistency_result['test_consistency']:
                print(f"    ⚠️  警告: 期間間で特徴量の一貫性がありません")
                print(f"    💡 推奨: 特徴量構築ロジックを確認してください")
        else:
            print(f"  ❌ Train/Test特徴量データが不足しています")
            print(f"    - all_train_features: {len(all_train_features)}期間")
            print(f"    - all_test_features: {len(all_test_features)}期間")
            print(f"    💡 Train/Test特徴量チェックをスキップします")
        
        # 予測結果をIDと確率の2列で保存
        if not self.save_predictions_with_ids(all_predictions, test_df):
            return False
        
        # Step 7データ保存
        if not self.save_step7_data(all_predictions, test_df):
            return False
        
        print("\n✅ Step 7完了！")
        return True

    def split_train_features_by_periods(self, enhanced_features_df):
        """Train特徴量を期間別に分割"""
        
        print(f"\n🔧 Train特徴量期間別分割中...")
        print(f"  - 元データ形状: {enhanced_features_df.shape}")
        
        # 期間フラグ列を探す
        period_columns = [col for col in enhanced_features_df.columns if 'train_term_' in col or 'term_' in col]
        print(f"  - 発見された期間フラグ: {period_columns}")
        
        # 期間フラグを除外した特徴量列を特定
        feature_columns = [col for col in enhanced_features_df.columns if 'train_term_' not in col and 'test_term_' not in col]
        print(f"  - 特徴量列数: {len(feature_columns)}")
        print(f"  - 期間フラグ列数: {len(period_columns)}")
        
        if not period_columns:
            print(f"  ❌ 期間フラグが見つかりません")
            return None
        
        # 期間別に分割
        train_features_by_period = {}
        
        for i, period_col in enumerate(period_columns, 1):
            period_key = f'period_{i}'
            
            # 該当期間のデータを抽出
            period_mask = enhanced_features_df[period_col] == 1
            period_data = enhanced_features_df[period_mask].copy()
            
            if not period_data.empty:
                # 期間フラグを除外して特徴量のみを保持
                period_features = period_data[feature_columns].copy()
                train_features_by_period[period_key] = period_features
                print(f"  ✅ {period_key}: {period_features.shape}")
            else:
                print(f"  ⚠️  {period_key}: データなし")
        
        return train_features_by_period

    def compare_feature_importance(self, train_features, test_features, period):
        """特徴量重要度の比較"""
        
        print(f"\n📊 期間{period}: 特徴量重要度比較中...")
        
        # 1. 基本統計の比較
        print(f"    📈 基本統計比較:")
        
        # 共通の特徴量を特定（期間フラグを除外）
        train_cols = set([col for col in train_features.columns if 'train_term_' not in col and 'test_term_' not in col])
        test_cols = set([col for col in test_features.columns if 'train_term_' not in col and 'test_term_' not in col])
        common_cols = list(train_cols & test_cols)
        
        print(f"      - 共通特徴量数: {len(common_cols)}")
        print(f"      - Train特徴量数: {len(train_cols)}")
        print(f"      - Test特徴量数: {len(test_cols)}")
        
        if not common_cols:
            print(f"      ❌ 共通特徴量がありません")
            return None
        
        # 2. 各特徴量の統計比較
        print(f"    📊 特徴量別統計比較:")
        
        comparison_results = {}
        
        for col in common_cols[:5]:  # 最初の5つだけ表示
            train_stats = {
                'mean': train_features[col].mean(),
                'std': train_features[col].std(),
                'min': train_features[col].min(),
                'max': train_features[col].max(),
                'median': train_features[col].median()
            }
            
            test_stats = {
                'mean': test_features[col].mean(),
                'std': test_features[col].std(),
                'min': test_features[col].min(),
                'max': test_features[col].max(),
                'median': test_features[col].median()
            }
            
            # 統計の差を計算
            diff_stats = {
                'mean_diff': abs(train_stats['mean'] - test_stats['mean']),
                'std_diff': abs(train_stats['std'] - test_stats['std']),
                'range_diff': abs((train_stats['max'] - train_stats['min']) - (test_stats['max'] - test_stats['min']))
            }
            
            comparison_results[col] = {
                'train': train_stats,
                'test': test_stats,
                'diff': diff_stats
            }
            
            print(f"      - {col}:")
            print(f"        平均: Train={train_stats['mean']:.3f}, Test={test_stats['mean']:.3f}, 差={diff_stats['mean_diff']:.3f}")
            print(f"        標準偏差: Train={train_stats['std']:.3f}, Test={test_stats['std']:.3f}, 差={diff_stats['std_diff']:.3f}")
            print(f"        範囲: Train={train_stats['max']-train_stats['min']:.3f}, Test={test_stats['max']-test_stats['min']:.3f}, 差={diff_stats['range_diff']:.3f}")
        
        # 3. 分布の類似度評価
        print(f"    🎯 分布類似度評価:")
        
        total_diff = 0
        feature_count = 0
        
        for col in common_cols:
            train_mean = train_features[col].mean()
            test_mean = test_features[col].mean()
            
            if train_mean != 0:
                relative_diff = abs(train_mean - test_mean) / abs(train_mean)
                total_diff += relative_diff
                feature_count += 1
        
        if feature_count > 0:
            avg_relative_diff = total_diff / feature_count
            print(f"      - 平均相対差: {avg_relative_diff:.3f}")
            
            if avg_relative_diff > 0.5:
                print(f"      ⚠️  警告: 分布に大きな違いがあります")
            elif avg_relative_diff > 0.2:
                print(f"      ⚠️  注意: 分布に中程度の違いがあります")
            else:
                print(f"      ✅ 分布は比較的類似しています")
        
        return comparison_results

def main():
    """メイン実行関数"""
    
    # Step 7実行クラス初期化
    step7_test_prediction = Step7TestPredictionCorrectFinal()
    
    # Step 7実行
    if step7_test_prediction.execute_step7():
        print("\n=================================================================================")
        print("🎯 Step 7完了 - test.csv予測実行完了（正しい期間分割版）")
        print("=================================================================================")
        print("✅ 完了項目:")
        print("  📊 test.csv読み込み")
        print("  🔧 test.csv期間別6分割")
        print("  🔧 期間別特徴量構築")
        print("  🔍 Train/Test特徴量チェック")
        print("  🔄 期間別一貫性チェック")
        print("  🎯 期間別予測実行")
        print("  💾 IDと確率の2列で保存")
        print("  📊 期間1-6積み上げCSV作成")
        print("\n🎯 test.csv予測完了！")
        print("📁 予測結果は /content/Code3/outputs/ に保存されました")
        print("📄 最終結果: test_predictions_final.csv (ID, probability)")
        print("📄 見出しなし: test_predictions_final_no_header.csv")
        print("📄 積み上げ結果: test_predictions_stacked_no_header.csv (確率のみ)")
        print("✅ 正しい期間分割で予測が完了しました")
    else:
        print("\n❌ Step 7実行失敗")

if __name__ == "__main__":
    main()
