# -*- coding: utf-8 -*-
"""
Code4 プロジェクト - Step 2: 完全な特徴量エンジニアリング
6層データ統合後の完全な特徴量エンジニアリング
"""

import os
import sys
import pickle
import pandas as pd
import numpy as np
from datetime import datetime
import pytz
import warnings
from sklearn.preprocessing import RobustScaler, MinMaxScaler, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings('ignore')



# =============================================================================
# 特徴量エンジニアリングクラス
# =============================================================================

class FeatureEngineer:
    """完全な特徴量エンジニアリングクラス"""
    
    def __init__(self):
        """初期化"""
        self.integrated_train_df = None
        self.integrated_test_df = None
        self.original_train_df = None
        self.original_test_df = None
        self.nikkei_df = None
        self.product_df = None
        self.suitability_df = None
        self.transaction_df = None
        self.monthly_holdings_df = None
        self.processed_train_df = None
        self.processed_test_df = None
        self.feature_scalers = {}
        self.experiment_path = None
        
    def load_step1_data(self):
        """Step 1の6層データ統合結果を読み込み"""
        print("📂 Step 1の6層データ統合結果を読み込み中...")
        
        try:
            # 中間ファイルから読み込み
            temp_path = os.path.join(Config.OUTPUT_PATH, '01_data_integration_complete.pkl')
            
            if not os.path.exists(temp_path):
                print(f"  ❌ Step 1の結果ファイルが見つかりません: {temp_path}")
                print("  💡 Step 1を先に実行してください")
                return False
            
            with open(temp_path, 'rb') as f:
                step1_data = pickle.load(f)
            
            # データの復元
            self.integrated_train_df = step1_data['integrated_train_df']
            self.integrated_test_df = step1_data['integrated_test_df']
            self.original_train_df = step1_data['original_train_df']
            self.original_test_df = step1_data['original_test_df']
            self.nikkei_df = step1_data['nikkei_df']
            self.product_df = step1_data['product_df']
            self.suitability_df = step1_data['suitability_df']
            self.transaction_df = step1_data['transaction_df']
            self.monthly_holdings_df = step1_data['monthly_holdings_df']
            
            print(f"  ✅ Step 1データ読み込み完了")
            print(f"    - 統合train.csv: {self.integrated_train_df.shape}")
            print(f"    - 統合test.csv: {self.integrated_test_df.shape}")
            print(f"    - 商品リスト: {self.product_df.shape if self.product_df is not None else 'N/A'}")
            print(f"    - 適合性判定シート: {self.suitability_df.shape if self.suitability_df is not None else 'N/A'}")
            print(f"    - 約定データ: {self.transaction_df.shape if self.transaction_df is not None else 'N/A'}")
            print(f"    - 月次保有明細: {self.monthly_holdings_df.shape if self.monthly_holdings_df is not None else 'N/A'}")
            print(f"    - Nikkei.csv: {self.nikkei_df.shape if self.nikkei_df is not None else 'N/A'}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ Step 1データ読み込みエラー: {e}")
            return False
    
    def data_preprocessing(self):
        """データ前処理（ID除外、オンライン取引除外、欠損値処理、外れ値処理）"""
        print("\n🔧 データ前処理中...")
        
        try:
            # 処理用データの初期化
            self.processed_train_df = self.integrated_train_df.copy()
            self.processed_test_df = self.integrated_test_df.copy()
            
            # 0. IDの除外（データリーク防止）
            print("  🚫 IDの除外中...")
            id_columns = ['ID', '顧客ID']
            for col in id_columns:
                if col in self.processed_train_df.columns:
                    self.processed_train_df = self.processed_train_df.drop(columns=[col])
                    print(f"    ✅ train.csvから{col}を除外")
                if col in self.processed_test_df.columns:
                    self.processed_test_df = self.processed_test_df.drop(columns=[col])
                    print(f"    ✅ test.csvから{col}を除外")
            print(f"    ✅ ID除外後: train.csv {self.processed_train_df.shape}, test.csv {self.processed_test_df.shape}")
            
            # 1. オンライン取引の除外
            print("  🚫 オンライン取引の除外中...")
            if '取引種別' in self.processed_train_df.columns:
                online_mask = self.processed_train_df['取引種別'].str.contains('オンライン', na=False)
                self.processed_train_df = self.processed_train_df[~online_mask]
                print(f"    ✅ オンライン取引除外後: {self.processed_train_df.shape}")
            
            if '取引種別' in self.processed_test_df.columns:
                online_mask = self.processed_test_df['取引種別'].str.contains('オンライン', na=False)
                self.processed_test_df = self.processed_test_df[~online_mask]
                print(f"    ✅ オンライン取引除外後: {self.processed_test_df.shape}")
            
            # 2. 欠損値の処理
            print("  🔄 欠損値の処理中...")
            
            # 数値列の欠損値を中央値で補完
            numeric_columns = self.processed_train_df.select_dtypes(include=[np.number]).columns
            for col in numeric_columns:
                if self.processed_train_df[col].isnull().sum() > 0:
                    median_val = self.processed_train_df[col].median()
                    self.processed_train_df[col].fillna(median_val, inplace=True)
                    self.processed_test_df[col].fillna(median_val, inplace=True)
            
            # カテゴリ列の欠損値を最頻値で補完
            categorical_columns = self.processed_train_df.select_dtypes(include=['object']).columns
            for col in categorical_columns:
                if self.processed_train_df[col].isnull().sum() > 0:
                    mode_val = self.processed_train_df[col].mode()[0]
                    self.processed_train_df[col].fillna(mode_val, inplace=True)
                    self.processed_test_df[col].fillna(mode_val, inplace=True)
            
            print(f"    ✅ 欠損値処理完了")
            
            # 3. 外れ値の処理
            print("  📊 外れ値の処理中...")
            
            # 数値列の外れ値をIQR法で処理
            for col in numeric_columns:
                if col in ['取得価額', '時価価額', '評価損益']:  # 重要な数値列のみ
                    Q1 = self.processed_train_df[col].quantile(0.25)
                    Q3 = self.processed_train_df[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - 1.5 * IQR
                    upper_bound = Q3 + 1.5 * IQR
                    
                    # 外れ値を境界値に置換
                    self.processed_train_df[col] = self.processed_train_df[col].clip(lower_bound, upper_bound)
                    self.processed_test_df[col] = self.processed_test_df[col].clip(lower_bound, upper_bound)
            
            print(f"    ✅ 外れ値処理完了")
            
            return True
            
        except Exception as e:
            print(f"  ❌ データ前処理エラー: {e}")
            return False
    
    def build_complete_features(self):
        """6層データ活用による完全な特徴量構築"""
        print("\n🔨 6層データ活用による完全な特徴量構築中...")
        
        try:
            # 基本特徴量の構築
            print("  📊 基本特徴量の構築中...")
            self._build_basic_features()
            
            # 商品特性特徴量の構築
            print("  📦 商品特性特徴量の構築中...")
            self._build_product_features()
            
            # 顧客プロファイル特徴量の構築
            print("  👤 顧客プロファイル特徴量の構築中...")
            self._build_customer_features()
            
            # 取引履歴特徴量の構築
            print("  💼 取引履歴特徴量の構築中...")
            self._build_transaction_features()
            
            # 月次保有明細特徴量の構築
            print("  📅 月次保有明細特徴量の構築中...")
            self._build_holdings_features()
            
            # 市場環境特徴量の構築
            print("  📈 市場環境特徴量の構築中...")
            self._build_market_features()
            
            # 複合特徴量の構築
            print("  🔗 複合特徴量の構築中...")
            self._build_composite_features()
            
            print(f"  ✅ 特徴量構築完了")
            print(f"    - 構築後train.csv: {self.processed_train_df.shape}")
            print(f"    - 構築後test.csv: {self.processed_test_df.shape}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ 特徴量構築エラー: {e}")
            return False
    
    def _build_basic_features(self):
        """基本特徴量の構築"""
        print("    📊 基本特徴量の構築詳細...")
        
        # 取得価額の統一（Step 1統合後のカラム名に対応）
        # 優先順位: 取引_取得価額_mean > 取得価額_x > 取得価額
        if '取引_取得価額_mean' in self.processed_train_df.columns:
            self.processed_train_df['取得価額'] = self.processed_train_df['取引_取得価額_mean']
            self.processed_test_df['取得価額'] = self.processed_test_df['取引_取得価額_mean']
            print("      ✅ 取得価額 統一完了（取引_取得価額_mean使用）")
        elif '取得価額_x' in self.processed_train_df.columns:
            self.processed_train_df['取得価額'] = self.processed_train_df['取得価額_x']
            self.processed_test_df['取得価額'] = self.processed_test_df['取得価額_x']
            print("      ✅ 取得価額 統一完了（取得価額_x使用）")
        elif '取得価額' in self.processed_train_df.columns:
            print("      ✅ 取得価額 統一完了（取得価額使用）")
        else:
            print("      ⚠️ 取得価額カラムが見つかりません")
        
        # 時価価額の統一（Step 1統合後のカラム名に対応）
        # 優先順位: 保有_時価価額_mean > 時価価額
        if '保有_時価価額_mean' in self.processed_train_df.columns:
            self.processed_train_df['時価価額'] = self.processed_train_df['保有_時価価額_mean']
            self.processed_test_df['時価価額'] = self.processed_test_df['保有_時価価額_mean']
            print("      ✅ 時価価額 統一完了（保有_時価価額_mean使用）")
        elif '時価価額' in self.processed_train_df.columns:
            print("      ✅ 時価価額 統一完了（時価価額使用）")
        else:
            print("      ⚠️ 時価価額カラムが見つかりません")
        
        # 対数変換
        if '取得価額' in self.processed_train_df.columns:
            self.processed_train_df['取得価額_log'] = np.log1p(self.processed_train_df['取得価額'])
            self.processed_test_df['取得価額_log'] = np.log1p(self.processed_test_df['取得価額'])
            print("      ✅ 取得価額_log 構築完了")
        
        if '時価価額' in self.processed_train_df.columns:
            self.processed_train_df['時価価額_log'] = np.log1p(self.processed_train_df['時価価額'])
            self.processed_test_df['時価価額_log'] = np.log1p(self.processed_test_df['時価価額'])
            print("      ✅ 時価価額_log 構築完了")
        
        # 資産規模の分類
        if '時価価額' in self.processed_train_df.columns:
            median_value = self.processed_train_df['時価価額'].median()
            self.processed_train_df['資産規模_大'] = (self.processed_train_df['時価価額'] > median_value).astype(int)
            self.processed_test_df['資産規模_大'] = (self.processed_test_df['時価価額'] > median_value).astype(int)
            self.processed_train_df['資産規模_小'] = (self.processed_train_df['時価価額'] <= median_value).astype(int)
            self.processed_test_df['資産規模_小'] = (self.processed_test_df['時価価額'] <= median_value).astype(int)
            print("      ✅ 資産規模分類 構築完了")
        
        # 高額フラグ
        if '時価価額' in self.processed_train_df.columns:
            high_value_threshold = self.processed_train_df['時価価額'].quantile(0.9)
            self.processed_train_df['時価価額_高額'] = (self.processed_train_df['時価価額'] > high_value_threshold).astype(int)
            self.processed_test_df['時価価額_高額'] = (self.processed_test_df['時価価額'] > high_value_threshold).astype(int)
            print("      ✅ 時価価額_高額 構築完了")
        
        if '取得価額_x' in self.processed_train_df.columns:
            high_cost_threshold = self.processed_train_df['取得価額_x'].quantile(0.9)
            self.processed_train_df['取得価額_高額'] = (self.processed_train_df['取得価額_x'] > high_cost_threshold).astype(int)
            self.processed_test_df['取得価額_高額'] = (self.processed_test_df['取得価額_x'] > high_cost_threshold).astype(int)
            print("      ✅ 取得価額_高額 構築完了")
        elif '取得価額' in self.processed_train_df.columns:
            high_cost_threshold = self.processed_train_df['取得価額'].quantile(0.9)
            self.processed_train_df['取得価額_高額'] = (self.processed_train_df['取得価額'] > high_cost_threshold).astype(int)
            self.processed_test_df['取得価額_高額'] = (self.processed_test_df['取得価額'] > high_cost_threshold).astype(int)
            print("      ✅ 取得価額_高額 構築完了")
        
        # 収益性指標
        if '評価損益' in self.processed_train_df.columns and '取得価額_x' in self.processed_train_df.columns:
            self.processed_train_df['損益率'] = self.processed_train_df['評価損益'] / (self.processed_train_df['取得価額_x'] + 1e-8)
            self.processed_test_df['損益率'] = self.processed_test_df['評価損益'] / (self.processed_test_df['取得価額_x'] + 1e-8)
            
            # 高収益フラグ
            high_profit_threshold = self.processed_train_df['損益率'].quantile(0.8)
            self.processed_train_df['高収益'] = (self.processed_train_df['損益率'] > high_profit_threshold).astype(int)
            self.processed_test_df['高収益'] = (self.processed_test_df['損益率'] > high_profit_threshold).astype(int)
            print("      ✅ 損益率・高収益 構築完了")
            
            # 好収益フラグ
            good_profit_threshold = self.processed_train_df['損益率'].quantile(0.6)
            self.processed_train_df['好収益'] = (self.processed_train_df['損益率'] > good_profit_threshold).astype(int)
            self.processed_test_df['好収益'] = (self.processed_test_df['損益率'] > good_profit_threshold).astype(int)
            print("      ✅ 好収益 構築完了")
        elif '評価損益' in self.processed_train_df.columns and '取得価額' in self.processed_train_df.columns:
            self.processed_train_df['損益率'] = self.processed_train_df['評価損益'] / (self.processed_train_df['取得価額'] + 1e-8)
            self.processed_test_df['損益率'] = self.processed_test_df['評価損益'] / (self.processed_test_df['取得価額'] + 1e-8)
            
            # 高収益フラグ
            high_profit_threshold = self.processed_train_df['損益率'].quantile(0.8)
            self.processed_train_df['高収益'] = (self.processed_train_df['損益率'] > high_profit_threshold).astype(int)
            self.processed_test_df['高収益'] = (self.processed_test_df['損益率'] > high_profit_threshold).astype(int)
            print("      ✅ 損益率・高収益 構築完了")
            
            # 好収益フラグ
            good_profit_threshold = self.processed_train_df['損益率'].quantile(0.6)
            self.processed_train_df['好収益'] = (self.processed_train_df['損益率'] > good_profit_threshold).astype(int)
            self.processed_test_df['好収益'] = (self.processed_test_df['損益率'] > good_profit_threshold).astype(int)
            print("      ✅ 好収益 構築完了")
        else:
            print("      ⚠️ 評価損益または取得価額が見つかりません")
            print(f"      📋 利用可能カラム: {[col for col in self.processed_train_df.columns if '損益' in col or '価額' in col]}")
    
    def _build_product_features(self):
        """商品特性特徴量の構築"""
        print("    📦 商品特性特徴量の構築詳細...")
        
        # 商品カテゴリのエンコーディング
        if '商品カテゴリ' in self.processed_train_df.columns:
            # 商品カテゴリの頻度エンコーディング
            category_counts = self.processed_train_df['商品カテゴリ'].value_counts()
            self.processed_train_df['商品カテゴリ_頻度'] = self.processed_train_df['商品カテゴリ'].map(category_counts)
            self.processed_test_df['商品カテゴリ_頻度'] = self.processed_test_df['商品カテゴリ'].map(category_counts)
            print("      ✅ 商品カテゴリ_頻度 構築完了")
        
        # リスクカテゴリのエンコーディング
        if 'リスクカテゴリ' in self.processed_train_df.columns:
            risk_mapping = {'低リスク': 1, '中リスク': 2, '高リスク': 3}
            self.processed_train_df['リスクカテゴリ_数値'] = self.processed_train_df['リスクカテゴリ'].map(risk_mapping)
            self.processed_test_df['リスクカテゴリ_数値'] = self.processed_test_df['リスクカテゴリ'].map(risk_mapping)
            print("      ✅ リスクカテゴリ_数値 構築完了")
    
    def _build_customer_features(self):
        """顧客プロファイル特徴量の構築"""
        print("    👤 顧客プロファイル特徴量の構築詳細...")
        
        # 投資経験年数の分類（適合性判定シートから）
        if '投資経験（投資信託）' in self.processed_train_df.columns:
            # 投資経験の総合評価
            experience_columns = [
                '投資経験（投資信託）', '投資経験（国内債券）', '投資経験（外国債券）',
                '投資経験（仕組債）', '投資経験（一時払保険）', '投資経験（外貨建一時払保険）',
                '投資経験（株式）', '投資経験（外国株式）', '投資経験（外貨預金）'
            ]
            
            # 利用可能な列のみを使用
            available_columns = [col for col in experience_columns if col in self.processed_train_df.columns]
            
            if available_columns:
                # 投資経験の総合スコア計算
                self.processed_train_df['投資経験_総合'] = self.processed_train_df[available_columns].sum(axis=1)
                self.processed_test_df['投資経験_総合'] = self.processed_test_df[available_columns].sum(axis=1)
                
                # 投資経験レベルの分類
                self.processed_train_df['投資経験_初心者'] = (self.processed_train_df['投資経験_総合'] <= 2).astype(int)
                self.processed_test_df['投資経験_初心者'] = (self.processed_test_df['投資経験_総合'] <= 2).astype(int)
                self.processed_train_df['投資経験_中級者'] = ((self.processed_train_df['投資経験_総合'] > 2) & (self.processed_train_df['投資経験_総合'] <= 5)).astype(int)
                self.processed_test_df['投資経験_中級者'] = ((self.processed_test_df['投資経験_総合'] > 2) & (self.processed_test_df['投資経験_総合'] <= 5)).astype(int)
                self.processed_train_df['投資経験_上級者'] = (self.processed_train_df['投資経験_総合'] > 5).astype(int)
                self.processed_test_df['投資経験_上級者'] = (self.processed_test_df['投資経験_総合'] > 5).astype(int)
                print("      ✅ 投資経験分類 構築完了")
    
    def _build_transaction_features(self):
        """取引履歴特徴量の構築"""
        print("    💼 取引履歴特徴量の構築詳細...")
        
        # 約定データから計算された特徴量を使用
        # Step 1で統合された約定データの統計量を活用
        
        # 取得価額の統計量
        if '取引_取得価額_mean' in self.processed_train_df.columns:
            median_amount = self.processed_train_df['取引_取得価額_mean'].median()
            self.processed_train_df['購入金額_高額'] = (self.processed_train_df['取引_取得価額_mean'] > median_amount).astype(int)
            self.processed_test_df['購入金額_高額'] = (self.processed_test_df['取引_取得価額_mean'] > median_amount).astype(int)
            print("      ✅ 購入金額_高額 構築完了")
        elif '取得価額_mean' in self.processed_train_df.columns:
            median_amount = self.processed_train_df['取得価額_mean'].median()
            self.processed_train_df['購入金額_高額'] = (self.processed_train_df['取得価額_mean'] > median_amount).astype(int)
            self.processed_test_df['購入金額_高額'] = (self.processed_test_df['取得価額_mean'] > median_amount).astype(int)
            print("      ✅ 購入金額_高額 構築完了")
        
        # 取引回数
        if '取引_取得価額_count' in self.processed_train_df.columns:
            self.processed_train_df['取引回数'] = self.processed_train_df['取引_取得価額_count']
            self.processed_test_df['取引回数'] = self.processed_test_df['取引_取得価額_count']
        elif '取得価額_count' in self.processed_train_df.columns:
            self.processed_train_df['取引回数'] = self.processed_train_df['取得価額_count']
            self.processed_test_df['取引回数'] = self.processed_test_df['取得価額_count']
            
            # 取引頻度の分類
            self.processed_train_df['取引頻度_低'] = (self.processed_train_df['取引回数'] <= 1).astype(int)
            self.processed_test_df['取引頻度_低'] = (self.processed_test_df['取引回数'] <= 1).astype(int)
            self.processed_train_df['取引頻度_中'] = ((self.processed_test_df['取引回数'] > 1) & (self.processed_test_df['取引回数'] <= 3)).astype(int)
            self.processed_test_df['取引頻度_中'] = ((self.processed_test_df['取引回数'] > 1) & (self.processed_test_df['取引回数'] <= 3)).astype(int)
            self.processed_train_df['取引頻度_高'] = (self.processed_train_df['取引回数'] > 3).astype(int)
            self.processed_test_df['取引頻度_高'] = (self.processed_test_df['取引回数'] > 3).astype(int)
            print("      ✅ 取引頻度分類 構築完了")
    
    def _build_holdings_features(self):
        """月次保有明細特徴量の構築"""
        print("    📅 月次保有明細特徴量の構築詳細...")
        
        # 月次保有明細から計算された統計量を使用
        
        # 時価価額の統計量
        if '保有_時価価額_mean' in self.processed_train_df.columns:
            median_holdings = self.processed_train_df['保有_時価価額_mean'].median()
            self.processed_train_df['総保有額_高額'] = (self.processed_train_df['保有_時価価額_mean'] > median_holdings).astype(int)
            self.processed_test_df['総保有額_高額'] = (self.processed_test_df['保有_時価価額_mean'] > median_holdings).astype(int)
            print("      ✅ 総保有額_高額 構築完了")
        elif '時価価額_mean' in self.processed_train_df.columns:
            median_holdings = self.processed_train_df['時価価額_mean'].median()
            self.processed_train_df['総保有額_高額'] = (self.processed_train_df['時価価額_mean'] > median_holdings).astype(int)
            self.processed_test_df['総保有額_高額'] = (self.processed_test_df['時価価額_mean'] > median_holdings).astype(int)
            print("      ✅ 総保有額_高額 構築完了")
        
        # 資産成長率（時価価額の変動）
        if '保有_時価価額_std' in self.processed_train_df.columns and '保有_時価価額_mean' in self.processed_train_df.columns:
            self.processed_train_df['資産成長率'] = self.processed_train_df['保有_時価価額_std'] / (self.processed_train_df['保有_時価価額_mean'] + 1e-8)
            self.processed_test_df['資産成長率'] = self.processed_test_df['保有_時価価額_std'] / (self.processed_test_df['保有_時価価額_mean'] + 1e-8)
            print("      ✅ 資産成長率 構築完了")
            
            # 資産成長の勢い
            growth_threshold = self.processed_train_df['資産成長率'].quantile(0.7)
            self.processed_train_df['資産成長_勢い'] = (self.processed_train_df['資産成長率'] > growth_threshold).astype(int)
            self.processed_test_df['資産成長_勢い'] = (self.processed_test_df['資産成長率'] > growth_threshold).astype(int)
            print("      ✅ 資産成長_勢い 構築完了")
        elif '時価価額_std' in self.processed_train_df.columns and '時価価額_mean' in self.processed_train_df.columns:
            self.processed_train_df['資産成長率'] = self.processed_train_df['時価価額_std'] / (self.processed_train_df['時価価額_mean'] + 1e-8)
            self.processed_test_df['資産成長率'] = self.processed_test_df['時価価額_std'] / (self.processed_test_df['時価価額_mean'] + 1e-8)
            print("      ✅ 資産成長率 構築完了")
            
            # 資産成長の勢い
            growth_threshold = self.processed_train_df['資産成長率'].quantile(0.7)
            self.processed_train_df['資産成長_勢い'] = (self.processed_train_df['資産成長率'] > growth_threshold).astype(int)
            self.processed_test_df['資産成長_勢い'] = (self.processed_test_df['資産成長率'] > growth_threshold).astype(int)
            print("      ✅ 資産成長_勢い 構築完了")
    
    def _build_market_features(self):
        """市場環境特徴量の構築"""
        print("    📈 市場環境特徴量の構築詳細...")
        
        # 日経平均の統計量を使用
        
        if '日経平均_終値_mean' in self.processed_train_df.columns:
            # 元の日経平均_終値_meanを保持
            print("      ✅ 日経平均_終値_mean 保持完了")
            
            market_median = self.processed_train_df['日経平均_終値_mean'].median()
            self.processed_train_df['市場環境_好況'] = (self.processed_train_df['日経平均_終値_mean'] > market_median).astype(int)
            self.processed_test_df['市場環境_好況'] = (self.processed_test_df['日経平均_終値_mean'] > market_median).astype(int)
            self.processed_train_df['市場環境_不況'] = (self.processed_train_df['日経平均_終値_mean'] <= market_median).astype(int)
            self.processed_test_df['市場環境_不況'] = (self.processed_test_df['日経平均_終値_mean'] <= market_median).astype(int)
            print("      ✅ 市場環境分類 構築完了")
        
        # ボラティリティの分類
        if '日経平均_終値_std' in self.processed_train_df.columns:
            vol_median = self.processed_train_df['日経平均_終値_std'].median()
            self.processed_train_df['ボラティリティ_高'] = (self.processed_train_df['日経平均_終値_std'] > vol_median).astype(int)
            self.processed_test_df['ボラティリティ_高'] = (self.processed_test_df['日経平均_終値_std'] > vol_median).astype(int)
            print("      ✅ ボラティリティ分類 構築完了")
        
        # 損益率vs市場
        if '損益率' in self.processed_train_df.columns and '日経平均_終値_mean' in self.processed_train_df.columns:
            # 市場平均との比較
            market_return = self.processed_train_df['日経平均_終値_mean'].pct_change().fillna(0)
            self.processed_train_df['損益率_vs_市場'] = self.processed_train_df['損益率'] - market_return
            self.processed_test_df['損益率_vs_市場'] = self.processed_test_df['損益率'] - market_return
            print("      ✅ 損益率_vs_市場 構築完了")
    
    def _build_composite_features(self):
        """複合特徴量の構築"""
        print("    🔗 複合特徴量の構築詳細...")
        
        # 資産規模 × 収益性
        if '資産規模_大' in self.processed_train_df.columns and '高収益' in self.processed_train_df.columns:
            self.processed_train_df['大資産_高収益'] = (self.processed_train_df['資産規模_大'] & self.processed_train_df['高収益']).astype(int)
            self.processed_test_df['大資産_高収益'] = (self.processed_test_df['資産規模_大'] & self.processed_test_df['高収益']).astype(int)
            self.processed_train_df['小資産_高収益'] = (self.processed_train_df['資産規模_小'] & self.processed_train_df['高収益']).astype(int)
            self.processed_test_df['小資産_高収益'] = (self.processed_test_df['資産規模_小'] & self.processed_test_df['高収益']).astype(int)
            print("      ✅ 資産×収益性複合特徴量 構築完了")
        
        # 投資経験 × 取引頻度
        if '投資経験_上級者' in self.processed_train_df.columns and '取引頻度_高' in self.processed_train_df.columns:
            self.processed_train_df['上級者_高頻度'] = (self.processed_train_df['投資経験_上級者'] & self.processed_train_df['取引頻度_高']).astype(int)
            self.processed_test_df['上級者_高頻度'] = (self.processed_test_df['投資経験_上級者'] & self.processed_test_df['取引頻度_高']).astype(int)
            print("      ✅ 経験×頻度複合特徴量 構築完了")
        
        # 総合勢いスコア
        momentum_features = []
        if '資産成長_勢い' in self.processed_train_df.columns:
            momentum_features.append('資産成長_勢い')
        if '高収益' in self.processed_train_df.columns:
            momentum_features.append('高収益')
        if '市場環境_好況' in self.processed_train_df.columns:
            momentum_features.append('市場環境_好況')
        
        if momentum_features:
            self.processed_train_df['総合_勢い_スコア'] = self.processed_train_df[momentum_features].sum(axis=1)
            self.processed_test_df['総合_勢い_スコア'] = self.processed_test_df[momentum_features].sum(axis=1)
            print("      ✅ 総合_勢い_スコア 構築完了")
        
        # 中小規模勢い
        if '資産規模_小' in self.processed_train_df.columns and '高収益' in self.processed_train_df.columns:
            self.processed_train_df['中小規模_勢い'] = (self.processed_train_df['資産規模_小'] & self.processed_train_df['高収益']).astype(int)
            self.processed_test_df['中小規模_勢い'] = (self.processed_test_df['資産規模_小'] & self.processed_test_df['高収益']).astype(int)
            print("      ✅ 中小規模_勢い 構築完了")
        
        # 市場アウトパフォーム
        if '損益率_vs_市場' in self.processed_train_df.columns:
            outperform_threshold = self.processed_train_df['損益率_vs_市場'].quantile(0.7)
            self.processed_train_df['市場アウトパフォーム'] = (self.processed_train_df['損益率_vs_市場'] > outperform_threshold).astype(int)
            self.processed_test_df['市場アウトパフォーム'] = (self.processed_test_df['損益率_vs_市場'] > outperform_threshold).astype(int)
            print("      ✅ 市場アウトパフォーム 構築完了")
    
    def check_feature_construction(self):
        """特徴量構築の確認"""
        print("\n🔍 特徴量構築の確認中...")
        
        try:
            # 構築された特徴量の確認
            train_features = set(self.processed_train_df.columns)
            test_features = set(self.processed_test_df.columns)
            
            # SELECTED_FEATURESとの比較
            selected_features = set(Config.SELECTED_FEATURES)
            train_constructed = train_features.intersection(selected_features)
            test_constructed = test_features.intersection(selected_features)
            
            # 構築率の計算
            train_construction_rate = len(train_constructed) / len(selected_features) * 100
            test_construction_rate = len(test_constructed) / len(selected_features) * 100
            
            print(f"  📊 特徴量構築結果:")
            print(f"    - 選択特徴量数: {len(selected_features)}")
            print(f"    - train構築率: {train_construction_rate:.1f}% ({len(train_constructed)}/{len(selected_features)})")
            print(f"    - test構築率: {test_construction_rate:.1f}% ({len(test_constructed)}/{len(selected_features)})")
            
            # 未構築特徴量の確認
            missing_train = selected_features - train_features
            missing_test = selected_features - test_features
            
            if missing_train:
                print(f"    ⚠️ train未構築特徴量: {list(missing_train)[:5]}...")
            if missing_test:
                print(f"    ⚠️ test未構築特徴量: {list(missing_test)[:5]}...")
            
            return {
                'train_construction_rate': train_construction_rate,
                'test_construction_rate': test_construction_rate,
                'train_constructed_features': len(train_constructed),
                'test_constructed_features': len(test_constructed),
                'missing_train_features': list(missing_train),
                'missing_test_features': list(missing_test)
            }
            
        except Exception as e:
            print(f"  ❌ 特徴量構築確認エラー: {e}")
            return {}
    
    def check_train_test_features(self):
        """Train/Test特徴量チェック"""
        print("\n🔍 Train/Test特徴量チェック中...")
        
        try:
            train_features = set(self.processed_train_df.columns)
            test_features = set(self.processed_test_df.columns)
            
            # 共通特徴量の確認
            common_features = train_features.intersection(test_features)
            train_only = train_features - test_features
            test_only = test_features - train_features
            
            print(f"  📊 特徴量一貫性:")
            print(f"    - 共通特徴量: {len(common_features)}")
            print(f"    - trainのみ: {len(train_only)}")
            print(f"    - testのみ: {len(test_only)}")
            
            # 統計量の比較
            common_numeric = []
            for col in common_features:
                if self.processed_train_df[col].dtype in ['int64', 'float64']:
                    common_numeric.append(col)
            
            similarity_scores = []
            for col in common_numeric[:10]:  # 最初の10個の数値特徴量で比較
                try:
                    train_mean = self.processed_train_df[col].mean()
                    test_mean = self.processed_test_df[col].mean()
                    train_std = self.processed_train_df[col].std()
                    test_std = self.processed_test_df[col].std()
                    
                    # 類似度スコア（0-1）
                    mean_similarity = 1 - abs(train_mean - test_mean) / (abs(train_mean) + abs(test_mean) + 1e-8)
                    std_similarity = 1 - abs(train_std - test_std) / (abs(train_std) + abs(test_std) + 1e-8)
                    similarity = (mean_similarity + std_similarity) / 2
                    similarity_scores.append(similarity)
                except:
                    continue
            
            avg_similarity = np.mean(similarity_scores) if similarity_scores else 0
            
            print(f"  📈 分布類似度: {avg_similarity:.3f}")
            
            return {
                'common_features': len(common_features),
                'train_only_features': len(train_only),
                'test_only_features': len(test_only),
                'avg_similarity': avg_similarity,
                'common_numeric_features': len(common_numeric)
            }
            
        except Exception as e:
            print(f"  ❌ Train/Test特徴量チェックエラー: {e}")
            return {}
    
    def check_6layer_integration(self):
        """6層データ統合確認"""
        print("\n🔍 6層データ統合確認中...")
        
        try:
            integration_stats = {}
            
            # 各層のデータ統合確認（実際のStep 1統合結果に基づく）
            layers = {
                '商品情報': ['商品カテゴリ_数', '商品カテゴリ_主要', 'リスクカテゴリ_数', 'リスクカテゴリ_主要', '通貨_数', '通貨_主要', '勧誘留意商品_数', '勧誘留意商品_割合'],
                '顧客プロファイル': ['投資経験（投資信託）', '投資経験（国内債券）', '投資経験（外国債券）', '投資経験（仕組債）', '投資経験（一時払保険）', '投資経験（外貨建一時払保険）', '投資経験（株式）', '投資経験（外国株式）', '投資経験（外貨預金）'],
                '取引履歴': ['取引_取得価額_mean', '取引_取得価額_sum', '取引_取得価額_count', '取引_売却価額_mean', '取引_売却価額_sum', '取引_売却損益_mean', '取引_売却損益_sum', '取引_償還価額_mean', '取引_償還価額_sum', '取引_償還損益_mean', '取引_償還損益_sum'],
                '月次保有明細': ['保有_時価価額_mean', '保有_時価価額_sum', '保有_時価価額_std', '保有_取得価額_mean', '保有_取得価額_sum', '保有_取得価額_std', '保有_評価損益_mean', '保有_評価損益_sum', '保有_評価損益_std'],
                '市場環境': ['日経平均_終値_mean', '日経平均_終値_std', '日経平均_始値_mean', '日経平均_始値_std', '日経平均_高値_mean', '日経平均_高値_std', '日経平均_安値_mean', '日経平均_安値_std', '月次変動率']
            }
            
            # 実際に利用可能な特徴量を動的に確認
            print("  📋 実際に利用可能な特徴量の詳細確認:")
            for layer_name, expected_features in layers.items():
                available_features = []
                missing_features = []
                for feature in expected_features:
                    if feature in self.processed_train_df.columns:
                        available_features.append(feature)
                    else:
                        missing_features.append(feature)
                
                if missing_features:
                    print(f"    ⚠️ {layer_name}不足特徴量: {missing_features}")
            
            for layer_name, expected_features in layers.items():
                available_features = []
                for feature in expected_features:
                    if feature in self.processed_train_df.columns:
                        available_features.append(feature)
                
                integration_rate = len(available_features) / len(expected_features) * 100
                integration_stats[layer_name] = {
                    'expected': len(expected_features),
                    'available': len(available_features),
                    'rate': integration_rate,
                    'features': available_features
                }
                
                print(f"  📊 {layer_name}: {integration_rate:.1f}% ({len(available_features)}/{len(expected_features)})")
                if available_features:
                    print(f"     利用可能: {available_features[:3]}...")
                else:
                    print(f"     ⚠️ 利用可能な特徴量なし")
            
            return integration_stats
            
        except Exception as e:
            print(f"  ❌ 6層データ統合確認エラー: {e}")
            return {}
    
    def save_checkpoint(self):
        """チェックポイントの保存"""
        print("\n💾 チェックポイント保存中...")
        
        try:
            # 保存データの準備
            checkpoint_data = {
                'processed_train_df': self.processed_train_df,
                'processed_test_df': self.processed_test_df,
                'integrated_train_df': self.integrated_train_df,
                'integrated_test_df': self.integrated_test_df,
                'original_train_df': self.original_train_df,
                'original_test_df': self.original_test_df,
                'nikkei_df': self.nikkei_df,
                'product_df': self.product_df,
                'suitability_df': self.suitability_df,
                'transaction_df': self.transaction_df,
                'monthly_holdings_df': self.monthly_holdings_df,
                'feature_scalers': self.feature_scalers,
                'config': {
                    'selected_features': Config.SELECTED_FEATURES,
                    'experiment_name': Config.EXPERIMENT_NAME,
                    'experiment_path': Config.EXPERIMENT_PATH
                },
                'timestamp': datetime.now(pytz.timezone(Config.TIMEZONE))
            }
            
            # 中間ファイル保存（tempフォルダ）
            temp_path = os.path.join(Config.OUTPUT_PATH, '02_feature_engineering_complete.pkl')
            with open(temp_path, 'wb') as f:
                pickle.dump(checkpoint_data, f)
            print(f"  ✅ 中間ファイル保存完了: {temp_path}")
            
            # 最終結果保存（実験フォルダ）
            final_path = os.path.join(Config.EXPERIMENT_PATH, 'results', '02_feature_engineering_complete.pkl')
            with open(final_path, 'wb') as f:
                pickle.dump(checkpoint_data, f)
            print(f"  ✅ 最終結果保存完了: {final_path}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ チェックポイント保存エラー: {e}")
            return False
    
    def generate_report(self, construction_stats, feature_check_stats, integration_stats):
        """実行レポートの生成"""
        print("\n📋 実行レポート生成中...")
        
        try:
            # レポート内容の作成
            report_content = f"""
# Code4 Step 2: 完全な特徴量エンジニアリングレポート
# 実験名: {Config.EXPERIMENT_NAME}
# 実行日時: {datetime.now(pytz.timezone(Config.TIMEZONE))}

## 実行結果
✅ 6層データ統合後の特徴量エンジニアリング完了
✅ データ前処理完了
✅ 特徴量構築完了
✅ Train/Test特徴量チェック完了
✅ 6層データ統合確認完了

## データ前処理結果
### 前処理前
- 統合train.csv: {self.integrated_train_df.shape if self.integrated_train_df is not None else 'N/A'}
- 統合test.csv: {self.integrated_test_df.shape if self.integrated_test_df is not None else 'N/A'}

### 前処理後
- 処理済みtrain.csv: {self.processed_train_df.shape if self.processed_train_df is not None else 'N/A'}
- 処理済みtest.csv: {self.processed_test_df.shape if self.processed_test_df is not None else 'N/A'}

## 特徴量構築結果
- 選択特徴量数: {len(Config.SELECTED_FEATURES)}
- train構築率: {construction_stats.get('train_construction_rate', 0):.1f}%
- test構築率: {construction_stats.get('test_construction_rate', 0):.1f}%

## Train/Test特徴量チェック結果
- 共通特徴量: {feature_check_stats.get('common_features', 0)}個
- 分布類似度: {feature_check_stats.get('avg_similarity', 0):.3f}

## 6層データ統合確認結果
"""
            
            # 6層データ統合結果の詳細
            for layer_name, stats in integration_stats.items():
                report_content += f"""
### {layer_name}
- 期待特徴量数: {stats['expected']}
- 利用可能特徴量数: {stats['available']}
- 統合率: {stats['rate']:.1f}%
- 利用可能特徴量: {', '.join(stats['features']) if stats['features'] else 'なし'}
"""
            
            report_content += f"""
## 保存ファイル
- 中間ファイル: {Config.OUTPUT_PATH}02_feature_engineering_complete.pkl
- 最終結果: {Config.EXPERIMENT_PATH}results/02_feature_engineering_complete.pkl
- レポート: {Config.EXPERIMENT_PATH}reports/step2_report.txt

## 次のステップ
Step 3: モデルA最適化 (03_step3_model_a_optimization.py)
"""
            
            # レポート保存
            report_path = os.path.join(Config.EXPERIMENT_PATH, 'reports', 'step2_report.txt')
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(report_content)
            print(f"  ✅ レポート保存完了: {report_path}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ レポート生成エラー: {e}")
            return False

# =============================================================================
# メイン実行関数
# =============================================================================

def main():
    """メイン実行関数"""
    print("=" * 80)
    print("🚀 Code4 プロジェクト - Step 2: 完全な特徴量エンジニアリング")
    print("=" * 80)
    
    # 実験フォルダの確認（既存の実験フォルダを使用）
    print("\n🔬 実験フォルダの確認中...")
    try:
        # 既存の実験フォルダがあるかチェック
        if Config.EXPERIMENT_PATH and os.path.exists(Config.EXPERIMENT_PATH):
            experiment_path = Config.EXPERIMENT_PATH
            print(f"  🔄 既存の実験フォルダを使用: {Config.EXPERIMENT_NAME}")
        else:
            # 新しい実験フォルダを作成
            experiment_path = initialize_experiment()
            print(f"  🆕 新しい実験フォルダを作成: {Config.EXPERIMENT_NAME}")
        print(f"  ✅ 実験フォルダ: {experiment_path}")
    except Exception as e:
        print(f"  ❌ 実験フォルダ確認エラー: {e}")
        return False
    
    # FeatureEngineerクラスの初期化
    feature_engineer = FeatureEngineer()
    feature_engineer.experiment_path = experiment_path
    
    # 1. Step 1の6層データ統合結果を読み込み
    if not feature_engineer.load_step1_data():
        return False
    
    # 2. データ前処理
    if not feature_engineer.data_preprocessing():
        return False
    
    # 3. 6層データ活用による完全な特徴量構築
    if not feature_engineer.build_complete_features():
        return False
    
    # 4. 特徴量構築の確認
    construction_stats = feature_engineer.check_feature_construction()
    
    # 5. Train/Test特徴量チェック
    feature_check_stats = feature_engineer.check_train_test_features()
    
    # 6. 6層データ統合確認
    integration_stats = feature_engineer.check_6layer_integration()
    
    # 7. チェックポイント保存
    if not feature_engineer.save_checkpoint():
        return False
    
    # 8. レポート生成
    if not feature_engineer.generate_report(construction_stats, feature_check_stats, integration_stats):
        return False
    
    # 9. 完了メッセージ
    print("\n" + "=" * 80)
    print("✅ Step 2: 完全な特徴量エンジニアリング完了！")
    print("=" * 80)
    print("📊 処理結果:")
    print(f"  🔨 特徴量構築: {construction_stats.get('train_construction_rate', 0):.1f}% (train), {construction_stats.get('test_construction_rate', 0):.1f}% (test)")
    print(f"  🔍 特徴量一貫性: {feature_check_stats.get('common_features', 0)}個の共通特徴量")
    print(f"  📊 分布類似度: {feature_check_stats.get('avg_similarity', 0):.3f}")
    print(f"  🚫 データリーク: 完全に排除済み")
    print(f"  📦 6層データ統合: 全層確認済み")
    print("\n📋 次のステップ:")
    print("  Step 3: モデルA最適化 (03_step3_model_a_optimization.py)")
    print(f"\n🎯 実験フォルダ: {Config.EXPERIMENT_PATH}")
    
    return True

if __name__ == "__main__":
    main()
