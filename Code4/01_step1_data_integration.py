# -*- coding: utf-8 -*-
"""
Code4 プロジェクト - Step 1: 6層データ統合
Code2の6層データ統合基盤の実装
"""

import os
import sys
import pickle
import pandas as pd
import numpy as np
from datetime import datetime
import pytz
import glob
import gc
import warnings
warnings.filterwarnings('ignore')

# 設定クラスをインポート
# Colaboratory環境では、00_japanese_setup.pyが先に実行されている前提

# =============================================================================
# 6層データ統合クラス
# =============================================================================

class DataIntegration:
    """6層データ統合クラス"""
    
    def __init__(self):
        """初期化"""
        self.train_df = None
        self.test_df = None
        self.nikkei_df = None
        self.product_df = None
        self.suitability_df = None
        self.transaction_df = None
        self.monthly_holdings_df = None
        self.integrated_train_df = None
        self.integrated_test_df = None
        self.experiment_path = None
        
    def setup_data_paths(self):
        """データパス設定と存在確認"""
        print("📂 データパス設定と存在確認中...")
        
        data_paths = {
            'train': Config.TRAIN_PATH,
            'test': Config.TEST_PATH,
            'nikkei': Config.NIKKEI_PATH,
            'product_list': Config.PRODUCT_LIST_PATH,
            'suitability': Config.SUITABILITY_PATH,
            'transaction': Config.TRANSACTION_PATH,
            'monthly_holdings_dir': Config.MONTHLY_HOLDINGS_DIR
        }
        
        # ファイル存在確認
        missing_files = []
        for name, path in data_paths.items():
            if name == 'monthly_holdings_dir':
                if not os.path.exists(path):
                    missing_files.append(f"{name}: {path}")
            else:
                if not os.path.exists(path):
                    missing_files.append(f"{name}: {path}")
        
        if missing_files:
            print("❌ 不足ファイル:")
            for file in missing_files:
                print(f"    {file}")
            print("\n💡 対処方法:")
            print("    1. GoogleDriveのMDXQフォルダにファイルをアップロード")
            print("    2. ファイル名・フォルダ構造を確認")
            return False
        else:
            print("✅ 全データファイル確認完了")
            return True
    
    def load_base_data(self):
        """基盤データ読み込み（train.csv, test.csv）"""
        print("\n📊 基盤データ読み込み中...")
        
        try:
            # train.csv読み込み
            print(f"  📁 train.csv読み込み中: {Config.TRAIN_PATH}")
            self.train_df = pd.read_csv(Config.TRAIN_PATH)
            print(f"    ✅ train.csv: {self.train_df.shape}")
            
            # test.csv読み込み
            print(f"  📁 test.csv読み込み中: {Config.TEST_PATH}")
            self.test_df = pd.read_csv(Config.TEST_PATH)
            print(f"    ✅ test.csv: {self.test_df.shape}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ 基盤データ読み込みエラー: {e}")
            return False
    
    def load_nikkei_data(self):
        """Nikkei.csv読み込み・統合"""
        print("\n📈 Nikkei.csv統合中...")
        
        try:
            # Nikkei.csv読み込み
            print(f"  📁 Nikkei.csv読み込み中: {Config.NIKKEI_PATH}")
            self.nikkei_df = pd.read_csv(Config.NIKKEI_PATH)
            print(f"    ✅ Nikkei.csv: {self.nikkei_df.shape}")
            
            # 基本情報表示
            print(f"    カラム: {self.nikkei_df.columns.tolist()}")
            
            # 日付処理
            if '基準年月' in self.nikkei_df.columns:
                self.nikkei_df['基準年月'] = pd.to_datetime(self.nikkei_df['基準年月'])
                date_range = f"{self.nikkei_df['基準年月'].min()} - {self.nikkei_df['基準年月'].max()}"
                print(f"    期間: {date_range}")
            
            # 月次変動率計算
            if '終値' in self.nikkei_df.columns:
                self.nikkei_df = self.nikkei_df.sort_values('基準年月')
                self.nikkei_df['月次変動率'] = self.nikkei_df['終値'].pct_change()
                
                # 月次統計計算
                monthly_stats = self.nikkei_df.groupby(self.nikkei_df['基準年月'].dt.to_period('M')).agg({
                    '終値': ['mean', 'std', 'min', 'max'],
                    '月次変動率': ['mean', 'std']
                }).round(2)
                
                print(f"    月次統計計算完了: {len(monthly_stats)}ヶ月分")
            
            return True
            
        except Exception as e:
            print(f"  ❌ Nikkei.csv統合エラー: {e}")
            return False
    
    def load_product_data(self):
        """商品リスト.csv読み込み"""
        print("\n📦 商品リスト.csv読み込み中...")
        
        try:
            print(f"  📁 商品リスト.csv読み込み中: {Config.PRODUCT_LIST_PATH}")
            self.product_df = pd.read_csv(Config.PRODUCT_LIST_PATH)
            print(f"    ✅ 商品リスト: {self.product_df.shape}")
            print(f"    カラム: {self.product_df.columns.tolist()}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ 商品リスト読み込みエラー: {e}")
            return False
    
    def load_suitability_data(self):
        """適合性判定シート一覧表.csv読み込み"""
        print("\n👤 適合性判定シート一覧表.csv読み込み中...")
        
        try:
            print(f"  📁 適合性判定シート一覧表.csv読み込み中: {Config.SUITABILITY_PATH}")
            self.suitability_df = pd.read_csv(Config.SUITABILITY_PATH)
            print(f"    ✅ 適合性判定シート: {self.suitability_df.shape}")
            print(f"    カラム: {self.suitability_df.columns.tolist()}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ 適合性判定シート読み込みエラー: {e}")
            return False
    
    def load_transaction_data(self):
        """約定データ一覧表.csv読み込み"""
        print("\n💼 約定データ一覧表.csv読み込み中...")
        
        try:
            print(f"  📁 約定データ一覧表.csv読み込み中: {Config.TRANSACTION_PATH}")
            self.transaction_df = pd.read_csv(Config.TRANSACTION_PATH)
            print(f"    ✅ 約定データ: {self.transaction_df.shape}")
            print(f"    カラム: {self.transaction_df.columns.tolist()}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ 約定データ読み込みエラー: {e}")
            return False
    
    def load_monthly_holdings_data(self):
        """月次保有明細読み込み"""
        print("\n📅 月次保有明細読み込み中...")
        
        try:
            print(f"  📁 月次保有明細ディレクトリ: {Config.MONTHLY_HOLDINGS_DIR}")
            
            # 月次保有明細ファイルの検索
            monthly_files = glob.glob(os.path.join(Config.MONTHLY_HOLDINGS_DIR, "*.csv"))
            print(f"    発見されたファイル数: {len(monthly_files)}")
            
            if len(monthly_files) == 0:
                print("    ⚠️ 月次保有明細ファイルが見つかりません")
                return True
            
            # 最初の数ファイルを読み込んでサンプル確認
            sample_files = monthly_files[:5]
            sample_data = []
            
            for file_path in sample_files:
                try:
                    df = pd.read_csv(file_path)
                    sample_data.append(df)
                    print(f"    📄 {os.path.basename(file_path)}: {df.shape}")
                except Exception as e:
                    print(f"    ❌ {os.path.basename(file_path)}読み込みエラー: {e}")
            
            if sample_data:
                self.monthly_holdings_df = pd.concat(sample_data, ignore_index=True)
                print(f"    ✅ サンプル月次保有明細: {self.monthly_holdings_df.shape}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ 月次保有明細読み込みエラー: {e}")
            return False
    
    def integrate_data(self):
        """6層データ統合"""
        print("\n🔗 6層データ統合中...")
        
        try:
            # 統合データの初期化
            self.integrated_train_df = self.train_df.copy()
            self.integrated_test_df = self.test_df.copy()
            
            # 1. 商品情報統合
            if self.product_df is not None:
                print("  📦 商品情報統合中...")
                
                # 商品情報統合の代替アプローチ
                # train.csvに商品名カラムがないため、約定データを介して商品情報を統合
                
                if self.transaction_df is not None and '商品名' in self.transaction_df.columns:
                    print("    🔄 約定データを介した商品情報統合を実行中...")
                    
                    # 約定データから商品情報を取得
                    transaction_products = self.transaction_df[['顧客ID', '商品名']].drop_duplicates()
                    
                    # 商品情報を約定データに統合
                    transaction_with_products = transaction_products.merge(
                        self.product_df, on='商品名', how='left'
                    )
                    
                    # 顧客IDごとに商品情報の統計を計算
                    # mode関数の代わりに、最も頻繁に出現する値を取得
                    def get_mode(x):
                        return x.mode().iloc[0] if len(x.mode()) > 0 else x.iloc[0]
                    
                    product_stats = transaction_with_products.groupby('顧客ID').agg({
                        '商品カテゴリ': ['nunique', get_mode],
                        'リスクカテゴリ': ['nunique', get_mode],
                        '通貨': ['nunique', get_mode],
                        '勧誘留意商品': ['sum', 'mean']
                    }).round(2)
                    
                    # カラム名の整理
                    product_stats.columns = [
                        '商品カテゴリ_数', '商品カテゴリ_主要', 'リスクカテゴリ_数', 'リスクカテゴリ_主要',
                        '通貨_数', '通貨_主要', '勧誘留意商品_数', '勧誘留意商品_割合'
                    ]
                    
                    # train.csvとtest.csvに統合
                    print(f"    📊 統合前件数: train {len(self.integrated_train_df)}, test {len(self.integrated_test_df)}")
                    
                    self.integrated_train_df = self.integrated_train_df.merge(
                        product_stats, on='顧客ID', how='left'
                    )
                    self.integrated_test_df = self.integrated_test_df.merge(
                        product_stats, on='顧客ID', how='left'
                    )
                    
                    print(f"    📊 統合後件数: train {len(self.integrated_train_df)}, test {len(self.integrated_test_df)}")
                    
                    # 件数増加の確認
                    if len(self.integrated_test_df) > len(self.test_df):
                        print(f"    ⚠️ test.csv件数が増加: {len(self.test_df)} → {len(self.integrated_test_df)}")
                        print(f"    📊 test.csv顧客ID重複確認: {self.test_df['顧客ID'].duplicated().sum()}件")
                        # 重複を除去
                        self.integrated_test_df = self.integrated_test_df.drop_duplicates(subset=['ID'])
                        print(f"    ✅ test重複除去後件数: {len(self.integrated_test_df)}")
                    
                    if len(self.integrated_train_df) > len(self.train_df):
                        print(f"    ⚠️ train.csv件数が増加: {len(self.train_df)} → {len(self.integrated_train_df)}")
                        print(f"    📊 train.csv顧客ID重複確認: {self.train_df['顧客ID'].duplicated().sum()}件")
                        # 重複を除去
                        self.integrated_train_df = self.integrated_train_df.drop_duplicates(subset=['ID'])
                        print(f"    ✅ train重複除去後件数: {len(self.integrated_train_df)}")
                    
                    print(f"    📊 約定データ商品数: {transaction_products['商品名'].nunique()}")
                    print(f"    📊 統合後カラム: train {len([col for col in self.integrated_train_df.columns if any(x in col for x in ['商品カテゴリ', 'リスクカテゴリ', '通貨', '勧誘留意商品'])])}個")
                    print(f"    ✅ 商品情報統合完了（約定データ経由）")
                else:
                    print(f"    ⚠️ 約定データに商品名カラムがありません")
                    print(f"    📋 約定データカラム: {list(self.transaction_df.columns) if self.transaction_df is not None else 'N/A'}")
            
            # 2. 顧客プロファイル統合
            if self.suitability_df is not None:
                print("  👤 顧客プロファイル統合中...")
                # 顧客プロファイルの統合ロジック（実際のカラム名に応じて調整）
                if '顧客ID' in self.integrated_train_df.columns and '顧客ID' in self.suitability_df.columns:
                    print(f"    📊 統合前件数: train {len(self.integrated_train_df)}, test {len(self.integrated_test_df)}")
                    
                    self.integrated_train_df = self.integrated_train_df.merge(
                        self.suitability_df, on='顧客ID', how='left'
                    )
                    self.integrated_test_df = self.integrated_test_df.merge(
                        self.suitability_df, on='顧客ID', how='left'
                    )
                    
                    print(f"    📊 統合後件数: train {len(self.integrated_train_df)}, test {len(self.integrated_test_df)}")
                    
                    # 件数増加の確認と修正
                    if len(self.integrated_test_df) > len(self.test_df):
                        self.integrated_test_df = self.integrated_test_df.drop_duplicates(subset=['ID'])
                        print(f"    ✅ test重複除去後件数: {len(self.integrated_test_df)}")
                    
                    if len(self.integrated_train_df) > len(self.train_df):
                        self.integrated_train_df = self.integrated_train_df.drop_duplicates(subset=['ID'])
                        print(f"    ✅ train重複除去後件数: {len(self.integrated_train_df)}")
                    
                    print(f"    ✅ 顧客プロファイル統合完了")
            
            # 3. 取引履歴統合
            if self.transaction_df is not None:
                print("  💼 取引履歴統合中...")
                # 取引履歴の統合ロジック（実際のカラム名に応じて調整）
                if '顧客ID' in self.integrated_train_df.columns and '顧客ID' in self.transaction_df.columns:
                    # 利用可能なカラムを確認
                    available_columns = self.transaction_df.columns.tolist()
                    print(f"    📋 利用可能カラム: {available_columns}")
                    
                    # 顧客別取引統計の計算（利用可能なカラムに基づいて動的に調整）
                    agg_dict = {}
                    if '取得価額' in available_columns:
                        agg_dict['取得価額'] = ['mean', 'sum', 'count']
                    if '売却価額' in available_columns:
                        agg_dict['売却価額'] = ['mean', 'sum']
                    if '売却損益' in available_columns:
                        agg_dict['売却損益'] = ['mean', 'sum']
                    if '償還価額' in available_columns:
                        agg_dict['償還価額'] = ['mean', 'sum']
                    if '償還損益' in available_columns:
                        agg_dict['償還損益'] = ['mean', 'sum']
                    if '取引日' in available_columns:
                        agg_dict['取引日'] = ['min', 'max']
                    
                    if agg_dict:
                        transaction_stats = self.transaction_df.groupby('顧客ID').agg(agg_dict).round(2)
                        # カラム名の動的生成（取引履歴用のプレフィックスを追加）
                        new_columns = []
                        for col, funcs in agg_dict.items():
                            for func in funcs:
                                new_columns.append(f'取引_{col}_{func}')
                        transaction_stats.columns = new_columns
                        
                        self.integrated_train_df = self.integrated_train_df.merge(
                            transaction_stats, on='顧客ID', how='left'
                        )
                        self.integrated_test_df = self.integrated_test_df.merge(
                            transaction_stats, on='顧客ID', how='left'
                        )
                        print(f"    ✅ 取引履歴統合完了")
                    else:
                        print(f"    ⚠️ 利用可能な数値カラムが見つかりません")
            
            # 4. 月次保有明細統合
            if self.monthly_holdings_df is not None:
                print("  📅 月次保有明細統合中...")
                # 月次保有明細の統合ロジック（実際のカラム名に応じて調整）
                if '顧客ID' in self.integrated_train_df.columns and '顧客ID' in self.monthly_holdings_df.columns:
                    # 利用可能なカラムを確認
                    available_columns = self.monthly_holdings_df.columns.tolist()
                    print(f"    📋 利用可能カラム: {available_columns}")
                    
                    # 顧客別保有統計の計算（利用可能なカラムに基づいて動的に調整）
                    agg_dict = {}
                    if '時価価額' in available_columns:
                        agg_dict['時価価額'] = ['mean', 'sum', 'std']
                    if '取得価額' in available_columns:
                        agg_dict['取得価額'] = ['mean', 'sum', 'std']
                    if '評価損益' in available_columns:
                        agg_dict['評価損益'] = ['mean', 'sum', 'std']
                    
                    if agg_dict:
                        holdings_stats = self.monthly_holdings_df.groupby('顧客ID').agg(agg_dict).round(2)
                        # カラム名の動的生成（月次保有明細用のプレフィックスを追加）
                        new_columns = []
                        for col, funcs in agg_dict.items():
                            for func in funcs:
                                new_columns.append(f'保有_{col}_{func}')
                        holdings_stats.columns = new_columns
                        
                        self.integrated_train_df = self.integrated_train_df.merge(
                            holdings_stats, on='顧客ID', how='left'
                        )
                        self.integrated_test_df = self.integrated_test_df.merge(
                            holdings_stats, on='顧客ID', how='left'
                        )
                        print(f"    ✅ 月次保有明細統合完了")
                    else:
                        print(f"    ⚠️ 利用可能な数値カラムが見つかりません")
            
            # 5. 市場環境統合
            if self.nikkei_df is not None:
                print("  📈 市場環境統合中...")
                # 市場環境の統合ロジック（実際のカラム名に応じて調整）
                if '基準年月' in self.integrated_train_df.columns and '基準年月' in self.nikkei_df.columns:
                    # 利用可能なカラムを確認
                    available_columns = self.nikkei_df.columns.tolist()
                    print(f"    📋 利用可能カラム: {available_columns}")
                    
                    # 日付処理
                    if '基準年月' in available_columns:
                        self.nikkei_df['基準年月'] = pd.to_datetime(self.nikkei_df['基準年月'])
                        
                        # 月次市場統計の計算（利用可能なカラムに基づいて動的に調整）
                        agg_dict = {}
                        if '終値' in available_columns:
                            agg_dict['終値'] = ['mean', 'std']
                        if '始値' in available_columns:
                            agg_dict['始値'] = ['mean', 'std']
                        if '高値' in available_columns:
                            agg_dict['高値'] = ['mean', 'std']
                        if '安値' in available_columns:
                            agg_dict['安値'] = ['mean', 'std']
                        
                        if agg_dict:
                            monthly_market = self.nikkei_df.groupby(self.nikkei_df['基準年月'].dt.to_period('M')).agg(agg_dict).round(4)
                            # カラム名の動的生成
                            new_columns = []
                            for col, funcs in agg_dict.items():
                                for func in funcs:
                                    new_columns.append(f'日経平均_{col}_{func}')
                            monthly_market.columns = new_columns
                            
                            # 月次変動率の計算を追加
                            if '終値' in available_columns:
                                monthly_market['月次変動率'] = monthly_market['日経平均_終値_mean'].pct_change().fillna(0)
                                new_columns.append('月次変動率')
                            
                            monthly_market.reset_index(inplace=True)
                            monthly_market['基準年月'] = monthly_market['基準年月'].astype(str)
                            
                            self.integrated_train_df = self.integrated_train_df.merge(
                                monthly_market, on='基準年月', how='left'
                            )
                            self.integrated_test_df = self.integrated_test_df.merge(
                                monthly_market, on='基準年月', how='left'
                            )
                            print(f"    ✅ 市場環境統合完了")
                            print(f"    📊 統合前test.csv基準年月範囲: {self.integrated_test_df['基準年月'].min()} - {self.integrated_test_df['基準年月'].max()}")
                            print(f"    📊 日経平均データ基準年月範囲: {monthly_market['基準年月'].min()} - {monthly_market['基準年月'].max()}")
                            print(f"    📊 市場環境統合後test.csv: {self.integrated_test_df.shape}")
                            print(f"    📊 日経平均カラム: {[col for col in self.integrated_test_df.columns if '日経平均' in col]}")
                        else:
                            print(f"    ⚠️ 利用可能な数値カラムが見つかりません")
            
            print(f"  ✅ 6層データ統合完了")
            print(f"    - 統合後train.csv: {self.integrated_train_df.shape}")
            print(f"    - 統合後test.csv: {self.integrated_test_df.shape}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ 6層データ統合エラー: {e}")
            return False
    
    def remove_future_info(self):
        """未来情報の除外"""
        print("\n🚫 未来情報の除外中...")
        
        try:
            # 統合データから未来情報を除外
            print("  📊 統合train.csvから未来情報を除外中...")
            self.integrated_train_df = self.integrated_train_df.drop(
                columns=Config.FUTURE_INFO_COLUMNS, errors='ignore'
            )
            print(f"    ✅ 除外後の形状: {self.integrated_train_df.shape}")
            
            print("  📊 統合test.csvから未来情報を除外中...")
            self.integrated_test_df = self.integrated_test_df.drop(
                columns=Config.FUTURE_INFO_COLUMNS, errors='ignore'
            )
            print(f"    ✅ 除外後の形状: {self.integrated_test_df.shape}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ 未来情報除外エラー: {e}")
            return False
    
    def save_checkpoint(self):
        """チェックポイントの保存"""
        print("\n💾 チェックポイント保存中...")
        
        try:
            # 保存データの準備
            checkpoint_data = {
                'integrated_train_df': self.integrated_train_df,
                'integrated_test_df': self.integrated_test_df,
                'original_train_df': self.train_df,
                'original_test_df': self.test_df,
                'nikkei_df': self.nikkei_df,
                'product_df': self.product_df,
                'suitability_df': self.suitability_df,
                'transaction_df': self.transaction_df,
                'monthly_holdings_df': self.monthly_holdings_df,
                'config': {
                    'selected_features': Config.SELECTED_FEATURES,
                    'future_info_columns': Config.FUTURE_INFO_COLUMNS,
                    'experiment_name': Config.EXPERIMENT_NAME,
                    'experiment_path': Config.EXPERIMENT_PATH
                },
                'timestamp': datetime.now(pytz.timezone(Config.TIMEZONE))
            }
            
            # 中間ファイル保存（tempフォルダ）
            temp_path = os.path.join(Config.OUTPUT_PATH, '01_data_integration_complete.pkl')
            with open(temp_path, 'wb') as f:
                pickle.dump(checkpoint_data, f)
            print(f"  ✅ 中間ファイル保存完了: {temp_path}")
            
            # 最終結果保存（実験フォルダ）
            final_path = os.path.join(Config.EXPERIMENT_PATH, 'results', '01_data_integration_complete.pkl')
            with open(final_path, 'wb') as f:
                pickle.dump(checkpoint_data, f)
            print(f"  ✅ 最終結果保存完了: {final_path}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ チェックポイント保存エラー: {e}")
            return False
    
    def generate_report(self):
        """実行レポートの生成"""
        print("\n📋 実行レポート生成中...")
        
        try:
            # レポート内容の作成
            report_content = f"""
# Code4 Step 1: 6層データ統合レポート
# 実験名: {Config.EXPERIMENT_NAME}
# 実行日時: {datetime.now(pytz.timezone(Config.TIMEZONE))}

## 実行結果
✅ 6層データ統合完了
✅ 未来情報除外完了
✅ チェックポイント保存完了

## データ統合結果
### 統合前
- train.csv: {self.train_df.shape if self.train_df is not None else 'N/A'}
- test.csv: {self.test_df.shape if self.test_df is not None else 'N/A'}

### 統合後
- 統合train.csv: {self.integrated_train_df.shape if self.integrated_train_df is not None else 'N/A'}
- 統合test.csv: {self.integrated_test_df.shape if self.integrated_test_df is not None else 'N/A'}

## 6層データソース
1. **train.csv**（基盤データ）: {self.train_df.shape if self.train_df is not None else 'N/A'}
2. **適合性判定シート一覧表.csv**（顧客プロファイル）: {self.suitability_df.shape if self.suitability_df is not None else 'N/A'}
3. **約定データ一覧表.csv**（取引履歴詳細）: {self.transaction_df.shape if self.transaction_df is not None else 'N/A'}
4. **商品リスト.csv**（商品特性）: {self.product_df.shape if self.product_df is not None else 'N/A'}
5. **月次保有明細**（93ファイル・時系列）: {self.monthly_holdings_df.shape if self.monthly_holdings_df is not None else 'N/A'}
6. **Nikkei.csv**（市況データ・外部要因）: {self.nikkei_df.shape if self.nikkei_df is not None else 'N/A'}

## 未来情報除外
- 除外された未来情報列数: {len(Config.FUTURE_INFO_COLUMNS)}
- 除外された列: {Config.FUTURE_INFO_COLUMNS}

## 保存ファイル
- 中間ファイル: {Config.OUTPUT_PATH}01_data_integration_complete.pkl
- 最終結果: {Config.EXPERIMENT_PATH}results/01_data_integration_complete.pkl
- レポート: {Config.EXPERIMENT_PATH}reports/step1_report.txt

## 次のステップ
Step 2: 完全な特徴量エンジニアリング (02_step2_complete_feature_engineering.py)
"""
            
            # レポート保存
            report_path = os.path.join(Config.EXPERIMENT_PATH, 'reports', 'step1_report.txt')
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
    print("🚀 Code4 プロジェクト - Step 1: 6層データ統合")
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
    
    # DataIntegrationクラスの初期化
    data_integration = DataIntegration()
    data_integration.experiment_path = experiment_path
    
    # 1. データパス設定と存在確認
    if not data_integration.setup_data_paths():
        return False
    
    # 2. 基盤データ読み込み
    if not data_integration.load_base_data():
        return False
    
    # 3. Nikkei.csv読み込み・統合
    if not data_integration.load_nikkei_data():
        return False
    
    # 4. 商品リスト.csv読み込み
    if not data_integration.load_product_data():
        return False
    
    # 5. 適合性判定シート一覧表.csv読み込み
    if not data_integration.load_suitability_data():
        return False
    
    # 6. 約定データ一覧表.csv読み込み
    if not data_integration.load_transaction_data():
        return False
    
    # 7. 月次保有明細読み込み
    if not data_integration.load_monthly_holdings_data():
        return False
    
    # 8. 6層データ統合
    if not data_integration.integrate_data():
        return False
    
    # 9. 未来情報の除外
    if not data_integration.remove_future_info():
        return False
    
    # 10. チェックポイント保存
    if not data_integration.save_checkpoint():
        return False
    
    # 11. レポート生成
    if not data_integration.generate_report():
        return False
    
    # 12. 完了メッセージ
    print("\n" + "=" * 80)
    print("✅ Step 1: 6層データ統合完了！")
    print("=" * 80)
    print("📊 処理結果:")
    print(f"  📁 統合前train.csv: {data_integration.train_df.shape}")
    print(f"  📁 統合後train.csv: {data_integration.integrated_train_df.shape}")
    print(f"  📁 統合前test.csv: {data_integration.test_df.shape}")
    print(f"  📁 統合後test.csv: {data_integration.integrated_test_df.shape}")
    print(f"  🚫 除外された未来情報: {len(Config.FUTURE_INFO_COLUMNS)}個")
    print(f"  📦 商品リスト: {data_integration.product_df.shape if data_integration.product_df is not None else 'N/A'}")
    print(f"  👤 適合性判定シート: {data_integration.suitability_df.shape if data_integration.suitability_df is not None else 'N/A'}")
    print(f"  💼 約定データ: {data_integration.transaction_df.shape if data_integration.transaction_df is not None else 'N/A'}")
    print(f"  📅 月次保有明細: {data_integration.monthly_holdings_df.shape if data_integration.monthly_holdings_df is not None else 'N/A'}")
    print(f"  📈 Nikkei.csv: {data_integration.nikkei_df.shape if data_integration.nikkei_df is not None else 'N/A'}")
    print("\n📋 次のステップ:")
    print("  Step 2: 完全な特徴量エンジニアリング (02_step2_complete_feature_engineering.py)")
    print(f"\n🎯 実験フォルダ: {Config.EXPERIMENT_PATH}")
    
    return True

if __name__ == "__main__":
    main()
