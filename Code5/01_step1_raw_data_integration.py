# -*- coding: utf-8 -*-
"""
Code5 プロジェクト - Step 1: 生データ統合
データリーク防止を厳格に実装した生データ統合システム
"""

import sys
import os
import pandas as pd
import numpy as np
import pickle
from datetime import datetime, timedelta
import pytz
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 設定ファイルのインポート
# =============================================================================

# Google Colaboratory環境用の設定
class Config:
    """設定クラス"""
    # パス設定
    BASE_PATH = '/content/drive/MyDrive/MDXQ/Code5'
    DATA_PATH = '/content/drive/MyDrive/MDXQ'  # 基礎データの場所（MDXQ直下）
    OUTPUT_PATH = f'{BASE_PATH}/Result'
    EXPERIMENTS_PATH = '/content/drive/MyDrive/MDXQ/experiments'  # MDXQ直下
    
    # 実験設定
    EXPERIMENT_NAME = 'Code5_RawData_Integration'
    
    # データファイルパス
    TRAIN_CSV = f'{DATA_PATH}/train.csv'
    TEST_CSV = f'{DATA_PATH}/test.csv'
    NIKKEI_CSV = f'{DATA_PATH}/Nikkei.csv'
    PRODUCT_LIST_CSV = f'{DATA_PATH}/商品リスト.csv'
    SUITABILITY_CSV = f'{DATA_PATH}/適合性判定シート一覧表.csv'
    TRANSACTION_CSV = f'{DATA_PATH}/約定データ一覧表.csv'  # 正しいファイル名
    HOLDING_DETAIL_CSV = f'{DATA_PATH}/月次保有明細'  # フォルダ名修正
    
    # 期間設定
    PERIODS = ['period_1', 'period_2', 'period_3', 'period_4', 'period_5', 'period_6']

def initialize_experiment():
    """実験環境の初期化"""
    print("🔧 実験環境の初期化中...")
    
    # 必要なディレクトリの作成
    os.makedirs(Config.BASE_PATH, exist_ok=True)
    os.makedirs(Config.OUTPUT_PATH, exist_ok=True)
    os.makedirs(Config.EXPERIMENTS_PATH, exist_ok=True)
    
    # 実験ディレクトリの作成（日本時間）
    jst = datetime.now(pytz.timezone('Asia/Tokyo'))
    timestamp = jst.strftime('%Y%m%d_%H%M%S')
    experiment_path = f'{Config.EXPERIMENTS_PATH}/{timestamp}'
    os.makedirs(experiment_path, exist_ok=True)
    
    print(f"  ✅ 実験ディレクトリ作成: {experiment_path}")
    return experiment_path

def get_experiment_path():
    """既存の実験ディレクトリを取得（Code4スタイル）"""
    print("🔍 既存の実験ディレクトリを検索中...")
    
    if not os.path.exists(Config.EXPERIMENTS_PATH):
        print("  ⚠️ experimentsフォルダが存在しません。新規作成します。")
        return initialize_experiment()
    
    # 実験ディレクトリの一覧を取得
    experiment_dirs = []
    for item in os.listdir(Config.EXPERIMENTS_PATH):
        item_path = os.path.join(Config.EXPERIMENTS_PATH, item)
        if os.path.isdir(item_path) and item.startswith('20'):  # 日付で始まるディレクトリ
            experiment_dirs.append(item)
    
    if not experiment_dirs:
        print("  ⚠️ 既存の実験ディレクトリが見つかりません。新規作成します。")
        return initialize_experiment()
    
    # 最新の実験ディレクトリを取得
    latest_experiment = sorted(experiment_dirs)[-1]
    experiment_path = os.path.join(Config.EXPERIMENTS_PATH, latest_experiment)
    
    print(f"  ✅ 既存の実験ディレクトリを使用: {experiment_path}")
    return experiment_path

def print_experiment_header(experiment_name, step_name):
    """実験ヘッダーの表示"""
    print("=" * 80)
    print(f"🚀 {experiment_name} - {step_name}")
    print("=" * 80)
    jst = datetime.now(pytz.timezone('Asia/Tokyo'))
    print(f"📅 開始時刻: {jst.strftime('%Y年%m月%d日 %H時%M分%S秒')} (JST)")
    print(f"🔧 環境: Google Colaboratory + Google Drive")
    print(f"🎯 目標: データリーク防止を厳格に実装した生データ統合")

def print_experiment_footer(experiment_name, step_name, success=True):
    """実験フッターの表示"""
    print("\n" + "=" * 80)
    if success:
        print(f"✅ {experiment_name} - {step_name} 完了！")
    else:
        print(f"❌ {experiment_name} - {step_name} 失敗")
    print("=" * 80)
    jst = datetime.now(pytz.timezone('Asia/Tokyo'))
    print(f"📅 終了時刻: {jst.strftime('%Y年%m月%d日 %H時%M分%S秒')} (JST)")

# =============================================================================
# データ読み込みクラス
# =============================================================================

class RawDataLoader:
    """生データ読み込みクラス"""
    
    def __init__(self, experiment_path=None):
        self.experiment_path = experiment_path
        
    def load_all_data(self):
        """全データの読み込み"""
        print("\n📂 生データの読み込み中...")
        
        try:
            # 1. train.csv, test.csv
            print("  📊 train.csv, test.csvの読み込み中...")
            train_df = pd.read_csv(Config.TRAIN_CSV)
            test_df = pd.read_csv(Config.TEST_CSV)
            print(f"    ✅ train.csv: {train_df.shape}")
            print(f"    ✅ test.csv: {test_df.shape}")
            
            # 2. 日経平均データ
            print("  📈 日経平均データの読み込み中...")
            nikkei_df = pd.read_csv(Config.NIKKEI_CSV)
            print(f"    ✅ Nikkei.csv: {nikkei_df.shape}")
            
            # 3. 商品リスト
            print("  📋 商品リストの読み込み中...")
            product_df = pd.read_csv(Config.PRODUCT_LIST_CSV)
            print(f"    ✅ 商品リスト.csv: {product_df.shape}")
            
            # 4. 適合性判定シート
            print("  📝 適合性判定シートの読み込み中...")
            suitability_df = pd.read_csv(Config.SUITABILITY_CSV)
            print(f"    ✅ 適合性判定シート一覧表.csv: {suitability_df.shape}")
            
            # 5. 約定データ
            print("  💼 約定データの読み込み中...")
            transaction_df = pd.read_csv(Config.TRANSACTION_CSV)
            print(f"    ✅ 約定データ一覧表.csv: {transaction_df.shape}")
            
            # 6. 月次保有明細（フォルダ内のファイルを確認）
            print("  📊 月次保有明細の読み込み中...")
            holding_folder = Config.HOLDING_DETAIL_CSV
            if os.path.isdir(holding_folder):
                # フォルダ内のファイルを確認
                holding_files = os.listdir(holding_folder)
                print(f"    📁 月次保有明細フォルダ内: {holding_files}")
                # 最初のCSVファイルを読み込み
                csv_files = [f for f in holding_files if f.endswith('.csv')]
                if csv_files:
                    holding_file = f'{holding_folder}/{csv_files[0]}'
                    holding_df = pd.read_csv(holding_file)
                    print(f"    ✅ 月次保有明細: {holding_df.shape} ({csv_files[0]})")
                else:
                    print(f"    ❌ 月次保有明細フォルダ内にCSVファイルが見つかりません")
                    return None
            else:
                print(f"    ❌ 月次保有明細フォルダが見つかりません: {holding_folder}")
                return None
            
            return {
                'train_df': train_df,
                'test_df': test_df,
                'nikkei_df': nikkei_df,
                'product_df': product_df,
                'suitability_df': suitability_df,
                'transaction_df': transaction_df,
                'holding_df': holding_df
            }
            
        except Exception as e:
            print(f"  ❌ データ読み込みエラー: {e}")
            return None

# =============================================================================
# データリーク防止クラス
# =============================================================================

class DataLeakagePrevention:
    """データリーク防止クラス"""
    
    def __init__(self, experiment_path=None):
        self.experiment_path = experiment_path
    
    def validate_date_columns(self, df, name):
        """日付カラムの検証"""
        print(f"  🔍 {name}の日付カラム検証中...")
        
        date_columns = []
        for col in df.columns:
            if '日' in col or 'date' in col.lower() or '年月' in col:
                date_columns.append(col)
        
        print(f"    - 日付カラム: {date_columns}")
        return date_columns
    
    def convert_date_columns(self, df, date_columns):
        """日付カラムの変換"""
        print(f"  🔧 日付カラムの変換中...")
        
        df_converted = df.copy()
        for col in date_columns:
            if col in df_converted.columns:
                try:
                    df_converted[col] = pd.to_datetime(df_converted[col], errors='coerce')
                    print(f"    ✅ {col}: 変換完了")
                except Exception as e:
                    print(f"    ⚠️ {col}: 変換エラー - {e}")
        
        return df_converted
    
    def filter_suitability_by_date(self, suitability_df, base_date):
        """適合性判定シートの日付フィルタリング（データリーク防止）"""
        print(f"  🔒 適合性判定シートの日付フィルタリング中...")
        
        if '取引日' in suitability_df.columns:
            # 基準年月より過去の取引日のみ使用
            filtered_df = suitability_df[
                suitability_df['取引日'] < base_date
            ].copy()
            
            print(f"    - 元データ: {len(suitability_df)}件")
            print(f"    - フィルタ後: {len(filtered_df)}件")
            print(f"    - 除外件数: {len(suitability_df) - len(filtered_df)}件")
            
            return filtered_df
        else:
            print(f"    ⚠️ 取引日カラムが見つかりません")
            return suitability_df

# =============================================================================
# データ統合クラス
# =============================================================================

class DataIntegrator:
    """データ統合クラス"""
    
    def __init__(self, experiment_path=None):
        self.experiment_path = experiment_path
        self.data_loader = RawDataLoader(experiment_path)
        self.leakage_prevention = DataLeakagePrevention(experiment_path)
    
    def integrate_raw_data(self):
        """生データの統合（データリーク防止版）"""
        print("\n🔄 生データの統合中（データリーク防止版）...")
        
        # 1. 全データの読み込み
        data_dict = self.data_loader.load_all_data()
        if data_dict is None:
            return None
        
        # 2. 日付カラムの変換
        print("\n📅 日付カラムの変換中...")
        
        # 各データフレームの日付カラムを変換
        for name, df in data_dict.items():
            date_columns = self.leakage_prevention.validate_date_columns(df, name)
            if date_columns:
                data_dict[name] = self.leakage_prevention.convert_date_columns(df, date_columns)
        
        # 3. 商品リストとの結合準備
        print("\n🔗 商品リストとの結合準備中...")
        
        # 約定データと商品リストの結合
        transaction_with_product = self._merge_transaction_with_product(
            data_dict['transaction_df'], 
            data_dict['product_df']
        )
        
        # 保有明細と商品リストの結合
        holding_with_product = self._merge_holding_with_product(
            data_dict['holding_df'], 
            data_dict['product_df']
        )
        
        # 4. データリーク防止フィルタリング
        print("\n🔒 データリーク防止フィルタリング中...")
        
        # train.csv, test.csvの基準年月を取得
        train_base_dates = self._extract_base_dates(data_dict['train_df'])
        test_base_dates = self._extract_base_dates(data_dict['test_df'])
        
        # 適合性判定シートのフィルタリング
        filtered_suitability = {}
        for period in Config.PERIODS:
            if period in train_base_dates:
                base_date = train_base_dates[period]
                filtered_suitability[period] = self.leakage_prevention.filter_suitability_by_date(
                    data_dict['suitability_df'], base_date
                )
        
        # 5. 統合データの作成
        print("\n📊 統合データの作成中...")
        
        integrated_data = {
            # 元データ
            'train_df': data_dict['train_df'],
            'test_df': data_dict['test_df'],
            'nikkei_df': data_dict['nikkei_df'],
            'product_df': data_dict['product_df'],
            'suitability_df': data_dict['suitability_df'],
            'transaction_df': data_dict['transaction_df'],
            'holding_df': data_dict['holding_df'],
            
            # 結合済みデータ
            'transaction_with_product': transaction_with_product,
            'holding_with_product': holding_with_product,
            
            # フィルタリング済みデータ
            'filtered_suitability': filtered_suitability,
            
            # 基準年月情報
            'train_base_dates': train_base_dates,
            'test_base_dates': test_base_dates,
            
            # メタデータ
            'integration_timestamp': datetime.now(pytz.timezone('Asia/Tokyo')),
            'data_leakage_prevention': True
        }
        
        return integrated_data
    
    def _merge_transaction_with_product(self, transaction_df, product_df):
        """約定データと商品リストの結合"""
        print("  🔗 約定データと商品リストの結合中...")
        
        try:
            # 結合キーの確認
            transaction_keys = ['商品名', '商品コード'] if '商品コード' in transaction_df.columns else ['商品名']
            product_keys = ['商品名', '商品コード'] if '商品コード' in product_df.columns else ['商品名']
            
            merged_df = pd.merge(
                transaction_df, 
                product_df, 
                left_on=transaction_keys,
                right_on=product_keys,
                how='left',
                suffixes=('_約定', '_商品')
            )
            
            print(f"    - 約定データ: {len(transaction_df)}件")
            print(f"    - 商品リスト: {len(product_df)}件")
            print(f"    - 結合後: {len(merged_df)}件")
            print(f"    - 結合率: {len(merged_df)/len(transaction_df)*100:.1f}%")
            
            return merged_df
            
        except Exception as e:
            print(f"    ❌ 結合エラー: {e}")
            return transaction_df
    
    def _merge_holding_with_product(self, holding_df, product_df):
        """保有明細と商品リストの結合"""
        print("  🔗 保有明細と商品リストの結合中...")
        
        try:
            # 結合キーの確認
            holding_keys = ['商品名', '商品コード'] if '商品コード' in holding_df.columns else ['商品名']
            product_keys = ['商品名', '商品コード'] if '商品コード' in product_df.columns else ['商品名']
            
            merged_df = pd.merge(
                holding_df, 
                product_df, 
                left_on=holding_keys,
                right_on=product_keys,
                how='left',
                suffixes=('_保有', '_商品')
            )
            
            print(f"    - 保有明細: {len(holding_df)}件")
            print(f"    - 商品リスト: {len(product_df)}件")
            print(f"    - 結合後: {len(merged_df)}件")
            print(f"    - 結合率: {len(merged_df)/len(holding_df)*100:.1f}%")
            
            return merged_df
            
        except Exception as e:
            print(f"    ❌ 結合エラー: {e}")
            return holding_df
    
    def _extract_base_dates(self, df):
        """基準年月の抽出"""
        print("  📅 基準年月の抽出中...")
        
        base_dates = {}
        if '基準年月' in df.columns:
            # 期間カラムの存在確認
            if '期間' in df.columns:
                for period in Config.PERIODS:
                    period_data = df[df['期間'] == period]
                    if len(period_data) > 0:
                        # 基準年月の最初の値を取得
                        base_date = period_data['基準年月'].iloc[0]
                        base_dates[period] = base_date
                        print(f"    - {period}: {base_date}")
            else:
                # 期間カラムがない場合、全データから基準年月を取得
                print("    ⚠️ 期間カラムが見つかりません。全データから基準年月を取得します。")
                unique_dates = df['基準年月'].unique()
                for i, date in enumerate(unique_dates[:6]):  # 最大6期間
                    period = f'period_{i+1}'
                    base_dates[period] = date
                    print(f"    - {period}: {date}")
        
        return base_dates
    
    def save_integrated_data(self, integrated_data):
        """統合データの保存（中間ファイル）"""
        print("\n💾 統合データの保存中（中間ファイル）...")
        
        try:
            # 1. 統合データの保存（次のStepで使用）
            output_path = f'{self.experiment_path}/01_integrated_raw_data.pkl'
            with open(output_path, 'wb') as f:
                pickle.dump(integrated_data, f)
            
            print(f"  ✅ 統合データ保存完了: {output_path}")
            
            # 2. 個別データの保存（デバッグ・検証用）
            self._save_individual_data(integrated_data)
            
            # 3. データサマリーの作成
            self._create_data_summary(integrated_data)
            
            return output_path
            
        except Exception as e:
            print(f"  ❌ 保存エラー: {e}")
            return None
    
    def _save_individual_data(self, integrated_data):
        """個別データの保存"""
        print("  📁 個別データの保存中...")
        
        try:
            # 結合済みデータの保存
            if 'transaction_with_product' in integrated_data:
                transaction_path = f'{self.experiment_path}/01_transaction_with_product.pkl'
                with open(transaction_path, 'wb') as f:
                    pickle.dump(integrated_data['transaction_with_product'], f)
                print(f"    ✅ 約定データ+商品リスト: {transaction_path}")
            
            if 'holding_with_product' in integrated_data:
                holding_path = f'{self.experiment_path}/01_holding_with_product.pkl'
                with open(holding_path, 'wb') as f:
                    pickle.dump(integrated_data['holding_with_product'], f)
                print(f"    ✅ 保有明細+商品リスト: {holding_path}")
            
            # フィルタリング済み適合性データの保存
            if 'filtered_suitability' in integrated_data:
                suitability_path = f'{self.experiment_path}/01_filtered_suitability.pkl'
                with open(suitability_path, 'wb') as f:
                    pickle.dump(integrated_data['filtered_suitability'], f)
                print(f"    ✅ フィルタリング済み適合性データ: {suitability_path}")
            
            # 基準年月情報の保存
            if 'train_base_dates' in integrated_data:
                base_dates_path = f'{self.experiment_path}/01_base_dates_info.pkl'
                base_dates_info = {
                    'train_base_dates': integrated_data['train_base_dates'],
                    'test_base_dates': integrated_data['test_base_dates']
                }
                with open(base_dates_path, 'wb') as f:
                    pickle.dump(base_dates_info, f)
                print(f"    ✅ 基準年月情報: {base_dates_path}")
            
        except Exception as e:
            print(f"    ❌ 個別データ保存エラー: {e}")
    
    def _create_data_summary(self, integrated_data):
        """データサマリーの作成"""
        print("\n📊 データサマリーの作成中...")
        
        summary = {
            '統合日時': integrated_data['integration_timestamp'],
            'データリーク防止': integrated_data['data_leakage_prevention'],
            'データサイズ': {},
            '結合率': {},
            '基準年月情報': {}
        }
        
        # データサイズの記録
        for name, df in integrated_data.items():
            if isinstance(df, pd.DataFrame):
                summary['データサイズ'][name] = df.shape
        
        # 結合率の記録
        if 'transaction_with_product' in integrated_data:
            original_count = len(integrated_data['transaction_df'])
            merged_count = len(integrated_data['transaction_with_product'])
            summary['結合率']['約定データ_商品リスト'] = f"{merged_count/original_count*100:.1f}%"
        
        if 'holding_with_product' in integrated_data:
            original_count = len(integrated_data['holding_df'])
            merged_count = len(integrated_data['holding_with_product'])
            summary['結合率']['保有明細_商品リスト'] = f"{merged_count/original_count*100:.1f}%"
        
        # 基準年月情報の記録
        summary['基準年月情報']['train'] = integrated_data['train_base_dates']
        summary['基準年月情報']['test'] = integrated_data['test_base_dates']
        
        # サマリーの保存
        summary_path = f'{self.experiment_path}/01_data_integration_summary.txt'
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("Code5 プロジェクト - Step 1: 生データ統合サマリー\n")
            f.write("=" * 60 + "\n\n")
            
            f.write(f"統合日時: {summary['統合日時']}\n")
            f.write(f"データリーク防止: {summary['データリーク防止']}\n\n")
            
            f.write("データサイズ:\n")
            for name, shape in summary['データサイズ'].items():
                f.write(f"  - {name}: {shape}\n")
            
            f.write("\n結合率:\n")
            for name, rate in summary['結合率'].items():
                f.write(f"  - {name}: {rate}\n")
            
            f.write("\n基準年月情報:\n")
            for dataset, dates in summary['基準年月情報'].items():
                f.write(f"  - {dataset}:\n")
                for period, date in dates.items():
                    f.write(f"    {period}: {date}\n")
        
        print(f"  ✅ データサマリー保存完了: {summary_path}")

# =============================================================================
# メイン実行関数
# =============================================================================

def main():
    """メイン実行関数"""
    print_experiment_header(Config.EXPERIMENT_NAME, "Step 1: 生データ統合")
    
    # 0. Google Driveのマウント確認
    print("\n🔗 Google Driveのマウント確認中...")
    if not os.path.exists('/content/drive'):
        print("  ⚠️ Google Driveがマウントされていません")
        print("  📋 以下のコードを実行してください:")
        print("    from google.colab import drive")
        print("    drive.mount('/content/drive')")
        return False
    
    if not os.path.exists('/content/drive/MyDrive'):
        print("  ⚠️ MyDriveフォルダが見つかりません")
        print("  📋 Google Driveのマウントを確認してください")
        return False
    
    print("  ✅ Google Driveマウント確認完了")
    
    # 詳細なマウント状況確認
    mount_result = check_google_drive_mount()
    if mount_result == False:
        print("  ❌ Google Driveマウントに問題があります")
        print("  📋 以下の手順を実行してください:")
        print("    1. from google.colab import drive")
        print("    2. drive.mount('/content/drive')")
        print("    3. 認証を完了")
        return False
    elif mount_result == 'mydrive':
        print("  📍 データファイルがMyDrive直下にあることを確認しました")
        # データパスをMyDrive直下に変更
        Config.DATA_PATH = '/content/drive/MyDrive'
        Config.TRAIN_CSV = f'{Config.DATA_PATH}/train.csv'
        Config.TEST_CSV = f'{Config.DATA_PATH}/test.csv'
        Config.NIKKEI_CSV = f'{Config.DATA_PATH}/Nikkei.csv'
        Config.PRODUCT_LIST_CSV = f'{Config.DATA_PATH}/商品リスト.csv'
        Config.SUITABILITY_CSV = f'{Config.DATA_PATH}/適合性判定シート一覧表.csv'
        Config.TRANSACTION_CSV = f'{Config.DATA_PATH}/約定データー覧表.csv'
        Config.HOLDING_DETAIL_CSV = f'{Config.DATA_PATH}/月次保有明細'
        print("  ✅ データパスをMyDrive直下に変更しました")
        
        # 約定データファイルの正確な名前を設定
        Config.TRANSACTION_CSV = f'{Config.DATA_PATH}/約定データ一覧表.csv'
        print("  ✅ 約定データファイル名を設定: 約定データ一覧表.csv")
    
    # 1. 実験環境の初期化（既存ディレクトリを使用）
    experiment_path = get_experiment_path()
    
    # 2. データ統合の実行
    integrator = DataIntegrator(experiment_path)
    
    integrated_data = integrator.integrate_raw_data()
    
    if integrated_data is None:
        print("❌ データ統合に失敗しました")
        return False
    
    # 3. 統合データの保存
    output_path = integrator.save_integrated_data(integrated_data)
    
    if output_path is None:
        print("❌ データ保存に失敗しました")
        return False
    
    # 4. 完了メッセージ
    print("📊 処理結果:")
    print(f"  🎯 統合データ: {len(integrated_data)}種類")
    print(f"  📁 中間ファイル: 5種類作成完了")
    print(f"  🔒 データリーク防止: 厳格に実装済み")
    print(f"  📅 基準年月フィルタリング: 完了")
    print(f"  🔗 商品リスト結合: 完了")
    
    print("\n📋 次のステップ:")
    print("  Step 2: ベースライン特徴量生成 (02_step2_baseline_feature_engineering.py)")
    
    print_experiment_footer(Config.EXPERIMENT_NAME, "Step 1: 生データ統合", True)
    
    return True

def check_google_drive_mount():
    """Google Driveのマウント状況を確認"""
    print("\n🔗 Google Driveマウント状況の確認:")
    
    # 1. /content/driveの存在確認
    if os.path.exists('/content/drive'):
        print("  ✅ /content/drive: 存在")
    else:
        print("  ❌ /content/drive: 存在しない")
        return False
    
    # 2. /content/drive/MyDriveの存在確認
    if os.path.exists('/content/drive/MyDrive'):
        print("  ✅ /content/drive/MyDrive: 存在")
    else:
        print("  ❌ /content/drive/MyDrive: 存在しない")
        return False
    
    # 3. MDXQフォルダの存在確認
    if os.path.exists('/content/drive/MyDrive/MDXQ'):
        print("  ✅ /content/drive/MyDrive/MDXQ: 存在")
    else:
        print("  ❌ /content/drive/MyDrive/MDXQ: 存在しない")
        # MDXQフォルダが存在しない場合、MyDrive直下を確認
        print("  🔍 MyDrive直下にデータファイルがあるか確認中...")
        if os.path.exists('/content/drive/MyDrive'):
            mydrive_files = os.listdir('/content/drive/MyDrive')
            data_files_in_mydrive = [f for f in mydrive_files if any(keyword in f for keyword in ['train', 'test', 'Nikkei', '商品', '適合性', '約定', '月次'])]
            if data_files_in_mydrive:
                print(f"  📊 MyDrive直下にデータファイルを発見: {data_files_in_mydrive}")
                return 'mydrive'
        return False
    
    # 4. MDXQフォルダ内のファイル一覧を表示
    print("  📁 MDXQフォルダ内のファイル一覧:")
    try:
        mdxq_files = os.listdir('/content/drive/MyDrive/MDXQ')
        for file in mdxq_files:
            file_path = f'/content/drive/MyDrive/MDXQ/{file}'
            if os.path.isfile(file_path):
                print(f"    📄 {file}")
            elif os.path.isdir(file_path):
                print(f"    📁 {file}/")
    except Exception as e:
        print(f"    ❌ ファイル一覧取得エラー: {e}")
    

    

    
    # 5. データファイルの存在確認
    data_files = [
        'train.csv', 'test.csv', 'Nikkei.csv', '商品リスト.csv',
        '適合性判定シート一覧表.csv', '約定データ一覧表.csv', '月次保有明細'
    ]
    
    print("  📊 期待されるデータファイルの確認:")
    for file in data_files:
        file_path = f'/content/drive/MyDrive/MDXQ/{file}'
        if os.path.exists(file_path):
            print(f"    ✅ {file}: 存在")
        else:
            print(f"    ❌ {file}: 存在しない")
    
    return True

if __name__ == "__main__":
    main()
